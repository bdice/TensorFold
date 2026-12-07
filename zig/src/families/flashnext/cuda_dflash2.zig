//! Flash Next CUDA DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2): loader, ring absorb, and block propose.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const proj = @import("cuda_projection.zig");
const mtp = @import("cuda_mtp.zig");
pub const cfg_mod = @import("cuda_dflash2_config.zig");

pub const DConfig = cfg_mod.DConfig;
pub const Cursor = cfg_mod.Cursor;
pub const AttendArgs = cfg_mod.AttendArgs;

const hidden = cfg_mod.hidden;
const kv_width = cfg_mod.kv_width;
const qkv_width = cfg_mod.qkv_width;
const q_heads = cfg_mod.q_heads;
const kv_heads = cfg_mod.kv_heads;
const head_dim = cfg_mod.head_dim;
const max_block = cfg_mod.max_block;
const top_k = cfg_mod.top_k;
const topk_groups = cfg_mod.topk_groups;
const attend_chunk = cfg_mod.attend_chunk;
const part_floats = cfg_mod.part_floats;
const sel_rank = cfg_mod.sel_rank;
const absorb_piece: usize = 256;

pub const Precision = enum {
    bf16,
    mxfp8,
    nvfp4,

    pub fn fromBits(bits: u8) !Precision {
        return switch (bits) {
            0 => .bf16,
            8 => .mxfp8,
            4 => .nvfp4,
            else => error.UnsupportedDrafterBits,
        };
    }
};

pub const Kernels = struct {
    mod: cuda.Module,
    embed_bf16: cuda.Function,
    embed_q4: cuda.Function,
    rmsnorm: cuda.Function,
    add_rmsnorm: cuda.Function,
    conv: cuda.Function,
    ctx_kv: cuda.Function,
    block_qkv: cuda.Function,
    attend: cuda.Function,
    attend_merge: cuda.Function,
    silu_mul: cuda.Function,
    topk_s1: cuda.Function,
    topk_s2: cuda.Function,
    walk: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.flashnext_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .embed_bf16 = try mod.function("fn_df2_embed_bf16"),
            .embed_q4 = try mod.function("fn_df2_embed_q4"),
            .rmsnorm = try mod.function("fn_df2_rmsnorm"),
            .add_rmsnorm = try mod.function("fn_df2_add_rmsnorm"),
            .conv = try mod.function("fn_df2_conv"),
            .ctx_kv = try mod.function("fn_df2_ctx_kv"),
            .block_qkv = try mod.function("fn_df2_block_qkv"),
            .attend = try mod.function("fn_df2_attend"),
            .attend_merge = try mod.function("fn_df2_attend_merge"),
            .silu_mul = try mod.function("fn_df2_silu_mul"),
            .topk_s1 = try mod.function("fn_df2_topk16_s1"),
            .topk_s2 = try mod.function("fn_df2_topk16_s2"),
            .walk = try mod.function("fn_df2_walk"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

pub const Layer = struct {
    in_ln: cuda.DeviceBuffer,
    post_ln: cuda.DeviceBuffer,
    q_norm: cuda.DeviceBuffer,
    k_norm: cuda.DeviceBuffer,
    a_base: cuda.DeviceBuffer,
    m_base: cuda.DeviceBuffer,
    qkv: proj.Projection,
    kv: proj.Projection,
    o: proj.Projection,
    gate_up: proj.Projection,
    down: proj.Projection,
    a_dyn: proj.Projection,
    m_dyn: proj.Projection,

    pub fn free(l: *Layer) void {
        l.m_dyn.free();
        l.a_dyn.free();
        l.down.free();
        l.gate_up.free();
        l.o.free();
        l.kv.free();
        l.qkv.free();
        l.m_base.free();
        l.a_base.free();
        l.k_norm.free();
        l.q_norm.free();
        l.post_ln.free();
        l.in_ln.free();
    }
};

/// Per-stream DFlash2 state: sliding-window context K/V ring, verify-window target taps, and ring cursor.
pub const SeqState = struct {
    ring: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    vtaps: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    cur: Cursor = .{},

    pub fn bytes(cfg: DConfig, verify_rows: usize) usize {
        return cfg.ringBytes() + verify_rows * cfg.ntaps * hidden * 2;
    }

    pub fn init(driver: *const cuda.Driver, stream: cuda.Stream, cfg: DConfig, verify_rows: usize) !SeqState {
        var ring = try cuda.DeviceBuffer.alloc(driver, cfg.ringBytes());
        errdefer ring.free();
        var vtaps = try cuda.DeviceBuffer.alloc(driver, verify_rows * cfg.ntaps * hidden * 2);
        errdefer vtaps.free();
        try ring.fill8(0, stream.handle);
        return .{ .ring = ring, .vtaps = vtaps, .cur = .{} };
    }

    pub fn deinit(s: *SeqState) void {
        if (s.vtaps.len > 0) s.vtaps.free();
        if (s.ring.len > 0) s.ring.free();
        s.* = .{};
    }

    pub fn reset(s: *SeqState, stream: cuda.Stream) !void {
        if (s.ring.len > 0) try s.ring.fill8(0, stream.handle);
        s.cur = .{};
    }
};

fn uploadRaw(driver: *const cuda.Driver, file: *const core.safetensors.File, name: []const u8, shape: []const usize) !cuda.DeviceBuffer {
    const t = file.get(name) orelse {
        std.log.err("flashnext dflash2: missing tensor {s}", .{name});
        return error.MissingTensor;
    };
    if (!t.is(.bf16, shape)) {
        std.log.err("flashnext dflash2: unexpected tensor {s} (expected bf16 {any})", .{ name, shape });
        return error.UnexpectedTensor;
    }
    return cuda.DeviceBuffer.fromHost(driver, t.bytes);
}

fn loadProj(gpa: std.mem.Allocator, driver: *const cuda.Driver, file: *const core.safetensors.File, prec: Precision, names: []const []const u8, rows: []const usize, k: usize) !proj.Projection {
    var n: usize = 0;
    for (rows) |r| n += r;
    const raw_all = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(raw_all);
    var at: usize = 0;
    for (names, rows) |name, r| {
        const t = file.get(name) orelse {
            std.log.err("flashnext dflash2: missing projection {s}", .{name});
            return error.MissingTensor;
        };
        if (!t.is(.bf16, &.{ r, k })) {
            std.log.err("flashnext dflash2: unexpected projection {s} (expected bf16 [{d}, {d}])", .{ name, r, k });
            return error.UnexpectedTensor;
        }
        @memcpy(raw_all[at * k * 2 ..][0 .. r * k * 2], t.bytes);
        at += r;
    }
    const stacked: core.safetensors.Tensor = .{
        .dtype = .bf16,
        .rank = 2,
        .shape = .{ n, k, 1, 1, 1 },
        .bytes = raw_all,
    };
    return switch (prec) {
        .bf16 => proj.dense(gpa, driver, stacked),
        .mxfp8 => proj.denseAsMxfp8(gpa, driver, stacked),
        .nvfp4 => proj.denseAsNvfp4(gpa, driver, stacked),
    };
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    cfg: DConfig,
    prec: Precision,
    ring: usize,
    vocab: usize,
    k: Kernels,
    fc: proj.Projection,
    hp: proj.Projection,
    hidden_norm: cuda.DeviceBuffer,
    norm: cuda.DeviceBuffer,
    pcb: cuda.DeviceBuffer,
    scb: cuda.DeviceBuffer,
    inv_freq: cuda.DeviceBuffer,
    layers: [cfg_mod.max_layers]Layer = undefined,
    n_layers: usize = 0,
    // Shared scratch buffers (all streams serialize through one engine stream)
    taps: cuda.DeviceBuffer, // [window, ntaps, hidden] bf16
    ctx_a: cuda.DeviceBuffer, // [absorb_piece, hidden] bf16
    ctx_b: cuda.DeviceBuffer, // [absorb_piece, hidden] bf16
    ctx_kv: cuda.DeviceBuffer, // [absorb_piece, 2 * kv_width] bf16
    x: cuda.DeviceBuffer, // [max_block, hidden] bf16
    h: cuda.DeviceBuffer, // [max_block, hidden] bf16
    h2: cuda.DeviceBuffer, // [max_block, hidden] bf16
    ao: cuda.DeviceBuffer, // [max_block, hidden] bf16
    o: cuda.DeviceBuffer, // [max_block, hidden] bf16
    dyn: cuda.DeviceBuffer, // [max_block, 512] bf16
    qkv: cuda.DeviceBuffer, // [max_block, qkv_width] bf16
    qb: cuda.DeviceBuffer, // [max_block, hidden] bf16
    kb: cuda.DeviceBuffer, // [max_block, kv_width] bf16
    vb: cuda.DeviceBuffer, // [max_block, kv_width] bf16
    gu: cuda.DeviceBuffer, // [max_block, 2 * inter] bf16
    act: cuda.DeviceBuffer, // [max_block, inter] bf16
    part: cuda.DeviceBuffer, // [max_block, q_heads, max_chunks, part_floats] f32
    logits: cuda.DeviceBuffer, // [block - 1, vocab] bf16
    pv: cuda.DeviceBuffer, // [block - 1, topk_groups, top_k] f32
    pi: cuda.DeviceBuffer, // [block - 1, topk_groups, top_k] u32
    tv: cuda.DeviceBuffer, // [block - 1, top_k] f32
    ti: cuda.DeviceBuffer, // [block - 1, top_k] u32
    hid: cuda.DeviceBuffer, // [block - 1, sel_rank] bf16
    out_id: cuda.DeviceBuffer, // [max_block] u32
    out_p: cuda.DeviceBuffer, // [max_block] f32
    mm_part: cuda.DeviceBuffer, // 32 MiB split-K scratch for qmmf

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        driver: *const cuda.Driver,
        dir: []const u8,
        target_dims: usize,
        target_layers: usize,
        target_vocab: usize,
        drafter_bits: u8,
    ) !*Drafter {
        const prec = try Precision.fromBits(drafter_bits);
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        const cfg = try DConfig.parse(gpa, text);
        if (cfg.hidden != target_dims) return error.DrafterHiddenMismatch;
        if (cfg.vocab != target_vocab or cfg.mask_id >= target_vocab) return error.DrafterVocabMismatch;
        for (cfg.tapList()) |t| if (t + 1 >= target_layers) return error.DrafterTapOutOfRange;

        const st_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(st_path);
        var file = try core.safetensors.File.open(gpa, io, st_path);
        defer {
            file.release(gpa);
            file.close(io);
        }

        const df = try gpa.create(Drafter);
        errdefer gpa.destroy(df);
        df.gpa = gpa;
        df.cfg = cfg;
        df.prec = prec;
        df.ring = cfg.window;
        df.vocab = target_vocab;
        df.n_layers = 0;

        df.k = try Kernels.load(driver);
        errdefer df.k.unload();

        df.fc = try loadProj(gpa, driver, &file, prec, &.{"fc.weight"}, &.{hidden}, cfg.ntaps * hidden);
        errdefer df.fc.free();
        df.hp = try loadProj(gpa, driver, &file, prec, &.{"candidate_selector.hidden_projection.weight"}, &.{cfg.sel_rank}, hidden);
        errdefer df.hp.free();
        df.hidden_norm = try uploadRaw(driver, &file, "hidden_norm.weight", &.{hidden});
        errdefer df.hidden_norm.free();
        df.norm = try uploadRaw(driver, &file, "norm.weight", &.{hidden});
        errdefer df.norm.free();
        df.pcb = try uploadRaw(driver, &file, "candidate_selector.predecessor_codebook", &.{ target_vocab, cfg.sel_rank });
        errdefer df.pcb.free();
        df.scb = try uploadRaw(driver, &file, "candidate_selector.successor_codebook", &.{ target_vocab, cfg.sel_rank });
        errdefer df.scb.free();
        const inv = cfg_mod.invFreq(cfg.theta);
        df.inv_freq = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(&inv));
        errdefer df.inv_freq.free();

        errdefer for (df.layers[0..df.n_layers]) |*lw| lw.free();
        for (0..cfg.layers) |i| {
            var nb: [8][96]u8 = undefined;
            const p = struct {
                fn name(buf: *[96]u8, li: usize, leaf: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, leaf });
                }
            }.name;
            var lw: Layer = undefined;
            lw.in_ln = try uploadRaw(driver, &file, try p(&nb[0], i, "input_layernorm.weight"), &.{hidden});
            errdefer lw.in_ln.free();
            lw.post_ln = try uploadRaw(driver, &file, try p(&nb[1], i, "post_attention_layernorm.weight"), &.{hidden});
            errdefer lw.post_ln.free();
            lw.q_norm = try uploadRaw(driver, &file, try p(&nb[2], i, "self_attn.q_norm.weight"), &.{head_dim});
            errdefer lw.q_norm.free();
            lw.k_norm = try uploadRaw(driver, &file, try p(&nb[3], i, "self_attn.k_norm.weight"), &.{head_dim});
            errdefer lw.k_norm.free();
            lw.a_base = try uploadRaw(driver, &file, try p(&nb[4], i, "attention_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden });
            errdefer lw.a_base.free();
            lw.m_base = try uploadRaw(driver, &file, try p(&nb[5], i, "mlp_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden });
            errdefer lw.m_base.free();
            const q_n = try p(&nb[0], i, "self_attn.q_proj.weight");
            const k_n = try p(&nb[1], i, "self_attn.k_proj.weight");
            const v_n = try p(&nb[2], i, "self_attn.v_proj.weight");
            lw.qkv = try loadProj(gpa, driver, &file, prec, &.{ q_n, k_n, v_n }, &.{ hidden, kv_width, kv_width }, hidden);
            errdefer lw.qkv.free();
            lw.kv = try loadProj(gpa, driver, &file, prec, &.{ k_n, v_n }, &.{ kv_width, kv_width }, hidden);
            errdefer lw.kv.free();
            lw.o = try loadProj(gpa, driver, &file, prec, &.{try p(&nb[3], i, "self_attn.o_proj.weight")}, &.{hidden}, hidden);
            errdefer lw.o.free();
            lw.gate_up = try loadProj(gpa, driver, &file, prec, &.{
                try p(&nb[4], i, "mlp.gate_proj.weight"),
                try p(&nb[5], i, "mlp.up_proj.weight"),
            }, &.{ cfg.inter, cfg.inter }, hidden);
            errdefer lw.gate_up.free();
            lw.down = try loadProj(gpa, driver, &file, prec, &.{try p(&nb[6], i, "mlp.down_proj.weight")}, &.{hidden}, cfg.inter);
            errdefer lw.down.free();
            lw.a_dyn = try loadProj(gpa, driver, &file, prec, &.{try p(&nb[7], i, "attention_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden);
            errdefer lw.a_dyn.free();
            lw.m_dyn = try loadProj(gpa, driver, &file, prec, &.{try p(&nb[0], i, "mlp_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden);
            df.layers[i] = lw;
            df.n_layers = i + 1;
        }

        const draft_rows = cfg.block - 1;
        const max_chunks = (cfg.window - 1 + max_block + attend_chunk - 1) / attend_chunk;
        df.taps = try cuda.DeviceBuffer.alloc(driver, cfg.window * cfg.ntaps * hidden * 2);
        errdefer df.taps.free();
        df.ctx_a = try cuda.DeviceBuffer.alloc(driver, absorb_piece * hidden * 2);
        errdefer df.ctx_a.free();
        df.ctx_b = try cuda.DeviceBuffer.alloc(driver, absorb_piece * hidden * 2);
        errdefer df.ctx_b.free();
        df.ctx_kv = try cuda.DeviceBuffer.alloc(driver, absorb_piece * 2 * kv_width * 2);
        errdefer df.ctx_kv.free();
        df.x = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.x.free();
        df.h = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.h.free();
        df.h2 = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.h2.free();
        df.ao = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.ao.free();
        df.o = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.o.free();
        df.dyn = try cuda.DeviceBuffer.alloc(driver, max_block * cfg.dynWidth() * 2);
        errdefer df.dyn.free();
        df.qkv = try cuda.DeviceBuffer.alloc(driver, max_block * qkv_width * 2);
        errdefer df.qkv.free();
        df.qb = try cuda.DeviceBuffer.alloc(driver, max_block * hidden * 2);
        errdefer df.qb.free();
        df.kb = try cuda.DeviceBuffer.alloc(driver, max_block * kv_width * 2);
        errdefer df.kb.free();
        df.vb = try cuda.DeviceBuffer.alloc(driver, max_block * kv_width * 2);
        errdefer df.vb.free();
        df.gu = try cuda.DeviceBuffer.alloc(driver, max_block * 2 * cfg.inter * 2);
        errdefer df.gu.free();
        df.act = try cuda.DeviceBuffer.alloc(driver, max_block * cfg.inter * 2);
        errdefer df.act.free();
        df.part = try cuda.DeviceBuffer.alloc(driver, max_block * q_heads * max_chunks * part_floats * 4);
        errdefer df.part.free();
        df.logits = try cuda.DeviceBuffer.alloc(driver, draft_rows * target_vocab * 2);
        errdefer df.logits.free();
        df.pv = try cuda.DeviceBuffer.alloc(driver, draft_rows * topk_groups * top_k * 4);
        errdefer df.pv.free();
        df.pi = try cuda.DeviceBuffer.alloc(driver, draft_rows * topk_groups * top_k * 4);
        errdefer df.pi.free();
        df.tv = try cuda.DeviceBuffer.alloc(driver, draft_rows * top_k * 4);
        errdefer df.tv.free();
        df.ti = try cuda.DeviceBuffer.alloc(driver, draft_rows * top_k * 4);
        errdefer df.ti.free();
        df.hid = try cuda.DeviceBuffer.alloc(driver, draft_rows * cfg.sel_rank * 2);
        errdefer df.hid.free();
        df.out_id = try cuda.DeviceBuffer.alloc(driver, max_block * 4);
        errdefer df.out_id.free();
        df.out_p = try cuda.DeviceBuffer.alloc(driver, max_block * 4);
        errdefer df.out_p.free();
        df.mm_part = try cuda.DeviceBuffer.alloc(driver, 32 << 20);
        errdefer df.mm_part.free();

        std.log.info("flashnext: DFlash2 loaded {s} (prec={s}, layers={d}, block={d}, window={d})", .{
            dir, @tagName(prec), cfg.layers, cfg.block, cfg.window,
        });
        return df;
    }

    pub fn deinit(df: *Drafter) void {
        df.mm_part.free();
        df.out_p.free();
        df.out_id.free();
        df.hid.free();
        df.ti.free();
        df.tv.free();
        df.pi.free();
        df.pv.free();
        df.logits.free();
        df.part.free();
        df.act.free();
        df.gu.free();
        df.vb.free();
        df.kb.free();
        df.qb.free();
        df.qkv.free();
        df.dyn.free();
        df.o.free();
        df.ao.free();
        df.h2.free();
        df.h.free();
        df.x.free();
        df.ctx_kv.free();
        df.ctx_b.free();
        df.ctx_a.free();
        df.taps.free();
        for (df.layers[0..df.n_layers]) |*lw| lw.free();
        df.inv_freq.free();
        df.scb.free();
        df.pcb.free();
        df.norm.free();
        df.hidden_norm.free();
        df.hp.free();
        df.fc.free();
        df.k.unload();
        df.gpa.destroy(df);
    }

    pub fn ringBytes(df: *const Drafter) usize {
        return df.cfg.ringBytes();
    }

    fn ringK(df: *const Drafter, ss: *const SeqState, l: usize) u64 {
        return ss.ring.ptr + (2 * l) * df.ring * kv_width * 2;
    }

    fn ringV(df: *const Drafter, ss: *const SeqState, l: usize) u64 {
        return ss.ring.ptr + (2 * l + 1) * df.ring * kv_width * 2;
    }

    fn matmul(df: *const Drafter, bk: anytype, stream: cuda.Stream, x: u64, m: usize, w: proj.Projection, y: u64) !void {
        const native = w.native orelse return error.UnexpectedTensor;
        const use_prompt = m >= 64 and native.mode != .fp4;
        try bk.nativeMatmulFor(use_prompt, stream, x, w.k, m, native, y, df.mm_part.ptr, .bf16);
    }

    fn launch(f: cuda.Function, stream: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, stream, a);
    }

    /// Absorb rows [0, n) at positions [pos0, pos0 + n) into `ss.ring`.
    /// `taps_ptr` holds rows starting at `taps_row0` (i.e. `taps_ptr[0]` is pass row `taps_row0`).
    pub fn absorb(
        df: *Drafter,
        bk: anytype,
        stream: cuda.Stream,
        ss: *SeqState,
        taps_ptr: u64,
        taps_row0: usize,
        pos0: usize,
        n: usize,
        skip_below: usize,
    ) !void {
        const lo = Cursor.firstRow(pos0, n, skip_below, df.ring);
        if (lo < n) {
            std.debug.assert(lo >= taps_row0);
            const eps: f32 = @floatCast(df.cfg.eps);
            const tw = df.cfg.ntaps * hidden * 2;
            var at = lo;
            while (at < n) {
                const m = @min(absorb_piece, n - at);
                const src = taps_ptr + (at - taps_row0) * tw;
                try df.matmul(bk, stream, src, m, df.fc, df.ctx_a.ptr);
                {
                    var a: cuda.Args = .{};
                    a.add(df.ctx_a.ptr);
                    a.add(df.hidden_norm.ptr);
                    a.add(df.ctx_b.ptr);
                    a.add(@as(u32, @intCast(m)));
                    a.add(@as(u32, hidden));
                    a.add(eps);
                    try launch(df.k.rmsnorm, stream, .{ .x = @intCast(m) }, 256, &a);
                }
                for (0..df.cfg.layers) |l| {
                    const lw = &df.layers[l];
                    try df.matmul(bk, stream, df.ctx_b.ptr, m, lw.kv, df.ctx_kv.ptr);
                    var a: cuda.Args = .{};
                    a.add(df.ctx_kv.ptr);
                    a.add(lw.k_norm.ptr);
                    a.add(df.inv_freq.ptr);
                    a.add(df.ringK(ss, l));
                    a.add(df.ringV(ss, l));
                    a.add(@as(u32, @intCast(m)));
                    a.add(@as(u32, @intCast(pos0 + at)));
                    a.add(@as(u32, @intCast(df.ring)));
                    a.add(eps);
                    try launch(df.k.ctx_kv, stream, .{ .x = kv_heads, .y = @intCast(m) }, 32, &a);
                }
                at += m;
            }
        }
        ss.cur.absorbed(pos0, n, lo);
    }

    /// Propose up to `want` (at most block - 1) draft tokens after `anchor` at `committed` into `out`.
    pub fn propose(
        df: *Drafter,
        engine: anytype,
        stream: cuda.Stream,
        ss: *const SeqState,
        anchor: u32,
        committed: usize,
        want: usize,
        confidence: f64,
        out: *mtp.Chain,
    ) !void {
        out.n = 0;
        const c = df.cfg;
        const nd = @min(@min(want, c.block - 1), mtp.max_chain);
        if (nd == 0 or ss.cur.end != committed) return;
        const head_native = engine.head_q.native orelse return;
        const rows: usize = if (c.causal) nd + 1 else c.block;
        const rows_u: u32 = @intCast(rows);
        const eps: f32 = @floatCast(c.eps);
        const groups_u: u32 = @intCast(c.convGroups());
        const span_x: u32 = hidden / 256;

        // 1. Target embedding for [anchor, mask_id x (rows - 1)]
        if (engine.table.dense) {
            var a: cuda.Args = .{};
            a.add(engine.table.w.ptr);
            a.add(df.x.ptr);
            a.add(anchor);
            a.add(@as(u32, @intCast(c.mask_id)));
            a.add(rows_u);
            a.add(@as(u32, hidden));
            try launch(df.k.embed_bf16, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(engine.table.w.ptr);
            a.add(engine.table.s.ptr);
            a.add(engine.table.b.ptr);
            a.add(df.x.ptr);
            a.add(anchor);
            a.add(@as(u32, @intCast(c.mask_id)));
            a.add(rows_u);
            a.add(@as(u32, hidden));
            try launch(df.k.embed_q4, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
        }

        // 2. Layer 0 input norm
        {
            var a: cuda.Args = .{};
            a.add(df.x.ptr);
            a.add(df.layers[0].in_ln.ptr);
            a.add(df.h.ptr);
            a.add(rows_u);
            a.add(@as(u32, hidden));
            a.add(eps);
            try launch(df.k.rmsnorm, stream, .{ .x = rows_u }, 256, &a);
        }

        // 3. 5 DFlash2 layers
        const first = ss.cur.first(committed, c.window);
        const nctx = committed - first;
        const keys = nctx + rows;
        const chunks = (keys + attend_chunk - 1) / attend_chunk;
        const attend_args: AttendArgs = .{
            .rows = rows_u,
            .anchor = @intCast(committed),
            .first = @intCast(first),
            .nctx = @intCast(nctx),
            .keys = @intCast(keys),
            .window = @intCast(c.window),
            .ring = @intCast(df.ring),
            .chunks = @intCast(chunks),
            .causal = @intFromBool(c.causal),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const bk = &engine.batch_k;

        for (0..c.layers) |l| {
            const lw = &df.layers[l];
            const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln.ptr else df.norm.ptr;

            // Attention sublayer
            try df.matmul(bk, stream, df.h.ptr, rows, lw.a_dyn, df.dyn.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.h.ptr);
                a.add(df.dyn.ptr);
                a.add(lw.a_base.ptr);
                a.add(df.h2.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(groups_u);
                a.add(@as(u32, 0));
                try launch(df.k.conv, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
            }
            try df.matmul(bk, stream, df.h2.ptr, rows, lw.qkv, df.qkv.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.qkv.ptr);
                a.add(lw.q_norm.ptr);
                a.add(lw.k_norm.ptr);
                a.add(df.inv_freq.ptr);
                a.add(df.qb.ptr);
                a.add(df.kb.ptr);
                a.add(df.vb.ptr);
                a.add(rows_u);
                a.add(@as(u32, @intCast(committed)));
                a.add(eps);
                try launch(df.k.block_qkv, stream, .{ .x = q_heads + kv_heads, .y = rows_u }, 32, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(df.qb.ptr);
                a.add(df.kb.ptr);
                a.add(df.vb.ptr);
                a.add(df.ringK(ss, l));
                a.add(df.ringV(ss, l));
                a.add(attend_args);
                a.add(df.part.ptr);
                try launch(df.k.attend, stream, .{ .x = 4, .y = rows_u, .z = @intCast(chunks) }, 32, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(df.part.ptr);
                a.add(rows_u);
                a.add(@as(u32, @intCast(chunks)));
                a.add(df.ao.ptr);
                try launch(df.k.attend_merge, stream, .{ .x = q_heads, .y = rows_u }, 32, &a);
            }
            try df.matmul(bk, stream, df.ao.ptr, rows, lw.o, df.o.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.o.ptr);
                a.add(df.dyn.ptr);
                a.add(lw.a_base.ptr);
                a.add(df.h2.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(groups_u);
                a.add(@as(u32, 1));
                try launch(df.k.conv, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(df.x.ptr);
                a.add(df.h2.ptr);
                a.add(lw.post_ln.ptr);
                a.add(df.h.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(eps);
                try launch(df.k.add_rmsnorm, stream, .{ .x = rows_u }, 256, &a);
            }

            // MLP sublayer
            try df.matmul(bk, stream, df.h.ptr, rows, lw.m_dyn, df.dyn.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.h.ptr);
                a.add(df.dyn.ptr);
                a.add(lw.m_base.ptr);
                a.add(df.h2.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(groups_u);
                a.add(@as(u32, 0));
                try launch(df.k.conv, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
            }
            try df.matmul(bk, stream, df.h2.ptr, rows, lw.gate_up, df.gu.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.gu.ptr);
                a.add(df.act.ptr);
                a.add(rows_u);
                a.add(@as(u32, @intCast(c.inter)));
                try launch(df.k.silu_mul, stream, .{ .x = @intCast(c.inter / 256), .y = rows_u }, 256, &a);
            }
            try df.matmul(bk, stream, df.act.ptr, rows, lw.down, df.o.ptr);
            {
                var a: cuda.Args = .{};
                a.add(df.o.ptr);
                a.add(df.dyn.ptr);
                a.add(lw.m_base.ptr);
                a.add(df.h2.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(groups_u);
                a.add(@as(u32, 1));
                try launch(df.k.conv, stream, .{ .x = span_x, .y = rows_u }, 256, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(df.x.ptr);
                a.add(df.h2.ptr);
                a.add(next_norm);
                a.add(df.h.ptr);
                a.add(rows_u);
                a.add(@as(u32, hidden));
                a.add(eps);
                try launch(df.k.add_rmsnorm, stream, .{ .x = rows_u }, 256, &a);
            }
        }

        // 4. Target lm_head + selector hidden projection on rows 1..nd
        const drafts_ptr = df.h.ptr + hidden * 2;
        try bk.nativeMatmul(stream, drafts_ptr, hidden, nd, head_native, df.logits.ptr, df.mm_part.ptr, .bf16);
        try df.matmul(bk, stream, drafts_ptr, nd, df.hp, df.hid.ptr);

        // 5. Two-stage Top-16 + lazy CandidateSelector walk
        const nd_u: u32 = @intCast(nd);
        {
            var a: cuda.Args = .{};
            a.add(df.logits.ptr);
            a.add(nd_u);
            a.add(@as(u32, @intCast(df.vocab)));
            a.add(@as(f32, @floatCast(c.out_mult)));
            a.add(@as(f32, @floatCast(c.softcap)));
            a.add(df.pv.ptr);
            a.add(df.pi.ptr);
            try launch(df.k.topk_s1, stream, .{ .x = topk_groups, .y = nd_u }, 256, &a);
        }
        {
            var a: cuda.Args = .{};
            a.add(df.pv.ptr);
            a.add(df.pi.ptr);
            a.add(nd_u);
            a.add(df.tv.ptr);
            a.add(df.ti.ptr);
            try launch(df.k.topk_s2, stream, .{ .x = nd_u }, 256, &a);
        }
        {
            var a: cuda.Args = .{};
            a.add(df.tv.ptr);
            a.add(df.ti.ptr);
            a.add(df.hid.ptr);
            a.add(df.pcb.ptr);
            a.add(df.scb.ptr);
            a.add(anchor);
            a.add(nd_u);
            a.add(@as(u32, @intCast(df.vocab)));
            a.add(df.out_id.ptr);
            a.add(df.out_p.ptr);
            try launch(df.k.walk, stream, .{ .x = 1 }, 256, &a);
        }

        // 6. Read back nd token IDs and probabilities
        var ids_host: [max_block]u32 = undefined;
        var probs_host: [max_block]f32 = undefined;
        try stream.synchronize();
        try cuda.memory.download(stream.d, df.out_id.ptr, std.mem.sliceAsBytes(ids_host[0..nd]));
        try cuda.memory.download(stream.d, df.out_p.ptr, std.mem.sliceAsBytes(probs_host[0..nd]));

        var stop: mtp.Stop = .{ .c = confidence };
        for (0..nd) |j| {
            const p: f64 = probs_host[j];
            const t = stop.take(j, p);
            if (!t.propose) break;
            out.tokens[out.n] = ids_host[j];
            out.probs[out.n] = p;
            out.n += 1;
            if (!t.more) break;
        }
    }
};

test {
    _ = cfg_mod;
}
