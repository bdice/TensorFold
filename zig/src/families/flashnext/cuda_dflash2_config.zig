//! RadixArk/Qwen4-35B-A3B-Dflash2 config parser, ring cursor, and NeoX RoPE frequency helper.
const std = @import("std");

pub const hidden: usize = 2048;
pub const kv_width: usize = 256;
pub const qkv_width: usize = 2560;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const max_block: usize = 16;
pub const max_window: usize = 2048;
pub const max_layers: usize = 8;
pub const top_k: usize = 16;
pub const topk_groups: usize = 32;
pub const attend_chunk: usize = 128;
pub const part_floats: usize = 132;
pub const sel_rank: usize = 256;

pub const AttendArgs = extern struct {
    rows: u32,
    anchor: u32,
    first: u32,
    nctx: u32,
    keys: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    causal: u32,
    scale: f32,
};

comptime {
    std.debug.assert(@sizeOf(AttendArgs) == 40);
    std.debug.assert(@offsetOf(AttendArgs, "scale") == 36);
}

pub const DConfig = struct {
    hidden: usize = hidden,
    inter: usize = 6144,
    layers: usize = 5,
    heads: usize = q_heads,
    kv_heads: usize = kv_heads,
    head_dim: usize = head_dim,
    eps: f64 = 1e-6,
    theta: f64 = 10_000_000.0,
    window: usize = max_window,
    block: usize = 8,
    mask_id: usize = 248077,
    causal: bool = true,
    taps: [8]usize = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    ntaps: usize = 5,
    conv_k: usize = 2,
    conv_g: usize = 16,
    sel_rank: usize = sel_rank,
    sel_k: usize = top_k,
    out_mult: f64 = 1.0,
    softcap: f64 = 0.0,
    vocab: usize = 248320,

    pub fn tapList(c: *const DConfig) []const usize {
        return c.taps[0..c.ntaps];
    }

    pub fn convGroups(c: DConfig) usize {
        return c.hidden / c.conv_g;
    }

    pub fn dynWidth(c: DConfig) usize {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn ringBytes(c: DConfig) usize {
        return c.layers * 2 * c.window * kv_width * 2;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return error.BadDrafterConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = if (top.get("architectures")) |a| (if (a == .array and a.array.items.len > 0 and a.array.items[0] == .string) a.array.items[0].string else "") else "";
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;
        var c: DConfig = .{
            .hidden = try need(top, "hidden_size"),
            .inter = try need(top, "intermediate_size"),
            .layers = try need(top, "num_hidden_layers"),
            .heads = try need(top, "num_attention_heads"),
            .kv_heads = try need(top, "num_key_value_heads"),
            .head_dim = int(top, "head_dim") orelse return error.MissingField,
            .eps = num(top.get("rms_norm_eps") orelse return error.MissingField),
            .theta = if (top.get("rope_theta")) |v| num(v) else 0,
            .window = int(top, "sliding_window") orelse return error.MissingField,
            .block = try pick(df, top, "block_size"),
            .mask_id = try pick(df, top, "mask_token_id"),
            .causal = true,
            .taps = @splat(0),
            .ntaps = 0,
            .conv_k = try pick(df, top, "conv_kernel_size"),
            .conv_g = try pick(df, top, "conv_group_size"),
            .sel_rank = try pick(df, top, "selector_rank"),
            .sel_k = try pick(df, top, "selector_top_k"),
            .out_mult = pickNum(df, top, "output_multiplier", 1.0),
            .softcap = pickNum(df, top, "final_logit_softcapping", 0.0),
            .vocab = try need(top, "vocab_size"),
        };
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_theta")) |v| c.theta = num(v);
            if (!std.mem.eql(u8, str(rp.object, "rope_type") orelse "default", "default")) return error.UnsupportedRope;
            if (rp.object.get("partial_rotary_factor")) |v| if (num(v) != 1.0) return error.UnsupportedRope;
        };
        if (c.theta <= 0) return error.UnsupportedRope;
        if (boolean(top, "attention_bias")) return error.Unsupported;
        if (!std.mem.eql(u8, str(top, "hidden_act") orelse "silu", "silu")) return error.UnsupportedActivation;
        if (boolean(top, "use_gemma_norm")) return error.Unsupported;
        if (pickNum(df, top, "input_embedding_scale", 1.0) != 1.0) return error.Unsupported;
        if (pickNum(df, top, "attention_value_scale", 1.0) != 1.0) return error.Unsupported;
        if (pickBool(df, top, "attention_sink_bias")) return error.Unsupported;
        c.causal = if (top.get("is_causal")) |v| switch (v) {
            .bool => |b| b,
            .null => true,
            else => return error.BadDrafterConfig,
        } else true;
        const lt = top.get("layer_types") orelse return error.LayerPattern;
        if (lt != .array or lt.array.items.len != c.layers) return error.LayerPattern;
        for (lt.array.items) |t| if (t != .string or !std.mem.eql(u8, t.string, "sliding_attention")) return error.LayerPattern;
        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingField;
        if (ids != .array) return error.MissingField;
        for (ids.array.items) |v| {
            if (v != .integer or v.integer < 0) return error.BadTap;
            if (c.ntaps == c.taps.len) return error.TooManyTaps;
            c.taps[c.ntaps] = @intCast(v.integer);
            if (c.ntaps > 0 and c.taps[c.ntaps] <= c.taps[c.ntaps - 1]) return error.TapsOutOfOrder;
            c.ntaps += 1;
        }
        try c.check();
        return c;
    }

    pub fn check(c: DConfig) !void {
        if (c.head_dim != head_dim) return error.HeadDim;
        if (c.heads != q_heads or c.kv_heads != kv_heads) return error.HeadGroups;
        if (c.sel_k != top_k) return error.SelectorTopK;
        if (c.block < 2 or c.block > max_block) return error.BlockSize;
        if (c.conv_k != 2) return error.ConvKernel;
        if (c.hidden != hidden) return error.Hidden;
        if (c.ntaps != 5) return error.TapCount;
        if (c.conv_g == 0 or c.hidden % c.conv_g != 0) return error.ConvGroups;
        if (c.sel_rank != sel_rank) return error.SelectorRank;
        if (c.inter == 0 or c.inter % 256 != 0) return error.Intermediate;
        if (c.window == 0 or c.window > max_window) return error.Window;
        if (c.layers == 0 or c.layers > max_layers) return error.Layers;
    }
};

/// Positions a stream's sliding-window ring holds: [from, end).
pub const Cursor = struct {
    from: usize = 0,
    end: usize = 0,

    pub fn firstRow(pos0: usize, n: usize, skip_below: usize, ring: usize) usize {
        const keep = @max(skip_below, (pos0 + n) -| ring);
        return @min(n, keep -| pos0);
    }

    pub fn absorbed(c: *Cursor, pos0: usize, n: usize, lo: usize) void {
        const p = pos0 + lo;
        if (p > c.end or p < c.from) c.from = p;
        c.end = pos0 + n;
    }

    pub fn first(c: Cursor, committed: usize, window: usize) usize {
        return @max(c.from, committed -| (window - 1));
    }
};

pub fn invFreq(theta: f64) [64]f32 {
    var inv: [64]f32 = undefined;
    for (&inv, 0..) |*v, i| {
        v.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / 128.0));
    }
    return inv;
}

fn str(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}
fn int(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = o.get(k) orelse return null;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}
fn need(o: std.json.ObjectMap, k: []const u8) !usize {
    return int(o, k) orelse error.MissingField;
}
fn num(v: std.json.Value) f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch 0,
        else => 0,
    };
}
fn boolean(o: std.json.ObjectMap, k: []const u8) bool {
    const v = o.get(k) orelse return false;
    return v == .bool and v.bool;
}
fn pick(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) !usize {
    if (df) |d| if (int(d, k)) |v| return v;
    return int(top, k) orelse error.MissingField;
}
fn pickNum(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8, def: f64) f64 {
    if (df) |d| if (d.get(k)) |v| if (v != .null) return num(v);
    if (top.get(k)) |v| if (v != .null) return num(v);
    return def;
}
fn pickBool(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) bool {
    if (df) |d| if (d.get(k)) |v| return v == .bool and v.bool;
    return boolean(top, k);
}

test "dflash2 cursor sliding window skips early prompt chunks and tracks absorbed span" {
    try std.testing.expectEqual(@as(usize, 8192), Cursor.firstRow(0, 8192, 10000, 2048));
    try std.testing.expectEqual(@as(usize, 6144), Cursor.firstRow(0, 8192, 0, 2048));
    try std.testing.expectEqual(@as(usize, 2048), Cursor.firstRow(8192, 4096, 10000, 2048));
    try std.testing.expectEqual(@as(usize, 1808), Cursor.firstRow(8192, 2048, 10000, 2048));
    var c: Cursor = .{};
    c.absorbed(0, 8192, 6144);
    try std.testing.expectEqual(@as(usize, 6144), c.from);
    try std.testing.expectEqual(@as(usize, 8192), c.end);
    try std.testing.expectEqual(@as(usize, 6145), c.first(8192, 2048));
    c.absorbed(8192, 4, 0);
    try std.testing.expectEqual(@as(usize, 6144), c.from);
    try std.testing.expectEqual(@as(usize, 8196), c.end);
    try std.testing.expectEqual(@as(usize, 6149), c.first(8196, 2048));
}

test "dflash2 config parser validates Qwen4-35B-A3B DFlash2 schema" {
    const sample =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000000.0,
        \\  "sliding_window": 2048,
        \\  "is_causal": true,
        \\  "vocab_size": 248320,
        \\  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "mask_token_id": 248077,
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "output_multiplier": 1.0,
        \\    "final_logit_softcapping": null,
        \\    "attention_value_scale": null,
        \\    "target_layer_ids": [19, 23, 27, 31, 35]
        \\  }
        \\}
    ;
    const c = try DConfig.parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 5), c.layers);
    try std.testing.expectEqual(@as(usize, 8), c.block);
    try std.testing.expectEqual(@as(usize, 512), c.dynWidth());
    try std.testing.expectEqualSlices(usize, &.{ 19, 23, 27, 31, 35 }, c.tapList());
    const inv = invFreq(c.theta);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), inv[0], 1e-6);
}
