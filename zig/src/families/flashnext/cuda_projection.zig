//! Owned affine or native lane projections; packed device views borrow these exact buffers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Projection = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    n: usize,
    k: usize,
    native: ?cuda.qmmf.Weight = null,

    pub fn free(self: *Projection) void {
        self.w.free();
        self.s.free();
        self.b.free();
    }

    pub fn empty(d: *const cuda.Driver) Projection {
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
    }
};

pub const DenseMxfp8 = enum { off, layers, all, nohc };

pub fn denseMxfp8Mode() DenseMxfp8 {
    const raw = std.c.getenv("TF_FLASHNEXT_DENSE_MXFP8") orelse return .off;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "1")) return .layers;
    if (std.mem.eql(u8, s, "all")) return .all;
    if (std.mem.eql(u8, s, "nohc")) return .nohc;
    return .off;
}

pub const DenseNvfp4 = enum { off, safe, layers, all };

pub fn denseNvfp4Mode() DenseNvfp4 {
    const raw = std.c.getenv("TF_FLASHNEXT_DENSE_NVFP4") orelse return .off;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "safe") or std.mem.eql(u8, s, "nohc")) return .safe;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "layers")) return .layers;
    if (std.mem.eql(u8, s, "all")) return .all;
    return .off;
}

fn encodeE4m3Pos(val: f32) u8 {
    if (!(val > 0)) return 0;
    const v = @min(val, 448.0);
    if (v < 0.001953125) return 0;
    if (v < 0.015625) {
        const m: u32 = @intFromFloat(@round(v * 512.0));
        return @intCast(@max(1, @min(7, m)));
    }
    const e_f = @floor(@log2(v));
    var exp: i32 = @intFromFloat(e_f);
    const pow2 = std.math.pow(f32, 2.0, e_f);
    var mant: i32 = @intFromFloat(@round((v / pow2 - 1.0) * 8.0));
    if (mant >= 8) {
        mant = 0;
        exp += 1;
    }
    const biased = exp + 7;
    if (biased <= 0) return 1;
    if (biased >= 15) return 0x7E;
    const code: u8 = @intCast((biased << 3) | mant);
    return @min(code, 0x7E);
}

fn encodeE2m1(v: f32) u8 {
    const sign: u8 = if (v < 0) 8 else 0;
    const a = @abs(v);
    const mag: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    return sign | mag;
}

/// Quantize a row-major BF16 weight [n, k] into NVFP4 (group-16 E4M3 scales + E2M1 codes + FP32 global scale) on load.
pub fn denseAsNvfp4(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    var max_abs: f32 = 0;
    for (0..count) |idx| {
        const bits = std.mem.readInt(u16, t.bytes[idx * 2 ..][0..2], .little);
        const f: f32 = @bitCast(@as(u32, bits) << 16);
        const a = @abs(f);
        if (a > max_abs) max_abs = a;
    }
    const global: f32 = if (max_abs > 0) max_abs / (448.0 * 6.0) else 1.0;
    const groups = k / 16;
    const raw_codes = try gpa.alloc(u8, count / 2);
    defer gpa.free(raw_codes);
    const raw_scales = try gpa.alloc(u8, n * groups);
    defer gpa.free(raw_scales);
    for (0..n) |row| {
        const row_src = t.bytes[row * k * 2 ..][0 .. k * 2];
        const row_codes = raw_codes[row * (k / 2) ..][0 .. k / 2];
        const row_scales = raw_scales[row * groups ..][0..groups];
        for (0..groups) |g| {
            var vals: [16]f32 = undefined;
            var gmax: f32 = 0;
            for (0..16) |j| {
                const bits = std.mem.readInt(u16, row_src[(g * 16 + j) * 2 ..][0..2], .little);
                const f: f32 = @bitCast(@as(u32, bits) << 16);
                vals[j] = f;
                const a = @abs(f);
                if (a > gmax) gmax = a;
            }
            const sc_byte = encodeE4m3Pos(gmax / (6.0 * global));
            row_scales[g] = sc_byte;
            const sc_val: f32 = @floatCast(core.quant.fp8.e4m3(sc_byte));
            const inv: f32 = if (sc_val > 0) 1.0 / (sc_val * global) else 0.0;
            for (0..8) |p| {
                const lo = encodeE2m1(vals[p * 2] * inv);
                const hi = encodeE2m1(vals[p * 2 + 1] * inv);
                row_codes[g * 8 + p] = lo | (hi << 4);
            }
        }
    }
    const npad = cuda.nvfp4.padded(n);
    const words = try gpa.alloc(u32, (npad / 64) * (k / 64) * 512);
    defer gpa.free(words);
    const scales = try gpa.alloc(u8, npad * groups);
    defer gpa.free(scales);
    cuda.nvfp4.packWords(words, raw_codes, n, k);
    cuda.nvfp4.packScales(scales, raw_scales, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(words));
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.nvfp4.weight(p.w.ptr, p.s.ptr, global, n, k);
    return p;
}

fn encodeE4m3(v: f32) u8 {
    const u: u32 = @bitCast(v);
    const sign: u8 = @intCast((u >> 24) & 0x80);
    const abs_u: u32 = u & 0x7FFFFFFF;
    if (abs_u >= 0x43E00000) return sign | 0x7E; // >= 448.0
    if (abs_u < 0x3A800000) return sign; // < 2^-10 (halfway to min subnormal 2^-9)
    if (abs_u < 0x3C800000) { // subnormal < 2^-6
        const scaled = @abs(v) * 512.0;
        const lo: u32 = @intFromFloat(@floor(scaled));
        const frac = scaled - @as(f32, @floatFromInt(lo));
        const m: u32 = if (frac > 0.5 or (frac == 0.5 and (lo & 1) == 1)) lo + 1 else lo;
        return sign | @as(u8, @intCast(m));
    }
    const exp_f32: i32 = @as(i32, @intCast(abs_u >> 23)) - 127;
    var biased: u32 = @intCast(exp_f32 + 7);
    var mant: u32 = (abs_u >> 20) & 7;
    const rem: u32 = abs_u & 0xFFFFF;
    const half_bit: u32 = 1 << 19;
    if (rem > half_bit or (rem == half_bit and (mant & 1) == 1)) {
        mant += 1;
        if (mant == 8) {
            mant = 0;
            biased += 1;
        }
    }
    if (biased >= 15 and mant >= 7) return sign | 0x7E;
    return sign | @as(u8, @intCast((biased << 3) | mant));
}

/// Quantize a row-major BF16 weight [n, k] into OCP MXFP8 (group-32 UE8M0 scales + E4M3 codes) on load.
pub fn denseAsMxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const raw_codes = try gpa.alloc(u8, count);
    defer gpa.free(raw_codes);
    const raw_scales = try gpa.alloc(u8, count / 32);
    defer gpa.free(raw_scales);
    const groups_per_row = k / 32;
    for (0..n) |row| {
        const row_src = t.bytes[row * k * 2 ..][0 .. k * 2];
        const row_codes = raw_codes[row * k ..][0..k];
        const row_scales = raw_scales[row * groups_per_row ..][0..groups_per_row];
        for (0..groups_per_row) |g| {
            var vals: [32]f32 = undefined;
            var max_abs: f32 = 0;
            for (0..32) |j| {
                const bits = std.mem.readInt(u16, row_src[(g * 32 + j) * 2 ..][0..2], .little);
                const f: f32 = @bitCast(@as(u32, bits) << 16);
                vals[j] = f;
                const a = @abs(f);
                if (a > max_abs) max_abs = a;
            }
            if (max_abs == 0) {
                row_scales[g] = 127;
                @memset(row_codes[g * 32 ..][0..32], 0);
                continue;
            }
            const mu: u32 = @bitCast(max_abs);
            const max_exp: i32 = @as(i32, @intCast((mu >> 23) & 0xFF)) - 127;
            // 448.0 = 1.75 * 2^8; if mantissa > 1.75 (0x600000), bump exponent by 1 so max_abs / scale <= 448.0.
            const scale_exp: i32 = if ((mu & 0x007FFFFF) > 0x00600000) max_exp - 7 else max_exp - 8;
            const scale_byte: u8 = @intCast(std.math.clamp(scale_exp + 127, 1, 254));
            row_scales[g] = scale_byte;
            const inv_scale: f32 = @bitCast(@as(u32, @intCast(254 - @as(u32, scale_byte))) << 23);
            for (0..32) |j| row_codes[g * 32 + j] = encodeE4m3(vals[j] * inv_scale);
        }
    }
    return mxfp8(
        gpa,
        driver,
        .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = raw_codes },
        .{ .dtype = .u8, .rank = 2, .shape = .{ n, groups_per_row, 1, 1, 1 }, .bytes = raw_scales },
    );
}

/// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const input = try gpa.alloc(u16, count);
    defer gpa.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
    const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer gpa.free(tiled);
    cuda.qmmf.packBf16(tiled, input, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
    p.n = n;
    p.k = k;
    p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
    return p;
}

/// E4M3 codes and UE8M0 group-32 scales are permuted only; calibration metadata is not applied as another scale.
pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
    if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
        return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, codes.len / 32);
    defer gpa.free(scales);
    cuda.mxfp8.packCodes(codes, w.bytes, n, k);
    cuda.mxfp8.packScales(scales, s.bytes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}
