//! Opt-in DFlash2 Phase 1 target-tap dumper (TF_FLASHNEXT_DFLASH2_DUMP_DIR).
//! Captures both `s.mixed` (attn_hc readout) and `s.h` (4-stream residual) at layers 20, 24, 28, 32, 36.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");

pub const tap_layers = [_]usize{ 19, 23, 27, 31, 35 };
pub const ntaps: usize = tap_layers.len;
pub const dims: usize = wt.dims;
pub const wide: usize = wt.wide;
pub const streams_n: usize = wt.streams;
pub const vocab: usize = wt.vocab;
pub const header_bytes: usize = 24;

pub fn dumpDir() ?[]const u8 {
    const raw = std.c.getenv("TF_FLASHNEXT_DFLASH2_DUMP_DIR") orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

pub fn logitDumpPath() ?[]const u8 {
    const raw = std.c.getenv("TF_FLASHNEXT_LOGIT_DUMP") orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

/// Dump full [rows, vocab] bf16 logits from one prompt pass (`TF_FLASHNEXT_LOGIT_DUMP`).
pub fn writeLogitDump(gpa: std.mem.Allocator, io: std.Io, path: []const u8, dev: *const cuda.DeviceBuffer, ids: []const u32) !void {
    const n = ids.len;
    const lbytes = n * vocab * 2;
    const host = try gpa.alloc(u8, lbytes);
    defer gpa.free(host);
    try dev.download(0, host);
    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var hdr: [16]u8 = undefined;
    @memcpy(hdr[0..4], "LGT1");
    std.mem.writeInt(u32, hdr[4..8], @intCast(n), .little);
    std.mem.writeInt(u32, hdr[8..12], @intCast(vocab), .little);
    std.mem.writeInt(u32, hdr[12..16], 0, .little);
    try file.writeStreamingAll(io, &hdr);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(ids));
    try file.writeStreamingAll(io, host);
}

pub fn enabled() bool {
    return dumpDir() != null;
}

pub fn encodeHeader(pos0: u32, rows: u32) [header_bytes]u8 {
    var hdr: [header_bytes]u8 = undefined;
    @memcpy(hdr[0..4], "DFT1");
    std.mem.writeInt(u32, hdr[4..8], pos0, .little);
    std.mem.writeInt(u32, hdr[8..12], rows, .little);
    std.mem.writeInt(u32, hdr[12..16], @intCast(ntaps), .little);
    std.mem.writeInt(u32, hdr[16..20], @intCast(dims), .little);
    std.mem.writeInt(u32, hdr[20..24], @intCast(streams_n), .little);
    return hdr;
}

pub const Dumper = struct {
    dir: []const u8,
    cap: usize = 0,
    dev_mixed: ?cuda.DeviceBuffer = null,
    dev_streams: ?cuda.DeviceBuffer = null,
    host_mixed: []u8 = &.{},
    host_streams: []u8 = &.{},
    file: ?std.Io.File = null,
    seq_idx: usize = 0,

    pub fn init(dir: []const u8) Dumper {
        return .{ .dir = dir };
    }

    pub fn deinit(d: *Dumper, gpa: std.mem.Allocator, io: std.Io) void {
        if (d.file) |f| f.close(io);
        if (d.dev_mixed) |*b| b.free();
        if (d.dev_streams) |*b| b.free();
        if (d.host_mixed.len > 0) gpa.free(d.host_mixed);
        if (d.host_streams.len > 0) gpa.free(d.host_streams);
        d.* = .{ .dir = d.dir };
    }

    pub fn prepare(d: *Dumper, gpa: std.mem.Allocator, driver: *cuda.Driver, rows: usize) !batch.TapCapture {
        if (rows > d.cap) {
            if (d.dev_mixed) |*b| b.free();
            if (d.dev_streams) |*b| b.free();
            if (d.host_mixed.len > 0) gpa.free(d.host_mixed);
            if (d.host_streams.len > 0) gpa.free(d.host_streams);
            d.dev_mixed = null;
            d.dev_streams = null;
            d.host_mixed = &.{};
            d.host_streams = &.{};
            const mixed_bytes = rows * ntaps * dims * 2;
            const streams_bytes = rows * ntaps * wide * 2;
            d.dev_mixed = try cuda.DeviceBuffer.alloc(driver, mixed_bytes);
            errdefer if (d.dev_mixed) |*b| b.free();
            d.dev_streams = try cuda.DeviceBuffer.alloc(driver, streams_bytes);
            errdefer if (d.dev_streams) |*b| b.free();
            d.host_mixed = try gpa.alloc(u8, mixed_bytes);
            errdefer gpa.free(d.host_mixed);
            d.host_streams = try gpa.alloc(u8, streams_bytes);
            d.cap = rows;
        }
        return .{
            .mixed = d.dev_mixed.?.ptr,
            .streams = d.dev_streams.?.ptr,
            .layers = &tap_layers,
        };
    }

    pub fn flush(d: *Dumper, io: std.Io, pos0: usize, ids: []const u32) !void {
        const rows = ids.len;
        if (rows == 0) return;
        const mixed_bytes = rows * ntaps * dims * 2;
        const streams_bytes = rows * ntaps * wide * 2;
        try d.dev_mixed.?.download(0, d.host_mixed[0..mixed_bytes]);
        try d.dev_streams.?.download(0, d.host_streams[0..streams_bytes]);

        if (pos0 == 0 or d.file == null) {
            if (d.file) |f| f.close(io);
            d.file = null;
            var path_buf: [512]u8 = undefined;
            const path = try std.fmt.bufPrint(&path_buf, "{s}/seq_{d:0>4}.bin", .{ d.dir, d.seq_idx });
            d.seq_idx += 1;
            d.file = try std.Io.Dir.cwd().createFile(io, path, .{});
        }
        const f = d.file.?;
        const hdr = encodeHeader(@intCast(pos0), @intCast(rows));
        try f.writeStreamingAll(io, &hdr);
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(ids));
        try f.writeStreamingAll(io, d.host_mixed[0..mixed_bytes]);
        try f.writeStreamingAll(io, d.host_streams[0..streams_bytes]);
    }
};

test "dflash2 dump header encoding and tap layer schedule" {
    const hdr = encodeHeader(128, 7);
    try std.testing.expectEqualStrings("DFT1", hdr[0..4]);
    try std.testing.expectEqual(@as(u32, 128), std.mem.readInt(u32, hdr[4..8], .little));
    try std.testing.expectEqual(@as(u32, 7), std.mem.readInt(u32, hdr[8..12], .little));
    try std.testing.expectEqual(@as(u32, 5), std.mem.readInt(u32, hdr[12..16], .little));
    try std.testing.expectEqual(@as(u32, dims), std.mem.readInt(u32, hdr[16..20], .little));
    try std.testing.expectEqual(@as(u32, streams_n), std.mem.readInt(u32, hdr[20..24], .little));
    // Tap IDs 19, 23, 27, 31, 35 are captured at layer == tap_id + 1 (20, 24, 28, 32, 36).
    const expected_capture_layers = [_]usize{ 20, 24, 28, 32, 36 };
    for (tap_layers, expected_capture_layers) |tid, cap_layer| {
        try std.testing.expectEqual(cap_layer, tid + 1);
    }
}
