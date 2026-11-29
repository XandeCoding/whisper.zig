const std = @import("std");
const whisper = @import("root.zig");

export fn getWavFileSamples(file_path: []const u8) ![]f32 {
    const allocator = std.heap.wasm_allocator;
    const io: std.Io.Threaded = .init_single_threaded;

    return whisper.getWavFileSamples(io, allocator, file_path);
}
