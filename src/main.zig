const std = @import("std");
const whisper = @import("root.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;

    // 1. Configure and load the model
    var context = try whisper.Context.initFromFile(
        "assets/ggml-tiny.en.bin",
        .{ .log_level = whisper.LogLevel.ERROR },
    );
    defer context.deinit();

    // 2. Transcribe audio using the real-time on_segment hook
    std.log.info("Starting transcription...", .{});
    try context.transcribeFromFile(
        io,
        allocator,
        "assets/sample-2.wav",
        .{
            .language = "en",
            .threads = 4,
            .on_segment = printSegment,
        },
    );
}

fn printSegment(user_data: ?*anyopaque, seg: whisper.Segment) void {
    _ = user_data;
    std.log.info("[{d}ms -> {d}ms]: {s}", .{ seg.startMs(), seg.endMs(), seg.text });
}
