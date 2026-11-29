const std = @import("std");
const whisper = @import("whisper");

test "whisper initialization with default params" {
    const options = whisper.ContextOptions.toC(.{});
    try std.testing.expect(options.use_gpu == false);
    try std.testing.expect(options.flash_attn == false);
}

test "extract wav samples from file" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    const samples = try whisper.audio.wav.fromFile(io, allocator, "assets/jfk.wav");
    defer allocator.free(samples);

    try std.testing.expectEqual(176000, samples.len);
    try std.testing.expectEqual(0.000030517578, samples[1000]);
    try std.testing.expectEqual(-0.003967285, samples[50000]);
    try std.testing.expectEqual(-0.013916016, samples[175999]);
}

test "receive error extracting invalid wav sample" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    try std.testing.expectError(
        error.UnsupportedSampleRate,
        whisper.audio.wav.fromFile(io, allocator, "assets/invalid_audio.wav"),
    );
}

test "wav parse header and chunk reading with reader" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    const file = try std.Io.Dir.cwd().openFile(io, "assets/jfk.wav", .{});
    defer file.close(io);

    const file_len = try file.length(io);
    const bytes = try allocator.alloc(u8, file_len);
    defer allocator.free(bytes);
    _ = try file.readPositionalAll(io, bytes, 0);

    const header = try whisper.audio.wav.parseHeaderFromBytes(bytes);

    try std.testing.expectEqual(1, header.channels);
    try std.testing.expectEqual(16000, header.sample_rate);
    try std.testing.expectEqual(16, header.bits_per_sample);
    try std.testing.expectEqual(176000, header.totalSamples());
    try std.testing.expectEqual(11000, header.durationMs());
    try std.testing.expect(header.data_start >= 44);

    // Read a 1-second chunk (16000 samples)
    const chunk = (try whisper.audio.wav.readChunkFromBytes(header, allocator, bytes, 0, 16000)).?;
    defer allocator.free(chunk);
    try std.testing.expectEqual(16000, chunk.len);
}

test "readChunkFromBytes returns EndOfStream for truncated bytes" {
    const allocator = std.testing.allocator;

    const dummy_header = whisper.audio.wav.WavHeader{
        .audio_format = whisper.audio.wav.AUDIO_FORMAT_PCM,
        .channels = whisper.audio.wav.REQUIRED_CHANNELS,
        .sample_rate = whisper.audio.wav.REQUIRED_SAMPLE_RATE,
        .bits_per_sample = whisper.audio.wav.REQUIRED_BITS_PER_SAMPLE,
        .data_size = 1000,
        .data_start = 44,
    };

    const truncated_bytes = [_]u8{0} ** 54;

    try std.testing.expectError(
        error.EndOfStream,
        whisper.audio.wav.readChunkFromBytes(dummy_header, allocator, &truncated_bytes, 0, 500),
    );
}

const HookCollector = struct {
    count: usize = 0,

    pub fn onSegment(user_data: ?*anyopaque, segment: whisper.Segment) void {
        const self: *HookCollector = @ptrCast(@alignCast(user_data.?));
        self.count += 1;
        _ = segment;
    }
};

test "transcript with on_segment hook" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var context = try whisper.Context.initFromFile(
        "assets/ggml-tiny.en.bin",
        .{},
    );
    defer context.deinit();

    var collector = HookCollector{};

    try context.transcribeFromFile(
        io,
        allocator,
        "assets/jfk.wav",
        .{
            .language = "en",
            .threads = 1,
            .on_segment = HookCollector.onSegment,
            .user_data = &collector,
        },
    );

    try std.testing.expectEqual(2, collector.count);
}

test "transcript silence" {
    var context = try whisper.Context.initFromFile(
        "assets/ggml-tiny.en.bin",
        .{},
    );
    defer context.deinit();

    const samples: [16000]f32 = @splat(0.0);
    try context.transcribeSamples(&samples, .{});
    const count = context.segmentCount();

    try std.testing.expectEqual(count, 1);
    const segment = context.getSegment(0);
    try std.testing.expectEqual(segment.t0, 0);
    try std.testing.expectEqual(segment.startMs(), 0);
    try std.testing.expectEqual(segment.t1, 1000);
    try std.testing.expectEqual(segment.endMs(), 10000);
    try std.testing.expectEqualStrings(segment.text, " [BLANK_AUDIO]");
    try std.testing.expectEqual(segment.durationMs(), 10000);
}

test "transcript small audio" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var context = try whisper.Context.initFromFile(
        "assets/ggml-tiny.en.bin",
        .{},
    );
    defer context.deinit();

    try context.transcribeFromFile(
        io,
        allocator,
        "assets/jfk.wav",
        // Running with only one thread to be more deterministic
        .{ .language = "en", .threads = 1 },
    );

    try std.testing.expectEqual(2, context.segmentCount());
    try std.testing.expectEqualStrings(
        " And so my fellow Americans ask not what your country can do for you",
        context.getSegment(0).text,
    );
    try std.testing.expectEqual(8000, context.getSegment(0).durationMs());
    try std.testing.expectEqualStrings(
        " ask what you can do for your country.",
        context.getSegment(1).text,
    );
    try std.testing.expectEqual(3000, context.getSegment(1).durationMs());
}
