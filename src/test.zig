const std = @import("std");
const whisper = @import("whisper");

test "whisper initialization with default params" {
    const options = whisper.ContextOptions.toC(.{});
    try std.testing.expect(options.use_gpu == false);
    try std.testing.expect(options.flash_attn == true);
}

test "transcribe options profile presets and custom overrides" {
    const greedy_c: c_uint = @intCast(whisper.c.WHISPER_SAMPLING_GREEDY);
    const beam_c: c_uint = @intCast(whisper.c.WHISPER_SAMPLING_BEAM_SEARCH);

    const default_params = whisper.TranscribeOptions.toC(.{});
    try std.testing.expectEqual(greedy_c, default_params.strategy);
    try std.testing.expectEqual(@as(c_int, 2), default_params.greedy.best_of);
    try std.testing.expectEqual(@as(f32, 0.4), default_params.temperature_inc);

    const fast_params = whisper.TranscribeOptions.toC(.{ .profile = .fast });
    try std.testing.expectEqual(greedy_c, fast_params.strategy);
    try std.testing.expectEqual(@as(c_int, 1), fast_params.greedy.best_of);
    try std.testing.expectEqual(@as(f32, 0.0), fast_params.temperature_inc);

    const accurate_params = whisper.TranscribeOptions.toC(.{ .profile = .accurate });
    try std.testing.expectEqual(beam_c, accurate_params.strategy);
    try std.testing.expectEqual(@as(c_int, 5), accurate_params.beam_search.beam_size);
    try std.testing.expectEqual(@as(c_int, 5), accurate_params.greedy.best_of);
    try std.testing.expectEqual(@as(f32, 0.2), accurate_params.temperature_inc);

    const custom_params = whisper.TranscribeOptions.toC(.{
        .profile = .{ .best_of = 3, .temperature_inc = 0.2 },
    });
    try std.testing.expectEqual(greedy_c, custom_params.strategy);
    try std.testing.expectEqual(@as(c_int, 3), custom_params.greedy.best_of);
    try std.testing.expectEqual(@as(f32, 0.2), custom_params.temperature_inc);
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

test "receive error validating invalid sample rate for whisper" {
    const io = std.testing.io;

    const file = try std.Io.Dir.cwd().openFile(io, "assets/invalid_audio.wav", .{});
    defer file.close(io);

    const header = try whisper.audio.wav.parseHeaderFromFile(io, file);
    try std.testing.expectError(
        error.UnsupportedSampleRate,
        whisper.validateWhisperFormat(header),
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
        .channels = whisper.REQUIRED_CHANNELS,
        .sample_rate = whisper.REQUIRED_SAMPLE_RATE,
        .bits_per_sample = whisper.REQUIRED_BITS_PER_SAMPLE,
        .data_size = 1000,
        .data_start = 44,
    };

    const truncated_bytes: [54]u8 = @splat(0);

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

test "pcm decodePcm16 values" {
    const raw = [_]u8{
        0x00, 0x00, // 0
        0x00, 0x40, // 16384 (0x4000)
        0x00, 0x80, // -32768 (0x8000)
        0xFF, 0x7F, // 32767 (0x7FFF)
    };
    var samples: [4]f32 = undefined;
    whisper.audio.pcm.decodePcm16(&raw, &samples);

    try std.testing.expectApproxEqAbs(@as(f32, 0.0), samples[0], 0.0001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), samples[1], 0.0001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), samples[2], 0.0001);
    try std.testing.expectApproxEqAbs(@as(f32, 32767.0 / 32768.0), samples[3], 0.0001);
}

test "pcm calculateChunkRange behavior" {
    // 1. Happy path: total 1000, base_offset 44, 2 bytes/sample, offset 0, max 500
    const r1 = whisper.audio.pcm.calculateChunkRange(1000, 44, 2, 0, 500).?;
    try std.testing.expectEqual(500, r1.sample_count);
    try std.testing.expectEqual(44, r1.byte_start);
    try std.testing.expectEqual(1000, r1.byte_length);

    // 2. Partial last chunk: offset 900, max 500 of 1000 -> 100 samples remaining
    const r2 = whisper.audio.pcm.calculateChunkRange(1000, 44, 2, 900, 500).?;
    try std.testing.expectEqual(100, r2.sample_count);
    try std.testing.expectEqual(44 + 900 * 2, r2.byte_start);
    try std.testing.expectEqual(200, r2.byte_length);

    // 3. At the end: offset >= total -> returns null
    const r3 = whisper.audio.pcm.calculateChunkRange(1000, 44, 2, 1000, 500);
    try std.testing.expect(r3 == null);

    // 4. Past the end: offset > total -> returns null
    const r4 = whisper.audio.pcm.calculateChunkRange(1000, 44, 2, 1200, 500);
    try std.testing.expect(r4 == null);

    // 5. max_samples == 0 -> returns null
    const r5 = whisper.audio.pcm.calculateChunkRange(1000, 44, 2, 0, 0);
    try std.testing.expect(r5 == null);
}
