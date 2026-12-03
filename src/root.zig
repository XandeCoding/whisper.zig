const std = @import("std");
pub const c = @import("c");

var LOG_LEVEL = LogLevel.DEBUG;

pub const WhisperError = error{
    InitializationError,
    TranscriptionFailed,
    InvalidWavHeader,
    InvalidWavData,
    UnsupportedFormat,
    UnsupportedChannels,
    UnsupportedSampleRate,
    UnsupportedBits,
};

pub const REQUIRED_SAMPLE_RATE: u32 = 16000;
pub const REQUIRED_CHANNELS: u16 = 1;
pub const REQUIRED_BITS_PER_SAMPLE: u16 = 16;

/// Validates that audio metadata conforms to Whisper's model requirements (16kHz mono 16-bit PCM)
pub fn validateWhisperFormat(header: audio.wav.WavHeader) !void {
    if (header.audio_format != audio.wav.AUDIO_FORMAT_PCM) return error.UnsupportedFormat;
    if (header.channels != REQUIRED_CHANNELS) return error.UnsupportedChannels;
    if (header.sample_rate != REQUIRED_SAMPLE_RATE) return error.UnsupportedSampleRate;
    if (header.bits_per_sample != REQUIRED_BITS_PER_SAMPLE) return error.UnsupportedBits;
}

pub const LogLevel = enum(u8) {
    NONE = 0,
    DEBUG = 1,
    INFO = 2,
    WARN = 3,
    ERROR = 4,
    CONT = 5,
};

pub const Segment = struct {
    /// Transcript text
    text: []const u8,
    /// Initial time in hundredths of a second
    t0: i64,
    /// End time in hundredths of a second
    t1: i64,

    /// Returns the start time in milliseconds
    pub fn startMs(self: Segment) i64 {
        return self.t0 * 10;
    }

    /// Returns the end time in milliseconds
    pub fn endMs(self: Segment) i64 {
        return self.t1 * 10;
    }

    // Returns the total duration in milliseconds
    pub fn durationMs(self: Segment) i64 {
        return (self.t1 - self.t0) * 10;
    }
};

pub const ContextOptions = struct {
    use_gpu: bool = false,
    flash_attn: bool = true,
    log_level: LogLevel = LogLevel.DEBUG,

    pub fn toC(self: ContextOptions) c.whisper_context_params {
        var params = c.whisper_context_default_params();
        params.use_gpu = self.use_gpu;
        params.flash_attn = self.flash_attn;

        return params;
    }
};

/// Callback invoked for each newly decoded segment.
/// Note: The memory pointed to by `segment.text` is only valid during the execution
/// of this callback. If you need to keep the text, duplicate it (e.g. with `allocator.dupe`).
pub const SegmentCallback = *const fn (user_data: ?*anyopaque, segment: Segment) void;

pub const SamplingStrategy = enum {
    greedy,
    beam_search,
};

/// Decoding profile controlling the trade-off between speed and transcription accuracy.
/// Use presets (`.fast`, `.balanced`, `.accurate`) or override individual fields.
pub const TranscribeProfile = struct {
    strategy: SamplingStrategy = .greedy,
    best_of: u8 = 2,
    beam_size: u8 = 5,
    temperature_inc: f32 = 0.4,

    pub const fast: TranscribeProfile = .{
        .strategy = .greedy,
        .best_of = 1,
        .temperature_inc = 0.0,
    };

    pub const balanced: TranscribeProfile = .{
        .strategy = .greedy,
        .best_of = 2,
        .temperature_inc = 0.4,
    };

    pub const accurate: TranscribeProfile = .{
        .strategy = .beam_search,
        .best_of = 5,
        .beam_size = 5,
        .temperature_inc = 0.2,
    };
};

pub const TranscribeOptions = struct {
    threads: u8 = 1,
    translate: bool = false,
    language: ?[:0]const u8 = null, // DEFAULT = AUTO_DETECT
    profile: TranscribeProfile = .balanced,

    chunk_duration_s: u32 = 30,
    on_segment: ?SegmentCallback = null,
    user_data: ?*anyopaque = null,

    pub fn toC(self: TranscribeOptions) c.whisper_full_params {
        const c_strategy: c.enum_whisper_sampling_strategy = switch (self.profile.strategy) {
            .greedy => c.WHISPER_SAMPLING_GREEDY,
            .beam_search => c.WHISPER_SAMPLING_BEAM_SEARCH,
        };
        var params = c.whisper_full_default_params(c_strategy);
        params.n_threads = @as(c_int, self.threads);
        params.translate = self.translate;
        params.temperature_inc = self.profile.temperature_inc;
        params.greedy.best_of = @as(c_int, self.profile.best_of);
        if (self.profile.strategy == .beam_search) {
            params.beam_search.beam_size = @as(c_int, self.profile.beam_size);
        }

        if (self.language) |language| {
            params.language = language.ptr;
        } else {
            params.language = null;
        }

        return params;
    }
};

pub const Context = struct {
    instance: *c.whisper_context,

    /// Init Whisper context from a file using it's path
    /// - `path` must be null terminated
    /// - `params` can be the default params or a customized struct
    pub fn initFromFile(path: [:0]const u8, options: ContextOptions) WhisperError!Context {
        // TODO: IMPROVE THIS GLOBAL USAGE
        LOG_LEVEL = options.log_level;
        c.whisper_log_set(handleLog, null);
        const instance = c.whisper_init_from_file_with_params(path.ptr, options.toC()) orelse {
            return error.InitializationError;
        };

        return Context{ .instance = instance };
    }

    /// Free the Whisper context
    pub fn deinit(self: *Context) void {
        c.whisper_free(self.instance);
    }

    /// Bring hardware information
    pub fn systemInfo() []const u8 {
        const info_ptr = c.whisper_print_system_info();
        return std.mem.span(info_ptr);
    }

    /// Transcribe audio from an in-memory byte slice (useful for Wasm / network)
    pub fn transcribeFromBytes(
        self: *Context,
        allocator: std.mem.Allocator,
        bytes: []const u8,
        options: TranscribeOptions,
    ) !void {
        const header = try audio.wav.parseHeaderFromBytes(bytes);
        try validateWhisperFormat(header);
        const chunk_samples = header.sample_rate * options.chunk_duration_s;
        var current_offset_samples: usize = 0;

        while (try audio.wav.readChunkFromBytes(header, allocator, bytes, current_offset_samples, chunk_samples)) |chunk| {
            defer allocator.free(chunk);

            try self.transcribeSamples(chunk, options);

            const chunk_offset_cs: i64 = @intCast((current_offset_samples * 100) / header.sample_rate);

            if (options.on_segment) |callback| {
                for (0..self.segmentCount()) |i| {
                    var seg = self.getSegment(i);
                    seg.t0 += chunk_offset_cs;
                    seg.t1 += chunk_offset_cs;
                    callback(options.user_data, seg);
                }
            }

            current_offset_samples += chunk.len;
        }
    }

    /// Transcribe the audio from a file path using positional reading in chunks
    pub fn transcribeFromFile(
        self: *Context,
        io: std.Io,
        allocator: std.mem.Allocator,
        audio_path: []const u8,
        options: TranscribeOptions,
    ) !void {
        const cwd = std.Io.Dir.cwd();
        const file = try cwd.openFile(io, audio_path, .{});
        defer file.close(io);

        const header = try audio.wav.parseHeaderFromFile(io, file);
        try validateWhisperFormat(header);
        const chunk_samples = header.sample_rate * options.chunk_duration_s;
        var current_offset_samples: usize = 0;

        while (try audio.wav.readChunkFromFile(io, file, header, allocator, current_offset_samples, chunk_samples)) |chunk| {
            defer allocator.free(chunk);

            try self.transcribeSamples(chunk, options);

            const chunk_offset_cs: i64 = @intCast((current_offset_samples * 100) / header.sample_rate);

            if (options.on_segment) |callback| {
                for (0..self.segmentCount()) |i| {
                    var seg = self.getSegment(i);
                    seg.t0 += chunk_offset_cs;
                    seg.t1 += chunk_offset_cs;
                    callback(options.user_data, seg);
                }
            }

            current_offset_samples += chunk.len;
        }
    }

    /// Transcribe the audio samples received
    pub fn transcribeSamples(
        self: *Context,
        samples: []const f32,
        options: TranscribeOptions,
    ) WhisperError!void {
        const params = options.toC();
        const result = c.whisper_full(
            self.instance,
            params,
            samples.ptr,
            @intCast(samples.len),
        );

        // All results different from zero are a not successful response
        if (result != 0) return error.TranscriptionFailed;
    }

    /// Count how many segments it's in the context
    pub fn segmentCount(self: *Context) usize {
        return @intCast(c.whisper_full_n_segments(self.instance));
    }

    /// Get a segment from context by it's index
    pub fn getSegment(self: *Context, index: usize) Segment {
        const i: c_int = @intCast(index);
        return Segment{
            .text = std.mem.span(c.whisper_full_get_segment_text(self.instance, i)),
            .t0 = c.whisper_full_get_segment_t0(self.instance, i),
            .t1 = c.whisper_full_get_segment_t1(self.instance, i),
        };
    }
};

pub const audio = struct {
    pub const wav = @import("audio/wav.zig");
    pub const pcm = @import("audio/pcm.zig");
};

/// Module to handle Logs
fn handleLog(
    level: c.ggml_log_level,
    text: [*c]const u8,
    user_data: ?*anyopaque,
) callconv(.c) void {
    if (LOG_LEVEL == LogLevel.NONE or level < @backingInt(LOG_LEVEL)) return;
    _ = user_data;

    switch (level) {
        @backingInt(LogLevel.DEBUG) => std.log.debug("{s}", .{text}),
        @backingInt(LogLevel.INFO) => std.log.info("{s}", .{text}),
        @backingInt(LogLevel.WARN) => std.log.warn("{s}", .{text}),
        @backingInt(LogLevel.ERROR) => std.log.err("{s}", .{text}),
        // TODO: MUST BE DEBUG?
        @backingInt(LogLevel.CONT) => std.log.debug("{s}", .{text}),
        else => {},
    }
}
