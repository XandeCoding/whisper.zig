const std = @import("std");

pub const I16_SCALE: f32 = 32768.0;

pub const AUDIO_FORMAT_PCM: u16 = 1;
pub const REQUIRED_CHANNELS: u16 = 1;
pub const REQUIRED_SAMPLE_RATE: u32 = 16000;
pub const REQUIRED_BITS_PER_SAMPLE: u16 = 16;

pub const WavError = error{
    InvalidHeader,
    MissingFmtChunk,
    UnsupportedFormat,
    UnsupportedChannels,
    UnsupportedSampleRate,
    UnsupportedBits,
    MissingDataChunk,
    EndOfStream,
    ReadFailed,
};

/// Metadata extracted from the WAV file header
pub const WavHeader = struct {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_size: u32,
    data_start: usize, // Exact byte offset where PCM audio samples begin

    /// Total number of audio samples available in the data chunk
    pub fn totalSamples(self: WavHeader) usize {
        const bytes_per_sample = @as(usize, self.bits_per_sample / 8);
        if (bytes_per_sample == 0) return 0;
        return @as(usize, self.data_size) / bytes_per_sample;
    }

    /// Approximate audio duration in milliseconds
    pub fn durationMs(self: WavHeader) u64 {
        if (self.sample_rate == 0) return 0;
        return (@as(u64, self.totalSamples()) * 1000) / self.sample_rate;
    }
};

/// Format metadata read from the "fmt " chunk
const FmtChunk = struct {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
};

/// Information about where the audio data chunk is located
const DataLocation = struct {
    size: u32,
    start_offset: usize,
};

/// Reads and validates the 12-byte RIFF/WAVE container header
/// Reference: http://tiny.systems/software/soundProgrammer/WavFormatDocs.pdf
fn readRiffHeader(reader: *std.Io.Reader) !void {
    // RIFF 12-byte header layout:
    // - 0..4:  "RIFF" magic ID
    // - 4..8:  ChunkSize (file size minus 8 bytes, skipped for streaming)
    // - 8..12: "WAVE" format identifier
    var header: [12]u8 = undefined;
    reader.readSliceAll(&header) catch return error.InvalidHeader;

    const is_riff = std.mem.eql(u8, header[0..4], "RIFF");
    const is_wave = std.mem.eql(u8, header[8..12], "WAVE");

    if (!is_riff or !is_wave) {
        return error.InvalidHeader;
    }
}

/// Reads the audio format fields from the "fmt " chunk
/// Reference: http://tiny.systems/software/soundProgrammer/WavFormatDocs.pdf
fn readFmtChunk(reader: *std.Io.Reader, chunk_size: u32) !FmtChunk {
    if (chunk_size < 16) return error.InvalidHeader;

    // fmt subchunk layout (16 bytes base):
    // - 0..2:   AudioFormat (1 = PCM)
    // - 2..4:   NumChannels (1 = Mono)
    // - 4..8:   SampleRate  (e.g. 16000)
    // - 8..12:  ByteRate    (SampleRate * NumChannels * BitsPerSample/8, ignored)
    // - 12..14: BlockAlign  (NumChannels * BitsPerSample/8, ignored)
    // - 14..16: BitsPerSample (e.g. 16)
    var fmt_bytes: [16]u8 = undefined;
    reader.readSliceAll(&fmt_bytes) catch return error.ReadFailed;

    const audio_format = std.mem.readInt(u16, fmt_bytes[0..2], .little);
    const channels = std.mem.readInt(u16, fmt_bytes[2..4], .little);
    const sample_rate = std.mem.readInt(u32, fmt_bytes[4..8], .little);
    const bits_per_sample = std.mem.readInt(u16, fmt_bytes[14..16], .little);

    // If chunk has extended header bytes (e.g. cbSize), discard them
    if (chunk_size > 16) {
        _ = reader.discard(.limited(chunk_size - 16)) catch return error.ReadFailed;
    }

    return FmtChunk{
        .audio_format = audio_format,
        .channels = channels,
        .sample_rate = sample_rate,
        .bits_per_sample = bits_per_sample,
    };
}

/// Validates that the audio matches Whisper's required input parameters
fn validateAudioFormat(fmt: FmtChunk) !void {
    if (fmt.audio_format != AUDIO_FORMAT_PCM) return error.UnsupportedFormat;
    if (fmt.channels != REQUIRED_CHANNELS) return error.UnsupportedChannels;
    if (fmt.sample_rate != REQUIRED_SAMPLE_RATE) return error.UnsupportedSampleRate;
    if (fmt.bits_per_sample != REQUIRED_BITS_PER_SAMPLE) return error.UnsupportedBits;
}

/// Scans chunks starting after RIFF (byte 12) to locate the "data" payload offset and "fmt " metadata
fn scanChunks(reader: *std.Io.Reader) !struct { fmt: FmtChunk, data: DataLocation } {
    var current_offset: usize = 12; // starts right after RIFF container header
    var maybe_fmt: ?FmtChunk = null;
    var maybe_data: ?DataLocation = null;

    while (maybe_data == null) {
        var chunk_id: [4]u8 = undefined;
        reader.readSliceAll(&chunk_id) catch |err| switch (err) {
            error.EndOfStream => return error.MissingDataChunk,
            else => return error.ReadFailed,
        };

        const chunk_size = reader.takeInt(u32, .little) catch return error.ReadFailed;
        current_offset += 8; // chunk_id (4 bytes) + chunk_size (4 bytes)

        if (std.mem.eql(u8, &chunk_id, "fmt ")) {
            maybe_fmt = try readFmtChunk(reader, chunk_size);
            current_offset += chunk_size;
        } else if (std.mem.eql(u8, &chunk_id, "data")) {
            maybe_data = DataLocation{
                .size = chunk_size,
                .start_offset = current_offset,
            };
        } else {
            // Discard unneeded chunk bytes
            _ = reader.discard(.limited(chunk_size)) catch return error.ReadFailed;
            current_offset += chunk_size;
        }
    }

    const fmt = maybe_fmt orelse return error.MissingFmtChunk;
    const data = maybe_data orelse return error.MissingDataChunk;

    return .{ .fmt = fmt, .data = data };
}

/// Parses the full WAV header from a reader, returning a complete WavHeader including data_start
pub fn parseHeader(reader: *std.Io.Reader) !WavHeader {
    try readRiffHeader(reader);

    const scanned = try scanChunks(reader);
    try validateAudioFormat(scanned.fmt);

    return WavHeader{
        .audio_format = scanned.fmt.audio_format,
        .channels = scanned.fmt.channels,
        .sample_rate = scanned.fmt.sample_rate,
        .bits_per_sample = scanned.fmt.bits_per_sample,
        .data_size = scanned.data.size,
        .data_start = scanned.data.start_offset,
    };
}

/// Convenience function: parses header directly from an in-memory byte slice
pub fn parseHeaderFromBytes(bytes: []const u8) !WavHeader {
    var mem_reader = std.Io.Reader.fixed(bytes);
    return parseHeader(&mem_reader);
}

/// Convenience function: parses header directly from a file on disk
pub fn parseHeaderFromFile(io: std.Io, file: std.Io.File) !WavHeader {
    var file_buf: [4096]u8 = undefined;
    var file_reader = std.Io.File.Reader.init(file, io, &file_buf);
    return parseHeader(&file_reader.interface);
}

pub const BYTES_PER_SAMPLE_PCM16: usize = 2;

/// Describes the exact boundaries (in sample count and in bytes) for an audio chunk
const ChunkRange = struct {
    sample_count: usize,
    byte_start: usize,
    byte_length: usize,
};

/// Calculates the chunk range to read, respecting the audio boundaries.
/// Returns null if the offset has already reached or exceeded total samples.
fn calculateChunkRange(
    header: WavHeader,
    offset_samples: usize,
    max_samples: usize,
) ?ChunkRange {
    const total = header.totalSamples();
    if (offset_samples >= total) return null;

    const remaining = total - offset_samples;
    const count = @min(max_samples, remaining);
    if (count == 0) return null;

    return ChunkRange{
        .sample_count = count,
        .byte_start = header.data_start + (offset_samples * BYTES_PER_SAMPLE_PCM16),
        .byte_length = count * BYTES_PER_SAMPLE_PCM16,
    };
}

/// Decodes little-endian PCM16 raw bytes into normalized f32 samples
fn decodePcm16(raw_bytes: []const u8, out_samples: []f32) void {
    for (out_samples, 0..) |*sample, i| {
        const raw_sample = std.mem.readInt(
            i16,
            raw_bytes[i * 2 .. i * 2 + 2][0..2],
            .little,
        );
        sample.* = @as(f32, @floatFromInt(raw_sample)) / I16_SCALE;
    }
}

/// Reads a chunk of samples directly from a file at a specific sample offset
pub fn readChunkFromFile(
    io: std.Io,
    file: std.Io.File,
    header: WavHeader,
    allocator: std.mem.Allocator,
    offset_samples: usize,
    max_samples: usize,
) !?[]f32 {
    const range = calculateChunkRange(
        header,
        offset_samples,
        max_samples,
    ) orelse return null;

    const raw_bytes = try allocator.alloc(u8, range.byte_length);
    defer allocator.free(raw_bytes);

    const bytes_read = try file.readPositionalAll(
        io, raw_bytes, range.byte_start,
    );
    if (bytes_read != range.byte_length) return error.EndOfStream;

    const samples = try allocator.alloc(f32, range.sample_count);
    errdefer allocator.free(samples);

    decodePcm16(raw_bytes, samples);

    return samples;
}

/// Reads a chunk of samples directly from an in-memory slice of WAV file bytes
pub fn readChunkFromBytes(
    header: WavHeader,
    allocator: std.mem.Allocator,
    bytes: []const u8,
    offset_samples: usize,
    max_samples: usize,
) !?[]f32 {
    const range = calculateChunkRange(
        header,
        offset_samples,
        max_samples,
    ) orelse return null;
    
    const range_byte_end = range.byte_start + range.byte_length;
    if (range_byte_end > bytes.len) return error.EndOfStream;

    const chunk_bytes = bytes[
        range.byte_start .. range_byte_end
    ];

    const samples = try allocator.alloc(f32, range.sample_count);
    errdefer allocator.free(samples);

    decodePcm16(chunk_bytes, samples);

    return samples;
}

/// Convenience function: reads all samples from memory slice
pub fn fromBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) ![]f32 {
    const header = try parseHeaderFromBytes(bytes);
    const total_samples = header.totalSamples();

    const maybe_samples = try readChunkFromBytes(
        header,
        allocator,
        bytes,
        0,
        total_samples,
    );

    return maybe_samples orelse &[_]f32{};
}

/// Convenience function: reads all samples from a file on disk
pub fn fromFile(
    io: std.Io,
    allocator: std.mem.Allocator,
    file_path: []const u8,
) ![]f32 {
    const cwd = std.Io.Dir.cwd();
    const file = try cwd.openFile(io, file_path, .{});
    defer file.close(io);

    const header = try parseHeaderFromFile(io, file);
    const total_samples = header.totalSamples();

    const maybe_samples = try readChunkFromFile(
        io,
        file,
        header,
        allocator,
        0,
        total_samples,
    );

    return maybe_samples orelse &[_]f32{};
}
