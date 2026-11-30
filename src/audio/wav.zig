const std = @import("std");
pub const pcm = @import("pcm.zig");

pub const AUDIO_FORMAT_PCM: u16 = 1;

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

/// Location and size of a chunk's data payload in the WAV stream
const ChunkLocation = struct {
    size: u32,
    payload_offset: usize,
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

pub const RIFF_HEADER_SIZE: usize = 12;

/// Reads an 8-byte chunk header (4-byte ID + 4-byte size)
const ChunkHeader = struct {
    id: [4]u8,
    size: u32,
};

fn readChunkHeader(reader: *std.Io.Reader) !ChunkHeader {
    var bytes: [8]u8 = undefined;
    reader.readSliceAll(&bytes) catch |err| switch (err) {
        error.EndOfStream => return error.EndOfStream,
        else => return error.ReadFailed,
    };
    return ChunkHeader{
        .id = bytes[0..4].*,
        .size = std.mem.readInt(u32, bytes[4..8], .little),
    };
}

/// Calculates the padding required by RIFF for 2-byte word alignment
fn chunkPadding(size: u32) usize {
    return size % 2;
}

/// Skips the payload of a chunk including any 1-byte RIFF alignment padding
fn skipChunkPayload(reader: *std.Io.Reader, size: u32) !void {
    const total_skip = size + chunkPadding(size);
    _ = reader.discard(.limited(total_skip)) catch return error.ReadFailed;
}

/// Skips only the alignment padding of a chunk whose payload was already read
fn skipPadding(reader: *std.Io.Reader, size: u32) !void {
    const pad = chunkPadding(size);
    if (pad > 0) {
        _ = reader.discard(.limited(pad)) catch return error.ReadFailed;
    }
}

/// Returns the byte offset after this chunk's payload and padding
fn chunkEndOffset(chunk: ChunkLocation) usize {
    return chunk.payload_offset + chunk.size + chunkPadding(chunk.size);
}

/// Skips chunks until finding one with the matching ID.
/// Returns the location of the chunk's payload and leaves the reader at payload start.
fn findChunk(
    reader: *std.Io.Reader,
    start_offset: usize,
    target_id: []const u8,
    on_missing: anyerror,
) !ChunkLocation {
    var current_offset = start_offset;

    while (true) {
        const header = readChunkHeader(reader) catch |err| switch (err) {
            error.EndOfStream => return on_missing,
            else => |e| return e,
        };
        current_offset += 8;

        if (std.mem.eql(u8, &header.id, target_id)) {
            return ChunkLocation{
                .size = header.size,
                .payload_offset = current_offset,
            };
        }

        try skipChunkPayload(reader, header.size);
        current_offset += header.size + chunkPadding(header.size);
    }
}

/// Parses the full WAV header from a reader, returning a complete WavHeader including data_start
pub fn parseHeader(reader: *std.Io.Reader) !WavHeader {
    try readRiffHeader(reader);

    const fmt_chunk = try findChunk(reader, RIFF_HEADER_SIZE, "fmt ", error.MissingFmtChunk);
    const fmt = try readFmtChunk(reader, fmt_chunk.size);
    try skipPadding(reader, fmt_chunk.size);

    const data_chunk = try findChunk(reader, chunkEndOffset(fmt_chunk), "data", error.MissingDataChunk);

    return WavHeader{
        .audio_format = fmt.audio_format,
        .channels = fmt.channels,
        .sample_rate = fmt.sample_rate,
        .bits_per_sample = fmt.bits_per_sample,
        .data_size = data_chunk.size,
        .data_start = data_chunk.payload_offset,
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

pub fn readChunkFromFile(
    io: std.Io,
    file: std.Io.File,
    header: WavHeader,
    allocator: std.mem.Allocator,
    offset_samples: usize,
    max_samples: usize,
) !?[]f32 {
    if (header.audio_format != AUDIO_FORMAT_PCM) return error.UnsupportedFormat;
    if (header.bits_per_sample != pcm.BITS_PER_SAMPLE_PCM16) return error.UnsupportedBits;

    const range = pcm.calculateChunkRange(
        header.totalSamples(),
        header.data_start,
        pcm.BYTES_PER_SAMPLE_PCM16,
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

    pcm.decodePcm16(raw_bytes, samples);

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
    if (header.audio_format != AUDIO_FORMAT_PCM) return error.UnsupportedFormat;
    if (header.bits_per_sample != pcm.BITS_PER_SAMPLE_PCM16) return error.UnsupportedBits;

    const range = pcm.calculateChunkRange(
        header.totalSamples(),
        header.data_start,
        pcm.BYTES_PER_SAMPLE_PCM16,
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

    pcm.decodePcm16(chunk_bytes, samples);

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
