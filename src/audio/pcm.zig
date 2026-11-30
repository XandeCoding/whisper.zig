const std = @import("std");

/// The scale factor used to normalize signed 16-bit integers into the [-1.0, 1.0) float range
pub const I16_SCALE: f32 = 32768.0;

/// Number of bits per sample in 16-bit PCM audio
pub const BITS_PER_SAMPLE_PCM16: u16 = 16;

/// Number of bytes per sample in 16-bit PCM audio
pub const BYTES_PER_SAMPLE_PCM16: usize = 2;

/// Exact boundaries (sample count and bytes) of a window of samples
pub const ChunkRange = struct {
    sample_count: usize,
    byte_start: usize,
    byte_length: usize,
};

/// Calculates a window of at most `max_samples` starting at `offset_samples`, clamped to `total_samples`.
/// `base_offset` is the byte offset where sample 0 begins in the underlying data stream.
/// Returns null if offset_samples has already reached or exceeded total_samples, or if count is 0.
pub fn calculateChunkRange(
    total_samples: usize,
    base_offset: usize,
    bytes_per_sample: usize,
    offset_samples: usize,
    max_samples: usize,
) ?ChunkRange {
    if (offset_samples >= total_samples) return null;

    const remaining = total_samples - offset_samples;
    const count = @min(max_samples, remaining);
    if (count == 0) return null;

    return ChunkRange{
        .sample_count = count,
        .byte_start = base_offset + (offset_samples * bytes_per_sample),
        .byte_length = count * bytes_per_sample,
    };
}

/// Decodes little-endian PCM16 raw bytes into normalized f32 samples in [-1.0, 1.0)
pub fn decodePcm16(raw_bytes: []const u8, out_samples: []f32) void {
    for (out_samples, 0..) |*sample, i| {
        const raw_sample = std.mem.readInt(
            i16,
            raw_bytes[i * 2 .. i * 2 + 2][0..2],
            .little,
        );
        sample.* = @as(f32, @floatFromInt(raw_sample)) / I16_SCALE;
    }
}
