# whisper.zig

![Zig 0.17.1 Shield](https://img.shields.io/badge/Zig-0.17.1-orange?style=flat-square&logo=Zig)

**whisper.zig** is an idiomatic Zig wrapper around [whisper.cpp](https://github.com/ggerganov/whisper.cpp). It provides a clean, safe, and performant API for running Whisper speech-to-text models in Zig, with constant-memory streaming transcription, decoupled audio processing, and preparation for WebAssembly (browser) execution.

---

## Demo

Real-time streaming transcription and progressive segment output (`on_segment`) in the terminal:

![whisper.zig streaming transcription demo](assets/processing.gif)

> **Note:** Demo output shown above. Ongoing performance optimizations and benchmarks are currently in progress.

---

## Features

- **Constant-Memory Streaming**: Processes audio in 30-second chunks (~2 MB heap) with real-time `on_segment` callbacks.
<<<<<<< HEAD
- **Decoding Profiles**: Built-in `TranscribeProfile` presets (`.fast`, `.balanced`, `.accurate`) plus custom overrides for strategy, `best_of`, `beam_size`, and `temperature_inc`.
- **CPU Optimizations out of the Box**: Includes `llamafile` SGEMM acceleration (disable with `-Dllamafile=false`), FlashAttention (`flash_attn = true` by default), and runtime CPU weight repacking (`GGML_USE_CPU_REPACK`).
=======
>>>>>>> 7ca227ac0d8d4575772e7de915be8d4dd320e52f
- **Decoupled Audio Pipeline**: RIFF-compliant WAV reader (`whisper.audio.wav`) with odd-chunk padding and bounds checking, separated from pure PCM decoding and normalization (`whisper.audio.pcm`).
- **Flexible Inputs**: Transcribe from disk (`transcribeFromFile`), memory buffers (`transcribeFromBytes`), or raw `[]const f32` buffers (`transcribeSamples`).

---

## Requirements

- Zig `0.17.1`
- A Whisper GGML model (e.g., `ggml-tiny.en.bin` from [Hugging Face](https://huggingface.co/ggerganov/whisper.cpp))

---

## Quick Example

Transcribing a WAV file with real-time segment callbacks:

```zig
const std = @import("std");
const whisper = @import("whisper");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;

    // 1. Initialize Whisper model
    var context = try whisper.Context.initFromFile(
        "assets/ggml-tiny.en.bin",
        .{ .log_level = whisper.LogLevel.ERROR },
    );
    defer context.deinit();

    // 2. Transcribe audio with real-time segment callbacks
    std.log.info("Starting transcription...", .{});
    try context.transcribeFromFile(
        io,
        allocator,
        "assets/jfk.wav",
        .{
            .language = "en",
            .threads = 4,
            // Presets: .fast, .balanced (default), .accurate, or custom struct overrides
            .profile = .balanced,
            .on_segment = printSegment,
        },
    );
}

fn printSegment(user_data: ?*anyopaque, seg: whisper.Segment) void {
    _ = user_data;
    std.log.info("[{d}ms -> {d}ms]: {s}", .{ seg.startMs(), seg.endMs(), seg.text });
}
```

### Running the Example

```bash
# Run tests
zig build test --summary all

# Run the example application
zig build run

# Run with ReleaseFast optimizations
zig build run -Doptimize=ReleaseFast

# Optional: disable llamafile SGEMM CPU acceleration
zig build run -Doptimize=ReleaseFast -Dllamafile=false
```

---

## Roadmap

### Done
- [x] 30-second chunked streaming with `on_segment` callbacks (~2 MB constant heap)
- [x] RIFF-compliant WAV reader (`whisper.audio.wav`) with odd-chunk padding and bounds checking
- [x] Decoupled PCM module (`whisper.audio.pcm`)
- [x] Decoding profiles (`.fast`, `.balanced`, `.accurate`, and custom overrides) & CPU optimizations (`llamafile`, `flash_attn`, weight repacking)

### WebAssembly (Browser)
- [ ] In-memory model initialization (`Context.initFromBytes`) for loading models via JS `fetch()`
- [ ] C-ABI bridge (`src/wasm.zig`) running in a Web Worker
- [ ] Direct 16 kHz microphone capture via Web Audio API (`Float32Array`)

### Audio (`pcm.zig`)
- [ ] Stereo-to-mono downmixing (`(L + R) / 2`)
- [ ] Downsampling from 44.1 kHz / 48 kHz to 16 kHz
