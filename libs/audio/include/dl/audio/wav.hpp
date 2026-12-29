#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace dl::audio {

/// A mono recording: `samples` between -1 and 1, measured `sample_rate` times per second.
struct Sound {
    int sample_rate{16000};
    std::vector<float> samples;

    [[nodiscard]] double seconds() const {
        return static_cast<double>(samples.size()) / static_cast<double>(sample_rate);
    }
};

/// The bytes of a WAV file: a RIFF container with a "fmt " chunk describing the samples and a
/// "data" chunk holding them, little-endian. Reads 16-bit integer PCM with any number of
/// channels, averaged to mono, and scales the integers -32768..32767 to -1..1. Other chunks are
/// skipped. Throws std::invalid_argument saying what is wrong or unsupported.
[[nodiscard]] Sound parse_wav(std::span<const std::uint8_t> bytes);
[[nodiscard]] Sound read_wav(const std::filesystem::path& path);

/// A 16-bit PCM mono WAV file (samples outside -1..1 are clipped).
[[nodiscard]] std::vector<std::uint8_t> wav_bytes(const Sound& sound);
void write_wav(const std::filesystem::path& path, const Sound& sound);

} // namespace dl::audio
