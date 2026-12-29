#include "dl/audio/wav.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace dl::audio {

namespace {

std::uint32_t read_u32(std::span<const std::uint8_t> bytes, std::size_t at) {
    return static_cast<std::uint32_t>(bytes[at]) |
           (static_cast<std::uint32_t>(bytes[at + 1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[at + 2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[at + 3]) << 24U);
}

std::uint16_t read_u16(std::span<const std::uint8_t> bytes, std::size_t at) {
    return static_cast<std::uint16_t>(bytes[at] | (bytes[at + 1] << 8U));
}

bool has_id(std::span<const std::uint8_t> bytes, std::size_t at, std::string_view id) {
    return std::equal(id.begin(), id.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at),
                      [](char c, std::uint8_t b) { return static_cast<std::uint8_t>(c) == b; });
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value));
    out.push_back(static_cast<std::uint8_t>(value >> 8U));
}

void append_id(std::vector<std::uint8_t>& out, std::string_view id) {
    for (const char c : id) {
        out.push_back(static_cast<std::uint8_t>(c));
    }
}

} // namespace

Sound parse_wav(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 12 || !has_id(bytes, 0, "RIFF") || !has_id(bytes, 8, "WAVE")) {
        throw std::invalid_argument("parse_wav: not a RIFF/WAVE file");
    }
    std::uint16_t format = 0;
    std::uint16_t channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits = 0;
    bool found_format = false;
    // Chunks: a 4-letter id, a 32-bit size, the contents, and a pad byte if the size is odd.
    for (std::size_t at = 12; at + 8 <= bytes.size();) {
        const std::uint32_t size = read_u32(bytes, at + 4);
        const std::size_t contents = at + 8;
        if (contents + size > bytes.size()) {
            throw std::invalid_argument(
                std::format("parse_wav: a chunk of {} bytes runs past the end of the file", size));
        }
        if (has_id(bytes, at, "fmt ")) {
            if (size < 16) {
                throw std::invalid_argument("parse_wav: the fmt chunk is too short");
            }
            format = read_u16(bytes, contents);
            channels = read_u16(bytes, contents + 2);
            sample_rate = read_u32(bytes, contents + 4);
            bits = read_u16(bytes, contents + 14);
            found_format = true;
        } else if (has_id(bytes, at, "data")) {
            if (!found_format) {
                throw std::invalid_argument("parse_wav: the data chunk comes before fmt");
            }
            if (format != 1 || bits != 16 || channels == 0 || sample_rate == 0) {
                throw std::invalid_argument(std::format(
                    "parse_wav: only 16-bit integer PCM is supported (format {}, {} bits, {} "
                    "channels, {} Hz)",
                    format, bits, channels, sample_rate));
            }
            const std::size_t frame_bytes = 2U * channels;
            const std::size_t frames = size / frame_bytes;
            Sound sound{.sample_rate = static_cast<int>(sample_rate), .samples = {}};
            sound.samples.reserve(frames);
            for (std::size_t frame = 0; frame < frames; ++frame) {
                double sum = 0;
                for (std::size_t channel = 0; channel < channels; ++channel) {
                    const auto value = static_cast<std::int16_t>(
                        read_u16(bytes, contents + frame * frame_bytes + 2 * channel));
                    sum += value / 32768.0;
                }
                sound.samples.push_back(static_cast<float>(sum / channels));
            }
            return sound;
        }
        at = contents + size + (size % 2);
    }
    throw std::invalid_argument("parse_wav: no data chunk");
}

Sound read_wav(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::format("read_wav: cannot open '{}'", path.string()));
    }
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file),
                                          std::istreambuf_iterator<char>()};
    try {
        return parse_wav(bytes);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::format("{} ({})", error.what(), path.string()));
    }
}

std::vector<std::uint8_t> wav_bytes(const Sound& sound) {
    const auto data_size = static_cast<std::uint32_t>(2 * sound.samples.size());
    const auto rate = static_cast<std::uint32_t>(sound.sample_rate);
    std::vector<std::uint8_t> out;
    out.reserve(44 + data_size);
    append_id(out, "RIFF");
    append_u32(out, 36 + data_size);
    append_id(out, "WAVE");
    append_id(out, "fmt ");
    append_u32(out, 16);
    append_u16(out, 1);        // integer PCM
    append_u16(out, 1);        // mono
    append_u32(out, rate);     // samples per second
    append_u32(out, 2 * rate); // bytes per second
    append_u16(out, 2);        // bytes per frame
    append_u16(out, 16);       // bits per sample
    append_id(out, "data");
    append_u32(out, data_size);
    for (const float sample : sound.samples) {
        const double clipped = std::clamp(static_cast<double>(sample), -1.0, 1.0);
        const auto value =
            static_cast<std::int16_t>(std::lround(std::min(clipped * 32768.0, 32767.0)));
        append_u16(out, static_cast<std::uint16_t>(value));
    }
    return out;
}

void write_wav(const std::filesystem::path& path, const Sound& sound) {
    const std::vector<std::uint8_t> bytes = wav_bytes(sound);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        throw std::runtime_error(std::format("write_wav: cannot write '{}'", path.string()));
    }
}

} // namespace dl::audio
