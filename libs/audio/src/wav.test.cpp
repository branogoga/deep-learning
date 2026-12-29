#include "dl/audio/wav.hpp"

#include <cstdint>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "dl/audio/speech_commands.hpp"

namespace dl::audio {
namespace {

TEST(Wav, WritesAndReadsBack) {
    const Sound sound{.sample_rate = 8000, .samples = {0.0F, 0.5F, -0.5F, 1.0F, -1.0F, 2.0F}};
    const std::vector<std::uint8_t> bytes = wav_bytes(sound);
    EXPECT_EQ(bytes.size(), 44U + 2 * 6) << "a 44-byte header, then 2 bytes per sample";
    const Sound back = parse_wav(bytes);
    EXPECT_EQ(back.sample_rate, 8000);
    ASSERT_EQ(back.samples.size(), 6U);
    EXPECT_FLOAT_EQ(back.samples[1], 0.5F) << "16384 / 32768";
    EXPECT_FLOAT_EQ(back.samples[4], -1.0F) << "-32768 / 32768";
    EXPECT_FLOAT_EQ(back.samples[5], 32767.0F / 32768) << "2 was clipped to the largest value";

    const auto path = std::filesystem::path(::testing::TempDir()) / "sound.wav";
    write_wav(path, sound);
    EXPECT_EQ(read_wav(path).samples, back.samples);
    std::filesystem::remove(path);
}

TEST(Wav, AveragesChannelsAndSkipsOtherChunks) {
    // A stereo file with a "LIST" chunk (odd size, so padded) before "data": frames (left,
    // right) = (16384, 0) and (-16384, -16384).
    std::vector<std::uint8_t> bytes = wav_bytes({.sample_rate = 16000, .samples = {}});
    bytes.resize(36); // keep RIFF, WAVE and fmt
    bytes[22] = 2;    // channels
    for (const char c : std::string("LIST\x03\x00\x00\x00"
                                    "abc\x00",
                                    12)) {
        bytes.push_back(static_cast<std::uint8_t>(c));
    }
    for (const std::uint8_t b : std::initializer_list<std::uint8_t>{
             'd', 'a', 't', 'a', 8, 0, 0, 0, 0x00, 0x40, 0x00, 0x00, 0x00, 0xC0, 0x00, 0xC0}) {
        bytes.push_back(b);
    }
    const Sound sound = parse_wav(bytes);
    ASSERT_EQ(sound.samples.size(), 2U);
    EXPECT_FLOAT_EQ(sound.samples[0], 0.25F);
    EXPECT_FLOAT_EQ(sound.samples[1], -0.5F);
}

TEST(Wav, RejectsWhatItCannotRead) {
    EXPECT_THROW((void)parse_wav(std::vector<std::uint8_t>{'R', 'I', 'F', 'F'}),
                 std::invalid_argument);
    std::vector<std::uint8_t> bytes = wav_bytes({.sample_rate = 16000, .samples = {0.1F}});
    bytes[34] = 8; // 8 bits per sample
    EXPECT_THROW((void)parse_wav(bytes), std::invalid_argument);
    bytes = wav_bytes({.sample_rate = 16000, .samples = {0.1F}});
    bytes[40] = 200; // a data chunk longer than the file
    EXPECT_THROW((void)parse_wav(bytes), std::invalid_argument);
}

TEST(SpeechCommands, SpeakersSplitByAFixedHash) {
    // The same answer for every clip of a speaker, and about one speaker in five in the test set.
    EXPECT_EQ(speaker_in_test("0a7c2a8d"), speaker_in_test("0a7c2a8d"));
    Index in_test = 0;
    for (Index i = 0; i < 1000; ++i) {
        in_test += speaker_in_test(std::format("{:08x}", i * 2654435761U)) ? 1U : 0U;
    }
    EXPECT_GT(in_test, 150U);
    EXPECT_LT(in_test, 250U);
    EXPECT_FALSE(speaker_in_test("anyone", 0));
}

} // namespace
} // namespace dl::audio
