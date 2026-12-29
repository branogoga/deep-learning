#include "dl/audio/spectrogram.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::audio {
namespace {

Sound tone(double hertz, Index samples, int sample_rate = 16000) {
    Sound sound{.sample_rate = sample_rate, .samples = std::vector<float>(samples)};
    for (Index n = 0; n < samples; ++n) {
        sound.samples[n] = static_cast<float>(
            0.5 * std::sin(2 * std::numbers::pi * hertz * static_cast<double>(n) / sample_rate));
    }
    return sound;
}

TEST(Spectrogram, HannWindow) {
    const std::vector<double> window = hann_window(4);
    EXPECT_NEAR(window[0], 0, 1e-12);
    EXPECT_NEAR(window[1], 0.5, 1e-12);
    EXPECT_NEAR(window[2], 1, 1e-12);
    EXPECT_NEAR(window[3], 0.5, 1e-12);
}

TEST(Spectrogram, AToneLandsInItsFrequencyBin) {
    // 1000 Hz at 16 kHz with 512-point transforms: bin k is k * 31.25 Hz, so 1000 Hz is bin 32.
    const Sound sound = tone(1000, 16000);
    const Tensor power = spectrogram(sound);
    EXPECT_EQ(power.shape(), (Tensor::Shape{98, 257})) << "1 + (16000 - 400) / 160 frames";
    for (const Index frame : {Index{0}, Index{50}, Index{97}}) {
        Index loudest = 0;
        for (Index k = 1; k < 257; ++k) {
            if (power(frame, k) > power(frame, loudest)) {
                loudest = k;
            }
        }
        EXPECT_EQ(loudest, 32U);
    }
    EXPECT_THROW((void)spectrogram(tone(1000, 399)), std::invalid_argument);
    EXPECT_THROW((void)power_spectrum(std::vector<double>(400), 300), std::invalid_argument);
}

TEST(Spectrogram, MelScaleAndFilters) {
    EXPECT_NEAR(hertz_to_mel(1000), 1000, 0.1);
    EXPECT_NEAR(mel_to_hertz(hertz_to_mel(4321)), 4321, 1e-6);
    EXPECT_LT(hertz_to_mel(8000) - hertz_to_mel(7000), hertz_to_mel(1000) - hertz_to_mel(0))
        << "high frequencies are squeezed together";

    const Tensor filters = mel_filterbank(40, 16000, 512);
    EXPECT_EQ(filters.shape(), (Tensor::Shape{40, 257}));
    Index previous_peak = 0;
    for (Index band = 0; band < 40; ++band) {
        Index peak = 0;
        for (Index k = 0; k < 257; ++k) {
            EXPECT_GE(filters(band, k), 0);
            EXPECT_LE(filters(band, k), 1);
            if (filters(band, k) > filters(band, peak)) {
                peak = k;
            }
        }
        EXPECT_GT(filters(band, peak), 0) << "every band sees some bin";
        EXPECT_GE(peak, previous_peak) << "the bands rise in frequency";
        previous_peak = peak;
    }
}

TEST(Spectrogram, LogMelOfATone) {
    const Tensor log_mel = log_mel_spectrogram(tone(1000, 16000), 40);
    EXPECT_EQ(log_mel.shape(), (Tensor::Shape{98, 40}));
    // The loudest band is the one whose triangle covers 1000 Hz best.
    const Tensor filters = mel_filterbank(40, 16000, 512);
    Index loudest = 0;
    Index best = 0;
    for (Index band = 1; band < 40; ++band) {
        if (log_mel(49, band) > log_mel(49, loudest)) {
            loudest = band;
        }
        if (filters(band, 32) > filters(best, 32)) {
            best = band;
        }
    }
    EXPECT_EQ(loudest, best);
    // Silence is ln(1e-6), not minus infinity.
    const Tensor silent =
        log_mel_spectrogram(Sound{.sample_rate = 16000, .samples = std::vector<float>(1600)});
    EXPECT_NEAR(silent(0, 0), std::log(1e-6), 1e-4);
}

} // namespace
} // namespace dl::audio
