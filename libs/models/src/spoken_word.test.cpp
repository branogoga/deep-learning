#include "dl/models/spoken_word.hpp"

#include <cmath>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "dl/audio/spectrogram.hpp"
#include "dl/data/dataset.hpp"
#include "dl/models/logistic_regression.hpp"

namespace dl::models {
namespace {

audio::Sound tone(double hertz, double seconds = 1.0) {
    const auto samples = static_cast<Index>(seconds * kSpokenWordSampleRate);
    audio::Sound sound{.sample_rate = kSpokenWordSampleRate,
                       .samples = std::vector<float>(samples)};
    for (Index n = 0; n < samples; ++n) {
        sound.samples[n] =
            static_cast<float>(0.3 * std::sin(2 * std::numbers::pi * hertz *
                                              static_cast<double>(n) / kSpokenWordSampleRate));
    }
    return sound;
}

TEST(SpokenWord, FeaturesOfOneSecond) {
    const audio::Sound sound = tone(440);
    const Tensor spectrogram = sound_features(sound, SoundFeatures::spectrogram, 40);
    EXPECT_EQ(spectrogram.shape(), (Tensor::Shape{1, 98 * 40}));
    const Tensor average = sound_features(sound, SoundFeatures::average, 40);
    EXPECT_EQ(average.shape(), (Tensor::Shape{1, 40}));
    // The average is the mean of the 98 frames of each band.
    const Tensor log_mel = audio::log_mel_spectrogram(sound, 40);
    double band_7 = 0;
    for (Index frame = 0; frame < 98; ++frame) {
        band_7 += log_mel(frame, 7);
    }
    EXPECT_NEAR(average(0, 7), band_7 / 98, 1e-3);

    // A short clip is padded with silence, a long one cut: the same 98 frames.
    EXPECT_EQ(sound_features(tone(440, 0.5), SoundFeatures::spectrogram, 40).shape(),
              spectrogram.shape());
    const Tensor long_clip = sound_features(tone(440, 1.5), SoundFeatures::spectrogram, 40);
    EXPECT_EQ(long_clip, spectrogram);
    EXPECT_THROW((void)sound_features({.sample_rate = 8000, .samples = std::vector<float>(8000)},
                                      SoundFeatures::average, 40),
                 std::invalid_argument);
}

TEST(SpokenWord, LearnsLowFromHighAndSavesIt) {
    // "Words" that are a low or a high tone: averaged spectra tell them apart at once.
    std::vector<audio::Sound> sounds;
    std::vector<Scalar> targets;
    for (int i = 0; i < 6; ++i) {
        sounds.push_back(tone(300 + 20 * i));
        targets.push_back(1);
        sounds.push_back(tone(3000 + 100 * i));
        targets.push_back(0);
    }
    Tensor raw({sounds.size(), 40});
    for (Index clip = 0; clip < sounds.size(); ++clip) {
        const Tensor one = sound_features(sounds[clip], SoundFeatures::average, 40);
        for (Index band = 0; band < 40; ++band) {
            raw(clip, band) = one(0, band);
        }
    }
    SpokenWordModel model{.word = "low",
                          .against = "high",
                          .features = SoundFeatures::average,
                          .mel_bands = 40,
                          .standardization = data::fit_standardization(raw),
                          .layer = neural_network::Dense(40, 1)};
    const data::Dataset dataset{.inputs = model.inputs(sounds),
                                .targets = Tensor({12, 1}, targets)};
    (void)train_logistic_regression(model.layer, dataset, {.epochs = 200, .learning_rate = 0.1F});
    const Tensor p = model.probabilities(sounds);
    for (Index clip = 0; clip < 12; ++clip) {
        EXPECT_EQ(p[clip] >= 0.5F, targets[clip] == 1) << "clip " << clip;
    }

    const auto path = std::filesystem::path(::testing::TempDir()) / "spoken_word.safetensors";
    save_spoken_word(path, model);
    const SpokenWordModel loaded = load_spoken_word(path);
    EXPECT_EQ(loaded.word, "low");
    EXPECT_EQ(loaded.against, "high");
    EXPECT_EQ(loaded.features, SoundFeatures::average);
    EXPECT_EQ(loaded.mel_bands, 40U);
    EXPECT_EQ(loaded.probabilities(sounds), p);
    std::filesystem::remove(path);
}

} // namespace
} // namespace dl::models
