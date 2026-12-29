#pragma once

#include <filesystem>
#include <span>
#include <string>

#include "dl/audio/wav.hpp"
#include "dl/core/types.hpp"
#include "dl/data/standardization.hpp"
#include "dl/neural-network/dense.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::models {

/// What a one-second clip becomes before the neuron sees it.
enum class SoundFeatures {
    average,     ///< the log-mel spectrogram averaged over time: one number per band
    spectrogram, ///< the whole log-mel spectrogram, frame after frame: frames x bands numbers
};

inline constexpr int kSpokenWordSampleRate = 16000;

/// The features of one clip, [1, count]: its log-mel spectrogram (25 ms frames every 10 ms, so
/// 98 frames for one second) flattened or averaged over time. The clip is first cut or padded
/// with silence at the end to exactly one second. Throws std::invalid_argument unless it was
/// recorded at 16 kHz.
[[nodiscard]] Tensor sound_features(const audio::Sound& sound, SoundFeatures features,
                                    Index mel_bands);

/// Is this one-second clip the word `word` (1) or `against` (0)? One sigmoid neuron on
/// standardized sound features.
struct SpokenWordModel {
    std::string word;
    std::string against;
    SoundFeatures features{SoundFeatures::spectrogram};
    Index mel_bands{40};
    data::Standardization standardization;
    neural_network::Dense layer;

    /// The standardized features of the clips, [clips, inputs].
    [[nodiscard]] Tensor inputs(std::span<const audio::Sound> sounds) const;
    /// The probability that each clip is `word`, [clips, 1].
    [[nodiscard]] Tensor probabilities(std::span<const audio::Sound> sounds) const;
};

/// A safetensors checkpoint: weight, bias, the standardization's mean and standard deviation,
/// and the words, features and bands in its metadata.
void save_spoken_word(const std::filesystem::path& path, const SpokenWordModel& model);
[[nodiscard]] SpokenWordModel load_spoken_word(const std::filesystem::path& path);

} // namespace dl::models
