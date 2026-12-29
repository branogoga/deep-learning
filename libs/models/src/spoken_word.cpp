#include "dl/models/spoken_word.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "checkpoint.hpp"
#include "dl/audio/spectrogram.hpp"
#include "dl/models/logistic_regression.hpp"

namespace dl::models {

namespace {

constexpr const char* kModelName = "spoken_word";
constexpr const char* kFormatVersion = "1";

std::string require_metadata(const serialization::Metadata& metadata, const std::string& key,
                             const std::filesystem::path& path) {
    const auto found = metadata.find(key);
    if (found == metadata.end()) {
        throw std::runtime_error(
            std::format("'{}': spoken word checkpoint without '{}'", path.string(), key));
    }
    return found->second;
}

} // namespace

Tensor sound_features(const audio::Sound& sound, SoundFeatures features, Index mel_bands) {
    if (sound.sample_rate != kSpokenWordSampleRate) {
        throw std::invalid_argument(
            std::format("sound_features: the clip was recorded at {} Hz, the model needs {} Hz",
                        sound.sample_rate, kSpokenWordSampleRate));
    }
    audio::Sound second = sound;
    second.samples.resize(kSpokenWordSampleRate, 0.0F);
    const Tensor log_mel = audio::log_mel_spectrogram(second, mel_bands); // [frames, bands]
    const Index frames = log_mel.dim(0);
    if (features == SoundFeatures::spectrogram) {
        return log_mel.reshape({1, frames * mel_bands});
    }
    Tensor average({1, mel_bands}, 0.0F);
    for (Index frame = 0; frame < frames; ++frame) {
        for (Index band = 0; band < mel_bands; ++band) {
            average(0, band) += log_mel(frame, band) / static_cast<Scalar>(frames);
        }
    }
    return average;
}

Tensor SpokenWordModel::inputs(std::span<const audio::Sound> sounds) const {
    const Index count = layer.inputs();
    Tensor raw({sounds.size(), count});
    for (Index clip = 0; clip < sounds.size(); ++clip) {
        const Tensor one = sound_features(sounds[clip], features, mel_bands);
        if (one.dim(1) != count) {
            throw std::invalid_argument(std::format(
                "SpokenWordModel: {} features for a layer of {} inputs", one.dim(1), count));
        }
        std::ranges::copy(one.data(),
                          raw.data().begin() + static_cast<std::ptrdiff_t>(clip * count));
    }
    return data::standardize(raw, standardization);
}

Tensor SpokenWordModel::probabilities(std::span<const audio::Sound> sounds) const {
    return predict_probabilities(layer, inputs(sounds));
}

void save_spoken_word(const std::filesystem::path& path, const SpokenWordModel& model) {
    serialization::save_safetensors(
        path,
        {{"weight", model.layer.weight().value},
         {"bias", model.layer.bias().value},
         {"mean", model.standardization.mean},
         {"standard_deviation", model.standardization.standard_deviation}},
        {{"model", kModelName},
         {"format_version", kFormatVersion},
         {"word", model.word},
         {"against", model.against},
         {"features", model.features == SoundFeatures::average ? "average" : "spectrogram"},
         {"mel_bands", std::to_string(model.mel_bands)}});
}

SpokenWordModel load_spoken_word(const std::filesystem::path& path) {
    const serialization::Safetensors file =
        detail::load_checkpoint(path, kModelName, kFormatVersion);
    const std::string features = require_metadata(file.metadata, "features", path);
    if (features != "average" && features != "spectrogram") {
        throw std::runtime_error(
            std::format("'{}': unknown sound features '{}'", path.string(), features));
    }
    const Tensor weight = detail::require_tensor(file.tensors, kModelName, "weight");
    if (weight.rank() != 2 || weight.dim(0) != 1) {
        throw std::runtime_error(
            std::format("'{}': the weight must be [1, inputs]", path.string()));
    }
    const Index inputs = weight.dim(1);
    return SpokenWordModel{
        .word = require_metadata(file.metadata, "word", path),
        .against = require_metadata(file.metadata, "against", path),
        .features = features == "average" ? SoundFeatures::average : SoundFeatures::spectrogram,
        .mel_bands = std::stoul(require_metadata(file.metadata, "mel_bands", path)),
        .standardization = {.mean =
                                detail::require_tensor(file.tensors, kModelName, "mean", {inputs}),
                            .standard_deviation = detail::require_tensor(
                                file.tensors, kModelName, "standard_deviation", {inputs})},
        .layer = neural_network::Dense{
            weight, detail::require_tensor(file.tensors, kModelName, "bias", {1})}};
}

} // namespace dl::models
