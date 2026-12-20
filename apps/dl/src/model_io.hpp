#pragma once

#include <filesystem>

#include "dl/nn/neuron.hpp"

namespace dl::cli {

/// Saves/loads a trained neuron as JSON: {"model": "neuron", "version": 1, "weight": w, "bias": b}
void save_neuron(const std::filesystem::path& path, const nn::Neuron& neuron);
[[nodiscard]] nn::Neuron load_neuron(const std::filesystem::path& path);

} // namespace dl::cli
