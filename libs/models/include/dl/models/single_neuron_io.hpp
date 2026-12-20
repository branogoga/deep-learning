#pragma once

#include <filesystem>

#include "dl/neural-network/neuron.hpp"
#include "dl/onnx/model_builder.hpp"
#include "dl/serialization/safetensors.hpp"

namespace dl::models {

// Tensor layout follows the usual dense-layer convention (PyTorch nn.Linear, ONNX Gemm with
// transB=1), so the same names and shapes carry over when the neuron grows into a layer:
//   "weight": [out_features, in_features] = [1, 1]
//   "bias":   [out_features]              = [1]

[[nodiscard]] serialization::TensorMap single_neuron_state(const neural_network::Neuron& neuron);
/// Throws std::runtime_error if tensors are missing or have the wrong shape.
[[nodiscard]] neural_network::Neuron
single_neuron_from_state(const serialization::TensorMap& state);

/// Checkpoint as .safetensors, tagged with metadata {"model": "neuron", "format_version": "1"}.
void save_single_neuron(const std::filesystem::path& path, const neural_network::Neuron& neuron);
/// Throws std::runtime_error if the file is not a neuron checkpoint.
[[nodiscard]] neural_network::Neuron load_single_neuron(const std::filesystem::path& path);

/// ONNX graph: input "x" [batch, 1] -> Gemm(x, weight, bias, transB=1) -> output "y" [batch, 1]
[[nodiscard]] onnx::ModelBuilder single_neuron_to_onnx(const neural_network::Neuron& neuron);
void export_single_neuron_onnx(const std::filesystem::path& path,
                               const neural_network::Neuron& neuron);

} // namespace dl::models
