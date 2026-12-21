#pragma once

#include <filesystem>

#include "dl/neural-network/dense.hpp"
#include "dl/onnx/model_builder.hpp"
#include "dl/serialization/safetensors.hpp"

namespace dl::models {

// Tensor names and layout (PyTorch nn.Linear, ONNX Gemm with transB = 1):
//   "weight": [outputs, inputs]
//   "bias":   [outputs]

[[nodiscard]] serialization::TensorMap dense_state(const neural_network::Dense& layer);
/// Throws std::runtime_error if tensors are missing or their shapes are inconsistent.
[[nodiscard]] neural_network::Dense dense_from_state(const serialization::TensorMap& state);

/// Checkpoint as .safetensors, tagged with metadata {"model": "dense", "format_version": "1"}.
void save_dense(const std::filesystem::path& path, const neural_network::Dense& layer);
/// Throws std::runtime_error if the file is not a dense checkpoint.
[[nodiscard]] neural_network::Dense load_dense(const std::filesystem::path& path);

/// ONNX graph: input "x" [batch, inputs] -> Gemm(x, weight, bias, transB=1) -> "y" [batch, outputs]
[[nodiscard]] onnx::ModelBuilder dense_to_onnx(const neural_network::Dense& layer);
void export_dense_onnx(const std::filesystem::path& path, const neural_network::Dense& layer);

} // namespace dl::models
