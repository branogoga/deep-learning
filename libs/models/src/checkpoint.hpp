#pragma once

// Private to dl::models: shared checks for model checkpoints and their tensors.

#include <filesystem>
#include <string>

#include "dl/serialization/safetensors.hpp"

namespace dl::models::detail {

/// Saves tensors tagged with metadata {"model": model, "format_version": format_version}.
void save_checkpoint(const std::filesystem::path& path, const serialization::TensorMap& tensors,
                     const std::string& model, const std::string& format_version);

/// Loads a checkpoint and throws std::runtime_error unless its metadata names this model
/// and format version.
[[nodiscard]] serialization::Safetensors load_checkpoint(const std::filesystem::path& path,
                                                         const std::string& model,
                                                         const std::string& format_version);

/// Throws std::runtime_error if the tensor is missing.
[[nodiscard]] const Tensor& require_tensor(const serialization::TensorMap& state,
                                           const std::string& model, const std::string& name);

/// Throws std::runtime_error if the tensor is missing or has another shape.
[[nodiscard]] const Tensor& require_tensor(const serialization::TensorMap& state,
                                           const std::string& model, const std::string& name,
                                           const Tensor::Shape& shape);

} // namespace dl::models::detail
