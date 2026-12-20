#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <string_view>

#include "dl/tensor/tensor.hpp"

namespace dl::serialization {

using TensorMap = std::map<std::string, Tensor>;
using Metadata = std::map<std::string, std::string>;

struct Safetensors {
    TensorMap tensors;
    Metadata metadata;
};

// The safetensors format (https://github.com/huggingface/safetensors) stores named tensors:
//
//   [8 bytes]  N = header size, unsigned 64-bit little-endian
//   [N bytes]  UTF-8 JSON header, padded with spaces:
//              {"__metadata__": {"key": "value", ...},
//               "<name>": {"dtype": "F32", "shape": [2, 3], "data_offsets": [begin, end]}, ...}
//   [rest]     raw little-endian tensor data; offsets are relative to the start of this block
//
// Only F32 is supported for now (dl::Scalar is float).

/// Serializes to an in-memory byte buffer. Throws std::invalid_argument for a tensor named
/// "__metadata__" (reserved by the format).
[[nodiscard]] std::string serialize_safetensors(const TensorMap& tensors,
                                                const Metadata& metadata = {});

/// Parses a byte buffer. Throws std::runtime_error if the data is malformed or uses an
/// unsupported dtype.
[[nodiscard]] Safetensors deserialize_safetensors(std::string_view bytes);

void save_safetensors(const std::filesystem::path& path, const TensorMap& tensors,
                      const Metadata& metadata = {});

[[nodiscard]] Safetensors load_safetensors(const std::filesystem::path& path);

} // namespace dl::serialization
