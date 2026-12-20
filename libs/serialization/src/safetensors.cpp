#include "dl/serialization/safetensors.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace dl::serialization {

namespace {

static_assert(std::endian::native == std::endian::little,
              "tensor data is copied as-is; big-endian hosts would need byte swapping");
static_assert(sizeof(Scalar) == 4 && std::numeric_limits<Scalar>::is_iec559,
              "safetensors F32 requires Scalar to be a 32-bit IEEE float");

constexpr std::string_view kMetadataKey = "__metadata__";
constexpr std::string_view kDataType = "F32";
constexpr std::size_t kHeaderSizeBytes = 8;
constexpr std::size_t kDataAlignment = 8;
// A sanity limit so that a corrupt size field cannot make us allocate gigabytes.
constexpr std::uint64_t kMaxHeaderSize = 100ULL * 1024 * 1024;

void append_u64_le(std::string& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFU));
    }
}

std::uint64_t read_u64_le(std::string_view bytes) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(
                     static_cast<unsigned char>(bytes[static_cast<std::size_t>(i)]))
                 << (8 * i);
    }
    return value;
}

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("safetensors: " + what);
}

} // namespace

std::string serialize_safetensors(const TensorMap& tensors, const Metadata& metadata) {
    nlohmann::json header = nlohmann::json::object();
    if (!metadata.empty()) {
        header[kMetadataKey] = metadata;
    }

    std::size_t offset = 0;
    for (const auto& [name, tensor] : tensors) {
        if (name == kMetadataKey) {
            throw std::invalid_argument("safetensors: tensor name '__metadata__' is reserved");
        }
        const std::size_t bytes = tensor.size() * sizeof(Scalar);
        header[name] = {
            {"dtype", kDataType},
            {"shape", tensor.shape()},
            {"data_offsets", nlohmann::json::array({offset, offset + bytes})},
        };
        offset += bytes;
    }

    std::string header_text = header.dump();
    // Pad with spaces so that the data block starts 8-byte aligned (recommended by the
    // specification).
    header_text.append((kDataAlignment - (kHeaderSizeBytes + header_text.size()) % kDataAlignment) %
                           kDataAlignment,
                       ' ');

    std::string out;
    out.reserve(kHeaderSizeBytes + header_text.size() + offset);
    append_u64_le(out, header_text.size());
    out += header_text;
    // Same order as the offsets above: std::map iterates by name.
    for (const auto& [name, tensor] : tensors) {
        const auto data = tensor.data();
        out.append(reinterpret_cast<const char*>(data.data()), data.size_bytes());
    }
    return out;
}

Safetensors deserialize_safetensors(std::string_view bytes) {
    if (bytes.size() < kHeaderSizeBytes) {
        fail("file too short");
    }
    const std::uint64_t header_size = read_u64_le(bytes);
    if (header_size > kMaxHeaderSize || header_size > bytes.size() - kHeaderSizeBytes) {
        fail(std::format("invalid header size {}", header_size));
    }
    const std::string_view header_text = bytes.substr(kHeaderSizeBytes, header_size);
    const std::string_view data = bytes.substr(kHeaderSizeBytes + header_size);

    Safetensors result;
    try {
        const nlohmann::json header = nlohmann::json::parse(header_text);
        if (!header.is_object()) {
            fail("header is not a JSON object");
        }
        for (const auto& [name, entry] : header.items()) {
            if (name == kMetadataKey) {
                result.metadata = entry.get<Metadata>();
                continue;
            }
            const auto dtype = entry.at("dtype").get<std::string>();
            if (dtype != kDataType) {
                fail(std::format("tensor '{}': unsupported dtype {}", name, dtype));
            }
            auto shape = entry.at("shape").get<Tensor::Shape>();
            const auto offsets = entry.at("data_offsets").get<std::array<std::size_t, 2>>();
            const std::size_t count = element_count(shape);
            if (offsets[0] > offsets[1] || offsets[1] > data.size() ||
                offsets[1] - offsets[0] != count * sizeof(Scalar)) {
                fail(std::format("tensor '{}': data_offsets [{}, {}] do not match shape {}", name,
                                 offsets[0], offsets[1], to_string(shape)));
            }
            std::vector<Scalar> values(count);
            if (count > 0) {
                std::memcpy(values.data(), data.data() + offsets[0], count * sizeof(Scalar));
            }
            result.tensors.emplace(name, Tensor(std::move(shape), std::move(values)));
        }
    } catch (const nlohmann::json::exception& e) {
        fail(std::format("invalid header: {}", e.what()));
    }
    return result;
}

void save_safetensors(const std::filesystem::path& path, const TensorMap& tensors,
                      const Metadata& metadata) {
    const std::string bytes = serialize_safetensors(tensors, metadata);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error(std::format("cannot write '{}'", path.string()));
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error(std::format("error while writing '{}'", path.string()));
    }
}

Safetensors load_safetensors(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(std::format("cannot read '{}'", path.string()));
    }
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return deserialize_safetensors(bytes);
}

} // namespace dl::serialization
