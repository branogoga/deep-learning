#include "dl/models/dense_io.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "checkpoint.hpp"

namespace dl::models {

namespace {

constexpr const char* kModelName = "dense";
constexpr const char* kFormatVersion = "1";

} // namespace

serialization::TensorMap dense_state(const neural_network::Dense& layer) {
    return {
        {"weight", layer.weight().value},
        {"bias", layer.bias().value},
    };
}

neural_network::Dense dense_from_state(const serialization::TensorMap& state) {
    try {
        return neural_network::Dense{detail::require_tensor(state, kModelName, "weight"),
                                     detail::require_tensor(state, kModelName, "bias")};
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::string{"dense state: "} + error.what());
    }
}

void save_dense(const std::filesystem::path& path, const neural_network::Dense& layer) {
    detail::save_checkpoint(path, dense_state(layer), kModelName, kFormatVersion);
}

neural_network::Dense load_dense(const std::filesystem::path& path) {
    return dense_from_state(detail::load_checkpoint(path, kModelName, kFormatVersion).tensors);
}

onnx::ModelBuilder dense_to_onnx(const neural_network::Dense& layer) {
    const serialization::TensorMap state = dense_state(layer);
    const auto inputs = static_cast<std::int64_t>(layer.inputs());
    const auto outputs = static_cast<std::int64_t>(layer.outputs());

    onnx::ModelBuilder builder{kModelName};
    builder.set_doc_string("Dense layer Y = X * W^T + b");
    builder.add_input("x", {std::string{"batch"}, inputs});
    builder.add_initializer("weight", state.at("weight"));
    builder.add_initializer("bias", state.at("bias"));
    // Gemm: Y = X * W^T + B   (transB=1 because weight is stored as [outputs, inputs])
    builder.add_node("Gemm", {"x", "weight", "bias"}, {"y"}, {{"transB", std::int64_t{1}}});
    builder.add_output("y", {std::string{"batch"}, outputs});
    return builder;
}

void export_dense_onnx(const std::filesystem::path& path, const neural_network::Dense& layer) {
    dense_to_onnx(layer).save(path);
}

} // namespace dl::models
