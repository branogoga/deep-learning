#include "dl/models/single_neuron_io.hpp"

#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace dl::models {

namespace {

constexpr const char* kModelName = "neuron";
constexpr const char* kFormatVersion = "1";

const Tensor& require_tensor(const serialization::TensorMap& state, const std::string& name,
                             const Tensor::Shape& shape) {
    const auto it = state.find(name);
    if (it == state.end()) {
        throw std::runtime_error(std::format("neuron state: missing tensor '{}'", name));
    }
    if (it->second.shape() != shape) {
        throw std::runtime_error(std::format("neuron state: tensor '{}' has shape {}, expected {}",
                                             name, to_string(it->second.shape()),
                                             to_string(shape)));
    }
    return it->second;
}

} // namespace

serialization::TensorMap single_neuron_state(const neural_network::Neuron& neuron) {
    return {
        {"weight", Tensor({1, 1}, neuron.weight().value)},
        {"bias", Tensor({1}, neuron.bias().value)},
    };
}

neural_network::Neuron single_neuron_from_state(const serialization::TensorMap& state) {
    return neural_network::Neuron{require_tensor(state, "weight", {1, 1})[0],
                                  require_tensor(state, "bias", {1})[0]};
}

void save_single_neuron(const std::filesystem::path& path, const neural_network::Neuron& neuron) {
    serialization::save_safetensors(path, single_neuron_state(neuron),
                                    {{"model", kModelName}, {"format_version", kFormatVersion}});
}

neural_network::Neuron load_single_neuron(const std::filesystem::path& path) {
    const serialization::Safetensors file = serialization::load_safetensors(path);
    const auto model = file.metadata.find("model");
    if (model == file.metadata.end() || model->second != kModelName) {
        throw std::runtime_error(std::format("'{}' is not a neuron checkpoint", path.string()));
    }
    const auto version = file.metadata.find("format_version");
    if (version == file.metadata.end() || version->second != kFormatVersion) {
        throw std::runtime_error(
            std::format("'{}': unsupported neuron checkpoint version", path.string()));
    }
    return single_neuron_from_state(file.tensors);
}

onnx::ModelBuilder single_neuron_to_onnx(const neural_network::Neuron& neuron) {
    const serialization::TensorMap state = single_neuron_state(neuron);

    onnx::ModelBuilder builder{kModelName};
    builder.set_doc_string("Single neuron y = w*x + b (stage 1)");
    builder.add_input("x", {std::string{"batch"}, std::int64_t{1}});
    builder.add_initializer("weight", state.at("weight"));
    builder.add_initializer("bias", state.at("bias"));
    // Gemm: Y = X * W^T + B   (transB=1 because weight is stored as [out, in])
    builder.add_node("Gemm", {"x", "weight", "bias"}, {"y"}, {{"transB", std::int64_t{1}}});
    builder.add_output("y", {std::string{"batch"}, std::int64_t{1}});
    return builder;
}

void export_single_neuron_onnx(const std::filesystem::path& path,
                               const neural_network::Neuron& neuron) {
    single_neuron_to_onnx(neuron).save(path);
}

} // namespace dl::models
