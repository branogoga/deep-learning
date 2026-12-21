#include "checkpoint.hpp"

#include <format>
#include <stdexcept>

namespace dl::models::detail {

void save_checkpoint(const std::filesystem::path& path, const serialization::TensorMap& tensors,
                     const std::string& model, const std::string& format_version) {
    serialization::save_safetensors(path, tensors,
                                    {{"model", model}, {"format_version", format_version}});
}

serialization::Safetensors load_checkpoint(const std::filesystem::path& path,
                                           const std::string& model,
                                           const std::string& format_version) {
    serialization::Safetensors file = serialization::load_safetensors(path);
    const auto stored_model = file.metadata.find("model");
    if (stored_model == file.metadata.end() || stored_model->second != model) {
        throw std::runtime_error(std::format("'{}' is not a {} checkpoint{}", path.string(), model,
                                             stored_model == file.metadata.end()
                                                 ? ""
                                                 : " (it holds a " + stored_model->second + ")"));
    }
    const auto version = file.metadata.find("format_version");
    if (version == file.metadata.end() || version->second != format_version) {
        throw std::runtime_error(
            std::format("'{}': unsupported {} checkpoint version", path.string(), model));
    }
    return file;
}

const Tensor& require_tensor(const serialization::TensorMap& state, const std::string& model,
                             const std::string& name) {
    const auto it = state.find(name);
    if (it == state.end()) {
        throw std::runtime_error(std::format("{} state: missing tensor '{}'", model, name));
    }
    return it->second;
}

const Tensor& require_tensor(const serialization::TensorMap& state, const std::string& model,
                             const std::string& name, const Tensor::Shape& shape) {
    const Tensor& tensor = require_tensor(state, model, name);
    if (tensor.shape() != shape) {
        throw std::runtime_error(std::format("{} state: tensor '{}' has shape {}, expected {}",
                                             model, name, to_string(tensor.shape()),
                                             to_string(shape)));
    }
    return tensor;
}

} // namespace dl::models::detail
