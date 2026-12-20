#include "model_io.hpp"

#include <format>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace dl::cli {

namespace {

constexpr int kFormatVersion = 1;

} // namespace

void save_neuron(const std::filesystem::path& path, const nn::Neuron& neuron) {
    const nlohmann::json j = {
        {"model", "neuron"},
        {"version", kFormatVersion},
        {"weight", neuron.weight().value},
        {"bias", neuron.bias().value},
    };
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error(std::format("cannot write '{}'", path.string()));
    }
    out << j.dump(2) << '\n';
}

nn::Neuron load_neuron(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(std::format("cannot read '{}'", path.string()));
    }
    const nlohmann::json j = nlohmann::json::parse(in);
    if (j.value("model", "") != "neuron") {
        throw std::runtime_error(std::format("'{}' is not a neuron model", path.string()));
    }
    if (j.value("version", 0) != kFormatVersion) {
        throw std::runtime_error(std::format("'{}': unsupported format version", path.string()));
    }
    return nn::Neuron{j.at("weight").get<Scalar>(), j.at("bias").get<Scalar>()};
}

} // namespace dl::cli
