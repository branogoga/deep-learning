#include "commands/formatting.hpp"

#include <charconv>
#include <cmath>
#include <format>
#include <stdexcept>

namespace dl::cli {

std::string equation(const neural_network::Dense& layer, Index output, std::string_view name) {
    const auto signed_term = [](Scalar value, bool first) {
        if (std::abs(value) < Scalar{5e-5F}) {
            value = Scalar{0}; // print "+ 0.0000", not "- 0.0000" for tiny negative values
        }
        if (first) {
            return std::format("{:.4f}", value);
        }
        return std::format(" {} {:.4f}", std::signbit(value) ? '-' : '+', std::abs(value));
    };
    std::string text = layer.outputs() == 1 ? std::format("{} = ", name)
                                            : std::format("{}{} = ", name, output + 1);
    for (Index input = 0; input < layer.inputs(); ++input) {
        text += signed_term(layer.weight().value(output, input), input == 0) +
                (layer.inputs() == 1 ? std::string{"*x"} : std::format("*x{}", input + 1));
    }
    return text + signed_term(layer.bias().value[output], false);
}

std::string equations(const neural_network::Dense& layer, std::string_view indent,
                      std::string_view name) {
    if (layer.outputs() == 1) {
        return " " + equation(layer, 0, name);
    }
    std::string text;
    for (Index output = 0; output < layer.outputs(); ++output) {
        text += std::format("\n{}{}", indent, equation(layer, output, name));
    }
    return text;
}

std::string format_values(std::span<const Scalar> values) {
    std::string text = values.size() == 1 ? "" : "(";
    for (Index i = 0; i < values.size(); ++i) {
        text += std::format("{}{:.4f}", i == 0 ? "" : ", ", values[i]);
    }
    return text + (values.size() == 1 ? "" : ")");
}

std::vector<Scalar> parse_sample(std::string_view text) {
    std::vector<Scalar> values;
    while (true) {
        const std::size_t comma = text.find(',');
        const std::string_view token = text.substr(0, comma);
        Scalar value{};
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
        if (token.empty() || error != std::errc{} || end != token.data() + token.size()) {
            throw std::invalid_argument(
                std::format("'{}' is not a comma separated list of numbers", std::string{text}));
        }
        values.push_back(value);
        if (comma == std::string_view::npos) {
            return values;
        }
        text.remove_prefix(comma + 1);
    }
}

} // namespace dl::cli
