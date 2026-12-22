#include "dl/data/polynomial_features.hpp"

#include <format>
#include <stdexcept>
#include <string>

namespace dl::data {

std::string_view basis_name(PolynomialBasis basis) {
    switch (basis) {
    case PolynomialBasis::power:
        return "power";
    case PolynomialBasis::legendre:
        return "legendre";
    case PolynomialBasis::chebyshev:
        return "chebyshev";
    }
    return "unknown";
}

PolynomialBasis parse_polynomial_basis(std::string_view name) {
    for (const PolynomialBasis basis :
         {PolynomialBasis::power, PolynomialBasis::legendre, PolynomialBasis::chebyshev}) {
        if (name == basis_name(basis)) {
            return basis;
        }
    }
    throw std::invalid_argument(
        std::format("unknown polynomial basis '{}' (expected power, legendre or chebyshev)", name));
}

std::vector<double> basis_values(PolynomialBasis basis, Index degree, double u) {
    std::vector<double> values;
    values.reserve(degree + 1);
    values.push_back(1.0);
    if (degree == 0) {
        return values;
    }
    values.push_back(u);
    for (Index n = 1; n < degree; ++n) {
        const auto order = static_cast<double>(n);
        const double current = values[n];
        const double previous = values[n - 1];
        switch (basis) {
        case PolynomialBasis::power:
            values.push_back(u * current);
            break;
        case PolynomialBasis::legendre:
            values.push_back(((2 * order + 1) * u * current - order * previous) / (order + 1));
            break;
        case PolynomialBasis::chebyshev:
            values.push_back(2 * u * current - previous);
            break;
        }
    }
    return values;
}

Tensor PolynomialFeatures::expand(const Tensor& inputs) const {
    if (inputs.rank() != 2 || inputs.dim(1) != 1) {
        throw std::invalid_argument(std::format(
            "PolynomialFeatures: inputs must be [samples, 1], got {}", to_string(inputs.shape())));
    }
    if (!(input_min < input_max)) {
        throw std::invalid_argument("PolynomialFeatures: input_min must be < input_max");
    }
    const double low = input_min;
    const double high = input_max;
    Tensor features({inputs.dim(0), degree});
    for (Index sample = 0; sample < inputs.dim(0); ++sample) {
        const double u = (2.0 * static_cast<double>(inputs[sample]) - low - high) / (high - low);
        const std::vector<double> values = basis_values(basis, degree, u);
        for (Index power = 1; power <= degree; ++power) {
            features(sample, power - 1) = static_cast<Scalar>(values[power]);
        }
    }
    return features;
}

} // namespace dl::data
