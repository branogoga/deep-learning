#include "dl/data/shapes.hpp"

#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>
#include <string>

namespace dl::data {

Shape parse_shape(std::string_view name) {
    if (name == "ring") {
        return Shape::ring;
    }
    if (name == "moons") {
        return Shape::moons;
    }
    throw std::invalid_argument(
        std::format("unknown shape '{}' (expected ring or moons)", std::string{name}));
}

Dataset make_shape(Shape shape, Index samples, Scalar noise,
                   RandomNumberGenerator& random_number_generator) {
    if (samples < 2 || !(noise >= 0)) {
        throw std::invalid_argument(std::format(
            "make_shape: need at least 2 samples and noise >= 0 (got {}, {})", samples, noise));
    }
    const Index ones = samples / 2;
    Dataset dataset{.inputs = Tensor({samples, 2}), .targets = Tensor({samples, 1})};
    for (Index row = 0; row < samples; ++row) {
        const bool one = row < ones;
        double x = 0;
        double y = 0;
        if (shape == Shape::ring) {
            // Uniform in area: the radius is the square root of a uniform value between the
            // squared radii.
            const double inner = one ? 0.0 : 1.5;
            const double outer = one ? 1.0 : 2.5;
            const double radius = std::sqrt(random_number_generator.uniform(
                static_cast<Scalar>(inner * inner), static_cast<Scalar>(outer * outer)));
            const double angle = random_number_generator.uniform(0, 2 * std::numbers::pi_v<Scalar>);
            x = radius * std::cos(angle);
            y = radius * std::sin(angle);
        } else {
            const double t = random_number_generator.uniform(0, std::numbers::pi_v<Scalar>);
            x = one ? 1 - std::cos(t) : std::cos(t);
            y = one ? 0.5 - std::sin(t) : std::sin(t);
        }
        if (noise > 0) {
            x += random_number_generator.normal(0, noise);
            y += random_number_generator.normal(0, noise);
        }
        dataset.inputs(row, 0) = static_cast<Scalar>(x);
        dataset.inputs(row, 1) = static_cast<Scalar>(y);
        dataset.targets(row, 0) = one ? 1.0F : 0.0F;
    }
    return dataset;
}

Tensor quadratic_features(const Tensor& inputs) {
    if (inputs.rank() != 2) {
        throw std::invalid_argument("quadratic_features: a [samples, inputs] matrix expected");
    }
    const Index n = inputs.dim(1);
    const Index columns = n + n * (n + 1) / 2;
    Tensor result({inputs.dim(0), columns});
    for (Index row = 0; row < inputs.dim(0); ++row) {
        Index column = 0;
        for (Index i = 0; i < n; ++i) {
            result(row, column++) = inputs(row, i);
        }
        for (Index i = 0; i < n; ++i) {
            for (Index j = i; j < n; ++j) {
                result(row, column++) = inputs(row, i) * inputs(row, j);
            }
        }
    }
    return result;
}

} // namespace dl::data
