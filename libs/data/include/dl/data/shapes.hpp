#pragma once

#include <string_view>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

/// Two classes in the plane that no straight line separates.
///
/// ring: class 1 is a disc, radius uniform in area up to 1; class 0 a ring around it, radius
/// between 1.5 and 2.5 (also uniform in area). The circle of radius 1.25 separates them.
/// moons: two interleaving half circles of radius 1; class 0 the upper one, (cos t, sin t), class
/// 1 the lower one, (1 - cos t, 0.5 - sin t), for t uniform in [0, pi].
///
/// Half the samples (rounded down) in each class, class 1 first; Gaussian noise of standard
/// deviation `noise` added to each coordinate. Inputs [samples, 2], targets [samples, 1].
/// Throws std::invalid_argument for fewer than 2 samples or a negative noise.
enum class Shape {
    ring,
    moons,
};

[[nodiscard]] Shape parse_shape(std::string_view name);
[[nodiscard]] Dataset make_shape(Shape shape, Index samples, Scalar noise,
                                 RandomNumberGenerator& random_number_generator);

/// The inputs followed by every product of two of them, x_i x_j for i <= j:
/// (x1, x2) -> (x1, x2, x1^2, x1 x2, x2^2). [samples, n] -> [samples, n + n (n + 1) / 2].
[[nodiscard]] Tensor quadratic_features(const Tensor& inputs);

} // namespace dl::data
