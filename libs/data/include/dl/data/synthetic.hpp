#pragma once

#include <vector>

#include "dl/core/random_number_generator.hpp"
#include "dl/core/types.hpp"

namespace dl::data {

/// Paired scalar inputs and targets.
struct Dataset1D {
    std::vector<Scalar> x;
    std::vector<Scalar> y;

    [[nodiscard]] Index size() const noexcept { return x.size(); }
};

/// y = slope * x + intercept + N(0, noise_standard_deviation), with x ~ U(x_min, x_max).
struct LinearSpecification {
    Scalar slope{2};
    Scalar intercept{1};
    Scalar noise_standard_deviation{0};
    Scalar x_min{-1};
    Scalar x_max{1};
};

/// Throws std::invalid_argument for samples == 0, x_min >= x_max or negative noise.
[[nodiscard]] Dataset1D make_linear(Index samples, const LinearSpecification& specification,
                                    RandomNumberGenerator& random_number_generator);

} // namespace dl::data
