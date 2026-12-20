#pragma once

#include <span>
#include <vector>

#include "dl/core/types.hpp"

namespace dl::loss_function {

/// Mean squared error:  L = 1/N * sum_i (pred_i - target_i)^2
/// Throws std::invalid_argument if the spans are empty or differ in size.
[[nodiscard]] Scalar mse(std::span<const Scalar> predictions, std::span<const Scalar> targets);

/// Gradient of mse() with respect to each prediction:  dL/dpred_i = 2/N * (pred_i - target_i)
[[nodiscard]] std::vector<Scalar> mse_gradient(std::span<const Scalar> predictions,
                                               std::span<const Scalar> targets);

} // namespace dl::loss_function
