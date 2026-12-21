#pragma once

#include <span>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::loss_function {

/// Mean squared error:  L = 1/N * sum_i (prediction_i - target_i)^2
/// Throws std::invalid_argument if the spans are empty or differ in size.
[[nodiscard]] Scalar mean_squared_error(std::span<const Scalar> predictions,
                                        std::span<const Scalar> targets);

/// Gradient of mean_squared_error() with respect to each prediction:
///   dL/dprediction_i = 2/N * (prediction_i - target_i)
[[nodiscard]] std::vector<Scalar> mean_squared_error_gradient(std::span<const Scalar> predictions,
                                                              std::span<const Scalar> targets);

/// Tensor versions: the mean is taken over all elements (N = samples * outputs), and the
/// gradient has the shape of the predictions. Throws std::invalid_argument if shapes differ.
[[nodiscard]] Scalar mean_squared_error(const Tensor& predictions, const Tensor& targets);
[[nodiscard]] Tensor mean_squared_error_gradient(const Tensor& predictions, const Tensor& targets);

} // namespace dl::loss_function
