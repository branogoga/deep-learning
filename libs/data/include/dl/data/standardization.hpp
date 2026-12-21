#pragma once

#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Per-feature mean and standard deviation, used to rescale inputs to
///     x' = (x - mean) / standard_deviation
/// so that every feature has mean 0 and standard deviation 1.
///
/// Why: gradient descent uses a single learning rate for all weights. A feature with large
/// values or a large offset makes its weight's gradient large, and the learning rate that
/// keeps that weight stable is far too small for the others. After standardization the loss
/// surface is close to round and one learning rate suits every weight.
///
/// Fit it on the training inputs only, then apply the same values to any data the model sees.
struct Standardization {
    Tensor mean;               ///< [features]
    Tensor standard_deviation; ///< [features]; a constant feature gets 1 to avoid dividing by 0
};

/// Computes mean and (population) standard deviation of each column of a [samples, features]
/// matrix, accumulating in double with Welford's algorithm.
/// Throws std::invalid_argument if inputs is not a non-empty matrix.
[[nodiscard]] Standardization fit_standardization(const Tensor& inputs);

/// Returns (inputs - mean) / standard_deviation, column by column.
/// Throws std::invalid_argument if the number of columns does not match.
[[nodiscard]] Tensor standardize(const Tensor& inputs, const Standardization& standardization);

} // namespace dl::data
