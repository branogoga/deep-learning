#pragma once

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::models {

/// How good regression predictions are, each in its own way:
struct RegressionMetrics {
    /// sqrt(mean of squared errors): in the units of the targets, and large errors weigh more.
    Scalar root_mean_squared_error;
    /// mean of |error|: also in target units; every error counts by its size, so it is the
    /// typical miss and is less sensitive to a few outliers.
    Scalar mean_absolute_error;
    /// Coefficient of determination R^2 = 1 - (sum of squared errors) / (sum of squared
    /// deviations of the targets from their mean): the fraction of the targets' variance the
    /// model explains. 1 is perfect, 0 is no better than always predicting the mean, and below
    /// 0 is worse than that. With several outputs, the average of the per-output values.
    Scalar r_squared;
};

/// Compares predictions with targets of the same shape [samples, outputs], in double.
/// Throws std::invalid_argument for different shapes or no samples. R^2 is computed with the
/// mean of the given targets, so on a test set it uses the test set's mean.
[[nodiscard]] RegressionMetrics regression_metrics(const Tensor& predictions,
                                                   const Tensor& targets);

} // namespace dl::models
