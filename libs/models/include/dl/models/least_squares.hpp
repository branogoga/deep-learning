#pragma once

#include "dl/core/types.hpp"
#include "dl/data/dataset.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models {

/// The exact minimum of the objective train_dense_regression() descends,
///     mean squared error + l2_regularization * (sum of squared weights),
/// from the normal equation, solved in double precision for every output:
///     (X~^T X~ + N m l2 D) beta = X~^T t
/// X~ is the input matrix with a column of ones appended (for the bias), beta = (w, b), N the
/// number of samples, m the number of outputs, and D the identity without its bias entry.
///
/// Returns the layer holding the solution. Throws std::invalid_argument for an empty dataset or
/// a negative l2_regularization, and std::runtime_error if the system is singular (more
/// features than distinct samples without regularization).
[[nodiscard]] neural_network::Dense fit_least_squares(const data::Dataset& data,
                                                      Scalar l2_regularization = 0);

} // namespace dl::models
