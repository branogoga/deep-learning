#pragma once

#include <cstdint>
#include <functional>

#include "dl/data/dataset.hpp"
#include "dl/neural-network/dense.hpp"
#include "dl/optimizer/lbfgs.hpp"
#include "dl/optimizer/optimizer.hpp"
#include "dl/tensor/input_batch.hpp"

namespace dl::models {

/// Logistic regression trained by any optimizer, to compare them. Every function here minimizes
/// the same objective,
///     J(W, b) = mean cross-entropy over all elements + l2_regularization * (sum of squared
///     weights)
/// (biases not penalized), and computes it the same way, in double precision, so the values
/// they reach can be compared to many digits. The functions taking a batch are compiled for
/// Dataset and SparseDataset.

/// J for the layer's current parameters. Throws std::invalid_argument if the dataset doesn't
/// match the layer.
template <InputBatch Batch>
[[nodiscard]] double logistic_objective(const neural_network::Dense& layer,
                                        const data::BasicDataset<Batch>& data,
                                        Scalar l2_regularization);

struct OptimizedTraining {
    Index epochs{100};
    /// Samples per step. 0 (or at least the number of samples) means the whole dataset: one step
    /// per epoch. Otherwise every epoch shuffles the samples and takes one step per batch (the
    /// last batch may be smaller).
    Index batch_size{0};
    Scalar l2_regularization{0};
    std::uint64_t seed{42}; ///< for the shuffling
};

/// After every epoch: J on the whole dataset, and the seconds spent training so far, not
/// counting the time spent computing J for these reports.
struct OptimizationReport {
    Index epoch; ///< 1-based
    Index steps; ///< optimizer steps so far
    double objective;
    double seconds;
};

using OptimizationCallback = std::function<void(const OptimizationReport&)>;

/// Each step: logits of the batch -> dJ/dz = (p - t) / batch elements -> Dense gradients ->
/// + 2 * l2_regularization * W -> optimizer.step(). With batch_size 0 and gradient descent this
/// is train_logistic_regression() with TrainingConfiguration, step for step. Returns J after the
/// last epoch. Throws std::invalid_argument if the dataset doesn't match the layer, a target is
/// outside [0, 1], epochs is 0 or l2_regularization < 0.
template <InputBatch Batch>
double
train_logistic_regression(neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                          optimizer::Optimizer& optimizer, const OptimizedTraining& configuration,
                          const OptimizationCallback& on_epoch = {});

/// Minimizes J with L-BFGS (see optimizer::minimize_lbfgs), starting from the layer's current
/// parameters, which it then replaces. Each evaluation of J and its gradient is one pass over the
/// data, like one epoch of full-batch gradient descent. Returns J at the end. Throws
/// std::invalid_argument as train_logistic_regression() does.
template <InputBatch Batch>
double
fit_logistic_lbfgs(neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                   Scalar l2_regularization, const optimizer::LbfgsOptions& options = {},
                   const std::function<void(const optimizer::LbfgsReport&)>& on_iteration = {});

struct NewtonOptions {
    Index iterations{50};
    double gradient_tolerance{1e-10}; ///< stop when the gradient's largest entry is below this
};

struct NewtonReport {
    Index iteration;
    double value;
    double gradient_norm; ///< the gradient's largest entry, in size
    double step_length;   ///< the fraction of the Newton step the line search took (1 = all of it)
};

/// Newton's method for one output and dense inputs: each iteration builds the Hessian
///     H = [X 1]^T diag(p (1 - p)) [X 1] / N  +  2 * l2_regularization on the weights' diagonal
/// ((n + 1) x (n + 1), n the features), solves H d = -g by Cholesky, and moves along d with
/// backtracking (the Armijo condition), starting at the whole step. Near the minimum every step
/// doubles the correct digits. Each iteration costs N (n + 1)^2 for H and (n + 1)^3 / 6 for the
/// solve: fine for 30 features, not for 30,000. Starts from the layer's current parameters and
/// replaces them; returns J. Throws std::invalid_argument for more than one output or as
/// train_logistic_regression() does, std::runtime_error if H is not positive definite.
double fit_logistic_newton(neural_network::Dense& layer, const data::Dataset& data,
                           Scalar l2_regularization, const NewtonOptions& options = {},
                           const std::function<void(const NewtonReport&)>& on_iteration = {});

} // namespace dl::models
