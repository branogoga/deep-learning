#pragma once

#include "dl/data/dataset.hpp"
#include "dl/data/standardization.hpp"
#include "dl/models/solver.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models {

struct LinearRegressionOptions {
    Solver solver{Solver::gradient_descent};
    /// Train on inputs standardized with the training set's mean and standard deviation.
    bool standardize{true};
    /// Epochs and learning rate (gradient descent only) and L2 regularization (both solvers).
    /// L2 penalizes the weights the solver works with: standardized ones when standardize is set.
    TrainingConfiguration training{};
};

/// The same fitted model, written for two kinds of input.
struct LinearRegression {
    /// Takes the raw inputs: use it to predict, save and export.
    neural_network::Dense layer;
    /// Mean and standard deviation of every training input (computed even without standardize).
    data::Standardization standardization;
    /// Takes standardized inputs. Its weights are in target units per standard deviation of the
    /// input, so they compare across inputs measured in different units: a larger |weight| means
    /// a typical change of that input moves the prediction more.
    neural_network::Dense standardized_layer;
};

/// Linear regression y = W x + b on a training set, the recipe for real data: optionally
/// standardize, fit with either solver (gradient descent starts from zero weights), then express
/// the result in raw and in standardized inputs. on_epoch reports the training MSE of gradient
/// descent. Throws std::invalid_argument for an empty dataset or a negative L2 strength.
[[nodiscard]] LinearRegression fit_linear_regression(const data::Dataset& training,
                                                     const LinearRegressionOptions& options,
                                                     const EpochCallback& on_epoch = {});

/// The inverse of fold_standardization: the layer on standardized inputs x' = (x - m) / s that
/// predicts what `layer` predicts on the raw x,
///     w' = w * s,   b' = b + sum_k w_k * m_k
[[nodiscard]] neural_network::Dense
unfold_standardization(const neural_network::Dense& layer,
                       const data::Standardization& standardization);

} // namespace dl::models
