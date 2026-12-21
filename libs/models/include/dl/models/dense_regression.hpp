#pragma once

#include "dl/data/dataset.hpp"
#include "dl/data/standardization.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models {

/// Full-batch gradient descent of one Dense layer with mean squared error loss (linear regression).
/// Fits a plane (2 inputs), a hyperplane (n inputs) or several of them at once (m outputs).
///
/// Each epoch, for the whole dataset at once:
///     Y = X * W^T + b  ->  L = MSE(Y, T)  ->  G = dL/dY  ->  Dense::backward accumulates
///     dL/dW = G^T * X and dL/db = column sums of G  ->  one stochastic gradient descent step
///
/// Throws std::invalid_argument if the dataset is empty or does not match the layer's shape.
TrainResult train_dense_regression(neural_network::Dense& layer, const data::Dataset& data,
                                   const TrainingConfiguration& configuration,
                                   const EpochCallback& on_epoch = {});

/// Mean squared error of the layer's predictions on the dataset.
[[nodiscard]] Scalar evaluate_dense_regression(const neural_network::Dense& layer,
                                               const data::Dataset& data);

/// Turns a layer trained on standardized inputs x' = (x - m) / s into an equivalent layer that
/// takes the raw inputs x:
///     y = w * (x - m) / s + b  =  (w / s) * x + (b - sum_k w_k * m_k / s_k)
/// so the saved model, predict and the ONNX export need no knowledge of the standardization.
[[nodiscard]] neural_network::Dense
fold_standardization(const neural_network::Dense& layer,
                     const data::Standardization& standardization);

} // namespace dl::models
