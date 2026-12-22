#pragma once

#include "dl/data/dataset.hpp"
#include "dl/data/polynomial_features.hpp"
#include "dl/models/solver.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models {

/// A polynomial y = w_1 phi_1(x) + ... + w_M phi_M(x) + b: fixed polynomial features of one input
/// feeding a Dense layer with one output. The model is nonlinear in x but linear in the weights,
/// so it is trained like any other linear regression.
struct PolynomialModel {
    data::PolynomialFeatures features;
    neural_network::Dense layer;

    /// [samples, 1] -> [samples, 1]
    [[nodiscard]] Tensor predict(const Tensor& inputs) const;
};

/// Fits the polynomial to a dataset with inputs and targets of shape [samples, 1], using
/// training.l2_regularization with either solver; epochs and learning rate only matter for
/// gradient descent, which starts from zero weights.
[[nodiscard]] PolynomialModel
fit_polynomial(const data::Dataset& data, const data::PolynomialFeatures& features, Solver solver,
               const TrainingConfiguration& training = {}, const EpochCallback& on_epoch = {});

/// Root mean squared error sqrt(MSE), in the units of the targets.
[[nodiscard]] Scalar root_mean_squared_error(const PolynomialModel& model,
                                             const data::Dataset& data);

} // namespace dl::models
