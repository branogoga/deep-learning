#include "dl/models/dense_regression.hpp"

#include <format>
#include <stdexcept>
#include <utility>

#include "dataset_checks.hpp"
#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/optimizer/stochastic_gradient_descent.hpp"

namespace dl::models {

namespace detail {

void require_matching(const neural_network::Dense& layer, const data::Dataset& data,
                      const char* caller) {
    if (data.size() == 0 || data.targets.rank() != 2 || data.targets.dim(0) != data.size()) {
        throw std::invalid_argument(
            std::format("{}: dataset is empty or inputs {} and targets {} disagree", caller,
                        to_string(data.inputs.shape()), to_string(data.targets.shape())));
    }
    if (data.features() != layer.inputs() || data.outputs() != layer.outputs()) {
        throw std::invalid_argument(
            std::format("{}: dataset has {} features and {} outputs, layer expects {} and {}",
                        caller, data.features(), data.outputs(), layer.inputs(), layer.outputs()));
    }
}

} // namespace detail

using detail::require_matching;

TrainResult train_dense_regression(neural_network::Dense& layer, const data::Dataset& data,
                                   const TrainingConfiguration& configuration,
                                   const EpochCallback& on_epoch) {
    require_matching(layer, data, "train_dense_regression");
    if (configuration.epochs == 0) {
        throw std::invalid_argument("train_dense_regression: epochs must be > 0");
    }
    if (configuration.l2_regularization < Scalar{0}) {
        throw std::invalid_argument("train_dense_regression: l2_regularization must be >= 0");
    }

    const optimizer::StochasticGradientDescent stochastic_gradient_descent{
        configuration.learning_rate};
    Scalar loss_value = 0;

    for (Index epoch = 1; epoch <= configuration.epochs; ++epoch) {
        // Forward: every sample at once, one per row.
        const Tensor predictions = layer.forward(data.inputs);
        loss_value = loss_function::mean_squared_error(predictions, data.targets);

        // Backward
        layer.zero_gradient();
        layer.backward(data.inputs,
                       loss_function::mean_squared_error_gradient(predictions, data.targets));
        if (configuration.l2_regularization > Scalar{0}) {
            // d/dw of l2 * w^2 is 2 * l2 * w (weights only, not the bias).
            layer.weight().gradient +=
                (Scalar{2} * configuration.l2_regularization) * layer.weight().value;
        }

        // Update
        stochastic_gradient_descent.step(layer.parameters());

        if (on_epoch) {
            on_epoch(EpochReport{.epoch = epoch, .loss = loss_value, .accuracy = {}});
        }
    }
    return TrainResult{loss_value};
}

Scalar evaluate_dense_regression(const neural_network::Dense& layer, const data::Dataset& data) {
    require_matching(layer, data, "evaluate_dense_regression");
    return loss_function::mean_squared_error(layer.forward(data.inputs), data.targets);
}

neural_network::Dense fold_standardization(const neural_network::Dense& layer,
                                           const data::Standardization& standardization) {
    const Index inputs = layer.inputs();
    if (standardization.mean.size() != inputs ||
        standardization.standard_deviation.size() != inputs) {
        throw std::invalid_argument(
            std::format("fold_standardization: standardization has {} features, layer expects {}",
                        standardization.mean.size(), inputs));
    }
    Tensor weight = layer.weight().value;
    Tensor bias = layer.bias().value;
    for (Index output = 0; output < layer.outputs(); ++output) {
        for (Index input = 0; input < inputs; ++input) {
            weight(output, input) /= standardization.standard_deviation[input];
            bias[output] -= weight(output, input) * standardization.mean[input];
        }
    }
    return neural_network::Dense{std::move(weight), std::move(bias)};
}

} // namespace dl::models
