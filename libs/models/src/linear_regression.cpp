#include "dl/models/linear_regression.hpp"

#include <format>
#include <stdexcept>
#include <utility>

#include "dl/models/dense_regression.hpp"
#include "dl/models/least_squares.hpp"

namespace dl::models {

neural_network::Dense unfold_standardization(const neural_network::Dense& layer,
                                             const data::Standardization& standardization) {
    const Index inputs = layer.inputs();
    const Index outputs = layer.outputs();
    if (standardization.mean.size() != inputs ||
        standardization.standard_deviation.size() != inputs) {
        throw std::invalid_argument(
            std::format("unfold_standardization: {} inputs, but a standardization of {}", inputs,
                        standardization.mean.size()));
    }
    Tensor weight({outputs, inputs});
    Tensor bias({outputs});
    for (Index output = 0; output < outputs; ++output) {
        double shifted_bias = layer.bias().value[output];
        for (Index input = 0; input < inputs; ++input) {
            const Scalar raw_weight = layer.weight().value(output, input);
            weight(output, input) = raw_weight * standardization.standard_deviation[input];
            shifted_bias +=
                static_cast<double>(raw_weight) * static_cast<double>(standardization.mean[input]);
        }
        bias[output] = static_cast<Scalar>(shifted_bias);
    }
    return neural_network::Dense{std::move(weight), std::move(bias)};
}

LinearRegression fit_linear_regression(const data::Dataset& training,
                                       const LinearRegressionOptions& options,
                                       const EpochCallback& on_epoch) {
    if (training.size() == 0) {
        throw std::invalid_argument("fit_linear_regression: empty training set");
    }
    data::Standardization standardization = data::fit_standardization(training.inputs);
    data::Dataset fitted_data = training;
    if (options.standardize) {
        fitted_data.inputs = data::standardize(training.inputs, standardization);
    }

    neural_network::Dense fitted = [&] {
        if (options.solver == Solver::normal_equation) {
            return fit_least_squares(fitted_data, options.training.l2_regularization);
        }
        neural_network::Dense layer(training.features(), training.outputs());
        (void)train_dense_regression(layer, fitted_data, options.training, on_epoch);
        return layer;
    }();

    if (options.standardize) {
        neural_network::Dense raw = fold_standardization(fitted, standardization);
        return {.layer = std::move(raw),
                .standardization = std::move(standardization),
                .standardized_layer = std::move(fitted)};
    }
    neural_network::Dense standardized = unfold_standardization(fitted, standardization);
    return {.layer = std::move(fitted),
            .standardization = std::move(standardization),
            .standardized_layer = std::move(standardized)};
}

} // namespace dl::models
