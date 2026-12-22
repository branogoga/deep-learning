#include "dl/models/polynomial_regression.hpp"

#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>

#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/models/dense_regression.hpp"
#include "dl/models/least_squares.hpp"

namespace dl::models {

std::string_view solver_name(Solver solver) {
    switch (solver) {
    case Solver::normal_equation:
        return "normal";
    case Solver::gradient_descent:
        return "gradient";
    }
    return "unknown";
}

Solver parse_solver(std::string_view name) {
    for (const Solver solver : {Solver::normal_equation, Solver::gradient_descent}) {
        if (name == solver_name(solver)) {
            return solver;
        }
    }
    throw std::invalid_argument(
        std::format("unknown solver '{}' (expected normal or gradient)", name));
}

Tensor PolynomialModel::predict(const Tensor& inputs) const {
    return layer.forward(features.expand(inputs));
}

PolynomialModel fit_polynomial(const data::Dataset& data, const data::PolynomialFeatures& features,
                               Solver solver, const TrainingConfiguration& training,
                               const EpochCallback& on_epoch) {
    if (data.features() != 1 || data.outputs() != 1) {
        throw std::invalid_argument(std::format(
            "fit_polynomial: need inputs and targets of shape [samples, 1], got {} and {}",
            to_string(data.inputs.shape()), to_string(data.targets.shape())));
    }
    const data::Dataset expanded{.inputs = features.expand(data.inputs), .targets = data.targets};
    if (solver == Solver::normal_equation) {
        return PolynomialModel{features, fit_least_squares(expanded, training.l2_regularization)};
    }
    neural_network::Dense layer(features.degree, 1);
    (void)train_dense_regression(layer, expanded, training, on_epoch);
    return PolynomialModel{features, std::move(layer)};
}

Scalar root_mean_squared_error(const PolynomialModel& model, const data::Dataset& data) {
    return std::sqrt(loss_function::mean_squared_error(model.predict(data.inputs), data.targets));
}

} // namespace dl::models
