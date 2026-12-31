#include "dl/models/logistic_optimization.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "dataset_checks.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/loss-function/binary_cross_entropy.hpp"
#include "dl/tensor/sparse_matrix.hpp"

namespace dl::models {

namespace {

/// Calls visit(column, value) for the entries of one row: all of them for a dense matrix, the
/// stored ones for a sparse matrix.
template <typename Visit>
void for_each_in_row(const Tensor& inputs, Index row, Visit&& visit) {
    const Index columns = inputs.dim(1);
    const Scalar* values = inputs.data().data() + row * columns;
    for (Index column = 0; column < columns; ++column) {
        visit(column, static_cast<double>(values[column]));
    }
}

template <typename Visit>
void for_each_in_row(const SparseMatrix& inputs, Index row, Visit&& visit) {
    const auto columns = inputs.row_columns(row);
    const auto values = inputs.row_values(row);
    for (Index entry = 0; entry < columns.size(); ++entry) {
        visit(columns[entry], static_cast<double>(values[entry]));
    }
}

double sigmoid(double z) {
    if (z >= 0) {
        return 1 / (1 + std::exp(-z));
    }
    const double exponential = std::exp(z);
    return exponential / (1 + exponential);
}

/// J and (if `gradient` is not empty) its gradient for parameters laid out as the weights
/// [outputs, features] row by row, then the biases [outputs].
template <InputBatch Batch>
double objective_and_gradient(const data::BasicDataset<Batch>& data, Index outputs,
                              std::span<const double> parameters, double l2_regularization,
                              std::span<double> gradient) {
    const Index samples = data.size();
    const Index features = data.features();
    const Index weights = outputs * features;
    const Scalar* targets = data.targets.data().data();
    std::ranges::fill(gradient, 0.0);
    double value = 0;
    for (Index sample = 0; sample < samples; ++sample) {
        for (Index output = 0; output < outputs; ++output) {
            const double* row_weights = parameters.data() + output * features;
            double z = parameters[weights + output];
            for_each_in_row(data.inputs, sample,
                            [&](Index column, double x) { z += x * row_weights[column]; });
            const double target = targets[sample * outputs + output];
            // max(z, 0) - z t + ln(1 + e^-|z|): never the logarithm of 0, never an overflow.
            value += std::max(z, 0.0) - z * target + std::log1p(std::exp(-std::abs(z)));
            if (!gradient.empty()) {
                const double residual = sigmoid(z) - target;
                double* row_gradient = gradient.data() + output * features;
                for_each_in_row(data.inputs, sample, [&](Index column, double x) {
                    row_gradient[column] += residual * x;
                });
                gradient[weights + output] += residual;
            }
        }
    }
    const double scale = 1 / static_cast<double>(samples * outputs);
    value *= scale;
    for (double& entry : gradient) {
        entry *= scale;
    }
    for (Index i = 0; i < weights; ++i) {
        value += l2_regularization * parameters[i] * parameters[i];
        if (!gradient.empty()) {
            gradient[i] += 2 * l2_regularization * parameters[i];
        }
    }
    return value;
}

std::vector<double> flatten(const neural_network::Dense& layer) {
    std::vector<double> parameters;
    parameters.reserve(layer.weight().value.size() + layer.bias().value.size());
    for (const Scalar value : layer.weight().value.data()) {
        parameters.push_back(value);
    }
    for (const Scalar value : layer.bias().value.data()) {
        parameters.push_back(value);
    }
    return parameters;
}

void unflatten(std::span<const double> parameters, neural_network::Dense& layer) {
    Tensor& weight = layer.weight().value;
    Tensor& bias = layer.bias().value;
    for (Index i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<Scalar>(parameters[i]);
    }
    for (Index i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<Scalar>(parameters[weight.size() + i]);
    }
}

template <InputBatch Batch>
void require_valid(const neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                   Scalar l2_regularization, const char* caller) {
    detail::require_matching(layer, data, caller);
    for (const Scalar target : data.targets.data()) {
        if (!(target >= Scalar{0} && target <= Scalar{1})) {
            throw std::invalid_argument(
                std::format("{}: targets must lie in [0, 1], got {}", caller, target));
        }
    }
    if (!(l2_regularization >= Scalar{0})) {
        throw std::invalid_argument(std::format("{}: l2_regularization must be >= 0", caller));
    }
}

double largest_magnitude(std::span<const double> values) {
    double largest = 0;
    for (const double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

/// Solves A x = b for a symmetric positive definite A (n x n, row by row) by Cholesky,
/// A = L L^T. Returns false if A is not positive definite.
bool solve_positive_definite(std::vector<double> matrix, std::vector<double>& right_hand_side) {
    const Index n = right_hand_side.size();
    for (Index j = 0; j < n; ++j) {
        double diagonal = matrix[j * n + j];
        for (Index k = 0; k < j; ++k) {
            diagonal -= matrix[j * n + k] * matrix[j * n + k];
        }
        if (!(diagonal > 0)) {
            return false;
        }
        const double root = std::sqrt(diagonal);
        matrix[j * n + j] = root;
        for (Index i = j + 1; i < n; ++i) {
            double sum = matrix[i * n + j];
            for (Index k = 0; k < j; ++k) {
                sum -= matrix[i * n + k] * matrix[j * n + k];
            }
            matrix[i * n + j] = sum / root;
        }
    }
    // L y = b, then L^T x = y.
    for (Index i = 0; i < n; ++i) {
        double sum = right_hand_side[i];
        for (Index k = 0; k < i; ++k) {
            sum -= matrix[i * n + k] * right_hand_side[k];
        }
        right_hand_side[i] = sum / matrix[i * n + i];
    }
    for (Index i = n; i-- > 0;) {
        double sum = right_hand_side[i];
        for (Index k = i + 1; k < n; ++k) {
            sum -= matrix[k * n + i] * right_hand_side[k];
        }
        right_hand_side[i] = sum / matrix[i * n + i];
    }
    return true;
}

} // namespace

template <InputBatch Batch>
double logistic_objective(const neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                          Scalar l2_regularization) {
    detail::require_matching(layer, data, "logistic_objective");
    return objective_and_gradient(data, layer.outputs(), flatten(layer), l2_regularization, {});
}

template <InputBatch Batch>
double
train_logistic_regression(neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                          optimizer::Optimizer& optimizer, const OptimizedTraining& configuration,
                          const OptimizationCallback& on_epoch) {
    require_valid(layer, data, configuration.l2_regularization, "train_logistic_regression");
    if (configuration.epochs == 0) {
        throw std::invalid_argument("train_logistic_regression: epochs must be > 0");
    }
    const Index samples = data.size();
    const bool full_batch = configuration.batch_size == 0 || configuration.batch_size >= samples;
    std::vector<Index> order(samples);
    std::iota(order.begin(), order.end(), Index{0});
    RandomNumberGenerator random_number_generator{configuration.seed};

    // One step on a batch: the same arithmetic as the TrainingConfiguration recipe.
    const auto step = [&](const Batch& inputs, const Tensor& targets) {
        const Tensor logits = layer.forward(inputs);
        layer.zero_gradient();
        layer.accumulate_gradients(
            inputs, loss_function::binary_cross_entropy_with_logits_gradient(logits, targets));
        if (configuration.l2_regularization > Scalar{0}) {
            layer.weight().gradient +=
                (Scalar{2} * configuration.l2_regularization) * layer.weight().value;
        }
        optimizer.step(layer.parameters());
    };

    using Clock = std::chrono::steady_clock;
    Clock::duration training_time{};
    Index steps = 0;
    std::optional<double> last_objective; // from the last report, to not compute it twice
    for (Index epoch = 1; epoch <= configuration.epochs; ++epoch) {
        const auto start = Clock::now();
        if (full_batch) {
            step(data.inputs, data.targets);
            ++steps;
        } else {
            std::ranges::shuffle(order, random_number_generator.engine());
            for (Index first = 0; first < samples; first += configuration.batch_size) {
                const auto batch = std::span<const Index>{order}.subspan(
                    first, std::min(configuration.batch_size, samples - first));
                step(select_rows(data.inputs, batch), select_rows(data.targets, batch));
                ++steps;
            }
        }
        training_time += Clock::now() - start;
        if (on_epoch) {
            last_objective = logistic_objective(layer, data, configuration.l2_regularization);
            on_epoch(OptimizationReport{.epoch = epoch,
                                        .steps = steps,
                                        .objective = *last_objective,
                                        .seconds =
                                            std::chrono::duration<double>(training_time).count()});
        }
    }
    return last_objective ? *last_objective
                          : logistic_objective(layer, data, configuration.l2_regularization);
}

template <InputBatch Batch>
double fit_logistic_lbfgs(neural_network::Dense& layer, const data::BasicDataset<Batch>& data,
                          Scalar l2_regularization, const optimizer::LbfgsOptions& options,
                          const std::function<void(const optimizer::LbfgsReport&)>& on_iteration) {
    require_valid(layer, data, l2_regularization, "fit_logistic_lbfgs");
    const Index outputs = layer.outputs();
    const auto objective = [&](std::span<const double> parameters, std::span<double> gradient) {
        return objective_and_gradient(data, outputs, parameters, l2_regularization, gradient);
    };
    const std::vector<double> parameters =
        optimizer::minimize_lbfgs(objective, flatten(layer), options, on_iteration);
    unflatten(parameters, layer);
    return logistic_objective(layer, data, l2_regularization);
}

double fit_logistic_newton(neural_network::Dense& layer, const data::Dataset& data,
                           Scalar l2_regularization, const NewtonOptions& options,
                           const std::function<void(const NewtonReport&)>& on_iteration) {
    require_valid(layer, data, l2_regularization, "fit_logistic_newton");
    if (layer.outputs() != 1) {
        throw std::invalid_argument("fit_logistic_newton: needs exactly one output");
    }
    const Index samples = data.size();
    const Index features = data.features();
    const Index size = features + 1; // the weights, then the bias
    const Scalar* inputs = data.inputs.data().data();
    const double l2 = l2_regularization;

    std::vector<double> parameters = flatten(layer);
    std::vector<double> gradient(size);
    std::vector<double> trial(size);
    std::vector<double> trial_gradient(size);
    double value = objective_and_gradient(data, 1, parameters, l2, gradient);

    for (Index iteration = 1; iteration <= options.iterations; ++iteration) {
        if (largest_magnitude(gradient) < options.gradient_tolerance) {
            break;
        }
        // H = [X 1]^T diag(p (1 - p)) [X 1] / N, lower triangle first, then mirrored.
        std::vector<double> hessian(size * size, 0.0);
        std::vector<double> extended(size, 1.0);
        for (Index sample = 0; sample < samples; ++sample) {
            double z = parameters[features];
            for (Index k = 0; k < features; ++k) {
                extended[k] = inputs[sample * features + k];
                z += extended[k] * parameters[k];
            }
            const double probability = sigmoid(z);
            const double weight = probability * (1 - probability) / static_cast<double>(samples);
            for (Index i = 0; i < size; ++i) {
                const double scaled = weight * extended[i];
                for (Index j = 0; j <= i; ++j) {
                    hessian[i * size + j] += scaled * extended[j];
                }
            }
        }
        for (Index i = 0; i < size; ++i) {
            for (Index j = 0; j < i; ++j) {
                hessian[j * size + i] = hessian[i * size + j];
            }
        }
        for (Index i = 0; i < features; ++i) {
            hessian[i * size + i] += 2 * l2;
        }

        std::vector<double> direction(size);
        for (Index i = 0; i < size; ++i) {
            direction[i] = -gradient[i];
        }
        if (!solve_positive_definite(std::move(hessian), direction)) {
            throw std::runtime_error(
                "fit_logistic_newton: the Hessian is not positive definite (add l2 "
                "regularization)");
        }

        // Backtracking from the whole step: the Armijo condition.
        double slope = 0;
        for (Index i = 0; i < size; ++i) {
            slope += gradient[i] * direction[i];
        }
        double step_length = 1;
        double trial_value = value;
        for (int attempt = 0; attempt < 60; ++attempt) {
            for (Index i = 0; i < size; ++i) {
                trial[i] = parameters[i] + step_length * direction[i];
            }
            trial_value = objective_and_gradient(data, 1, trial, l2, trial_gradient);
            if (trial_value <= value + 1e-4 * step_length * slope) {
                break;
            }
            step_length /= 2;
        }
        if (!(trial_value < value)) {
            break; // no progress left at double precision
        }
        parameters.swap(trial);
        gradient.swap(trial_gradient);
        value = trial_value;
        if (on_iteration) {
            on_iteration(NewtonReport{.iteration = iteration,
                                      .value = value,
                                      .gradient_norm = largest_magnitude(gradient),
                                      .step_length = step_length});
        }
    }
    unflatten(parameters, layer);
    return logistic_objective(layer, data, l2_regularization);
}

template double logistic_objective(const neural_network::Dense&, const data::Dataset&, Scalar);
template double logistic_objective(const neural_network::Dense&, const data::SparseDataset&,
                                   Scalar);
template double train_logistic_regression(neural_network::Dense&, const data::Dataset&,
                                          optimizer::Optimizer&, const OptimizedTraining&,
                                          const OptimizationCallback&);
template double train_logistic_regression(neural_network::Dense&, const data::SparseDataset&,
                                          optimizer::Optimizer&, const OptimizedTraining&,
                                          const OptimizationCallback&);
template double fit_logistic_lbfgs(neural_network::Dense&, const data::Dataset&, Scalar,
                                   const optimizer::LbfgsOptions&,
                                   const std::function<void(const optimizer::LbfgsReport&)>&);
template double fit_logistic_lbfgs(neural_network::Dense&, const data::SparseDataset&, Scalar,
                                   const optimizer::LbfgsOptions&,
                                   const std::function<void(const optimizer::LbfgsReport&)>&);

} // namespace dl::models
