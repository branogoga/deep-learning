#include "dl/models/least_squares.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dl::models {

namespace {

using Matrix = std::vector<std::vector<double>>;

/// Solves A * X = B for several right-hand sides (the columns of B) by Gaussian elimination
/// with partial pivoting. Overwrites its arguments.
Matrix solve(Matrix a, Matrix b) {
    const std::size_t n = a.size();
    double largest = 0;
    for (const auto& row : a) {
        for (const double value : row) {
            largest = std::max(largest, std::abs(value));
        }
    }
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) {
                pivot = row;
            }
        }
        if (std::abs(a[pivot][column]) <= 1e-12 * largest) {
            throw std::runtime_error(
                "fit_least_squares: the normal equation is singular (too few distinct samples "
                "for the number of features); add L2 regularization or more data");
        }
        std::swap(a[column], a[pivot]);
        std::swap(b[column], b[pivot]);
        for (std::size_t row = column + 1; row < n; ++row) {
            const double factor = a[row][column] / a[column][column];
            for (std::size_t k = column; k < n; ++k) {
                a[row][k] -= factor * a[column][k];
            }
            for (std::size_t output = 0; output < b[row].size(); ++output) {
                b[row][output] -= factor * b[column][output];
            }
        }
    }
    const std::size_t outputs = b.empty() ? 0 : b[0].size();
    Matrix x(n, std::vector<double>(outputs, 0.0));
    for (std::size_t row = n; row-- > 0;) {
        for (std::size_t output = 0; output < outputs; ++output) {
            double sum = b[row][output];
            for (std::size_t k = row + 1; k < n; ++k) {
                sum -= a[row][k] * x[k][output];
            }
            x[row][output] = sum / a[row][row];
        }
    }
    return x;
}

} // namespace

neural_network::Dense fit_least_squares(const data::Dataset& data, Scalar l2_regularization) {
    if (data.size() == 0 || data.targets.rank() != 2 || data.targets.dim(0) != data.size() ||
        data.outputs() == 0) {
        throw std::invalid_argument(
            std::format("fit_least_squares: dataset is empty or inputs {} and targets {} disagree",
                        to_string(data.inputs.shape()), to_string(data.targets.shape())));
    }
    if (l2_regularization < Scalar{0}) {
        throw std::invalid_argument("fit_least_squares: l2_regularization must be >= 0");
    }

    const Index samples = data.size();
    const Index features = data.features();
    const Index outputs = data.outputs();
    const Index unknowns = features + 1; // weights, then the bias
    const auto augmented = [&](Index sample, Index column) {
        return column < features ? static_cast<double>(data.inputs(sample, column)) : 1.0;
    };

    Matrix normal_matrix(unknowns, std::vector<double>(unknowns, 0.0));
    Matrix right_hand_side(unknowns, std::vector<double>(outputs, 0.0));
    for (Index sample = 0; sample < samples; ++sample) {
        for (Index row = 0; row < unknowns; ++row) {
            const double value = augmented(sample, row);
            for (Index column = 0; column < unknowns; ++column) {
                normal_matrix[row][column] += value * augmented(sample, column);
            }
            for (Index output = 0; output < outputs; ++output) {
                right_hand_side[row][output] +=
                    value * static_cast<double>(data.targets(sample, output));
            }
        }
    }
    const double ridge = static_cast<double>(samples) * static_cast<double>(outputs) *
                         static_cast<double>(l2_regularization);
    for (Index feature = 0; feature < features; ++feature) {
        normal_matrix[feature][feature] += ridge;
    }

    const Matrix beta = solve(std::move(normal_matrix), std::move(right_hand_side));
    Tensor weight({outputs, features});
    Tensor bias({outputs});
    for (Index output = 0; output < outputs; ++output) {
        for (Index feature = 0; feature < features; ++feature) {
            weight(output, feature) = static_cast<Scalar>(beta[feature][output]);
        }
        bias[output] = static_cast<Scalar>(beta[features][output]);
    }
    return neural_network::Dense{std::move(weight), std::move(bias)};
}

} // namespace dl::models
