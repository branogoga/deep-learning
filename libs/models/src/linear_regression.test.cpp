#include "dl/models/linear_regression.hpp"

#include <cmath>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/dense_regression.hpp"
#include "dl/models/least_squares.hpp"

namespace dl::models {
namespace {

// Two inputs on very different scales, as in real data: x1 in [0, 1), x2 in [1000, 3000).
data::Dataset unevenly_scaled(Index samples = 200) {
    RandomNumberGenerator random_number_generator{31};
    data::Dataset dataset = data::make_linear(samples,
                                              {.weight = Tensor({1, 2}, {2.0F, 3.0F}),
                                               .bias = Tensor({1}, {-1.0F}),
                                               .noise_standard_deviation = 0.1F,
                                               .input_min = 0,
                                               .input_max = 1},
                                              random_number_generator);
    // Same targets, but x2 is now measured on a scale 2000 times larger and shifted by 1000: in
    // raw units its weight is 3 / 2000.
    for (Index i = 0; i < dataset.size(); ++i) {
        dataset.inputs(i, Index{1}) = 1000 + 2000 * dataset.inputs(i, Index{1});
    }
    return dataset;
}

void expect_same_layer(const neural_network::Dense& actual, const neural_network::Dense& expected,
                       double tolerance) {
    for (Index i = 0; i < expected.weight().value.size(); ++i) {
        EXPECT_NEAR(actual.weight().value[i], expected.weight().value[i], tolerance)
            << "weight " << i;
    }
    EXPECT_NEAR(actual.bias().value[0], expected.bias().value[0], tolerance) << "bias";
}

TEST(LinearRegression, StandardizedGradientDescentReachesTheExactSolution) {
    const data::Dataset dataset = unevenly_scaled();
    const neural_network::Dense exact = fit_least_squares(dataset);
    const LinearRegression fitted =
        fit_linear_regression(dataset, {.solver = Solver::gradient_descent,
                                        .standardize = true,
                                        .training = {.epochs = 500, .learning_rate = 0.3F}});
    // Raw weights differ by orders of magnitude, so compare predictions instead.
    const Tensor expected = exact.forward(dataset.inputs);
    const Tensor actual = fitted.layer.forward(dataset.inputs);
    for (Index i = 0; i < dataset.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-3) << "sample " << i;
    }
}

TEST(LinearRegression, RawGradientDescentWithTheSameSettingsDiverges) {
    const LinearRegression fitted = fit_linear_regression(
        unevenly_scaled(), {.solver = Solver::gradient_descent,
                            .standardize = false,
                            .training = {.epochs = 50, .learning_rate = 0.3F}});
    EXPECT_FALSE(std::isfinite(fitted.layer.weight().value[1]))
        << "inputs around 2000 make every step overshoot";
}

TEST(LinearRegression, BothViewsDescribeTheSameModel) {
    const data::Dataset dataset = unevenly_scaled(50);
    for (const bool standardize : {true, false}) {
        const LinearRegression fitted = fit_linear_regression(
            dataset, {.solver = Solver::normal_equation, .standardize = standardize});
        const Tensor raw = fitted.layer.forward(dataset.inputs);
        const Tensor standardized = fitted.standardized_layer.forward(
            data::standardize(dataset.inputs, fitted.standardization));
        for (Index i = 0; i < dataset.size(); ++i) {
            EXPECT_NEAR(raw[i], standardized[i], 1e-4) << "standardize " << standardize;
        }
    }
}

TEST(LinearRegression, NormalEquationIsTheSameWithOrWithoutStandardization) {
    const data::Dataset dataset = unevenly_scaled(50);
    const LinearRegression standardized =
        fit_linear_regression(dataset, {.solver = Solver::normal_equation, .standardize = true});
    const LinearRegression raw =
        fit_linear_regression(dataset, {.solver = Solver::normal_equation, .standardize = false});
    expect_same_layer(standardized.standardized_layer, raw.standardized_layer, 1e-3);
}

TEST(LinearRegression, UnfoldUndoesFold) {
    const data::Standardization standardization{.mean = Tensor({2}, {5.0F, -1.0F}),
                                                .standard_deviation = Tensor({2}, {2.0F, 0.5F})};
    const neural_network::Dense layer{Tensor({1, 2}, {3.0F, -4.0F}), Tensor({1}, {0.5F})};
    expect_same_layer(
        unfold_standardization(fold_standardization(layer, standardization), standardization),
        layer, 1e-5);
}

} // namespace
} // namespace dl::models
