#include "dl/models/logistic_optimization.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/clusters.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/optimizer/stochastic_gradient_descent.hpp"
#include "dl/tensor/sparse_matrix.hpp"

namespace dl::models {
namespace {

/// Two overlapping clouds away from the origin, so the bias and the weights pull against each
/// other and the minimum is a real one (the classes can't be separated).
data::Dataset overlapping_clouds() {
    RandomNumberGenerator random_number_generator{7};
    return data::make_gaussian_clusters(
        400, {.distance = 2, .spread = 1, .positive_fraction = 0.4F, .center = {3, -2}},
        random_number_generator);
}

constexpr Scalar l2 = 0.01F;

double newton_minimum(const data::Dataset& dataset) {
    neural_network::Dense layer(dataset.features(), 1);
    return fit_logistic_newton(layer, dataset, l2);
}

// With zero weights every p is 1/2, so every sample costs ln 2.
TEST(LogisticOptimization, ObjectiveAtZeroIsLnTwo) {
    const data::Dataset dataset = overlapping_clouds();
    const neural_network::Dense layer(2, 1);
    EXPECT_NEAR(logistic_objective(layer, dataset, l2), std::numbers::ln2, 1e-12);
}

// The optimizer-driven loop with full batches and gradient descent is the old recipe.
TEST(LogisticOptimization, FullBatchGradientDescentRepeatsTheOriginalRecipe) {
    const data::Dataset dataset = overlapping_clouds();
    neural_network::Dense original(2, 1);
    train_logistic_regression(original, dataset,
                              {.epochs = 50, .learning_rate = 0.3F, .l2_regularization = l2});
    neural_network::Dense optimized(2, 1);
    optimizer::StochasticGradientDescent gradient_descent{0.3F};
    train_logistic_regression(optimized, dataset, gradient_descent,
                              {.epochs = 50, .l2_regularization = l2});
    EXPECT_EQ(original.weight().value, optimized.weight().value);
    EXPECT_EQ(original.bias().value, optimized.bias().value);
}

// Newton and L-BFGS are different methods; they must land on the same minimum.
TEST(LogisticOptimization, NewtonAndLbfgsAgreeOnTheMinimum) {
    const data::Dataset dataset = overlapping_clouds();
    std::vector<NewtonReport> newton_steps;
    neural_network::Dense newton(2, 1);
    const double newton_value =
        fit_logistic_newton(newton, dataset, l2, {},
                            [&](const NewtonReport& report) { newton_steps.push_back(report); });
    neural_network::Dense lbfgs(2, 1);
    const double lbfgs_value = fit_logistic_lbfgs(lbfgs, dataset, l2);

    EXPECT_NEAR(newton_value, lbfgs_value, 1e-9);
    EXPECT_LT(newton_value, std::numbers::ln2);
    EXPECT_NEAR(newton.weight().value[0], lbfgs.weight().value[0], 1e-4);
    EXPECT_NEAR(newton.bias().value[0], lbfgs.bias().value[0], 1e-4);
    // Newton: a handful of steps, the last ones whole.
    ASSERT_FALSE(newton_steps.empty());
    EXPECT_LE(newton_steps.size(), 10U);
    EXPECT_EQ(newton_steps.back().step_length, 1.0);
    EXPECT_LT(newton_steps.back().gradient_norm, 1e-10);
}

TEST(LogisticOptimization, MomentumAndAdamGetCloseToTheMinimum) {
    const data::Dataset dataset = overlapping_clouds();
    const double minimum = newton_minimum(dataset);
    for (const char* name : {"momentum", "nesterov", "adam"}) {
        neural_network::Dense layer(2, 1);
        const auto optimizer = optimizer::make_optimizer(name, name[0] == 'a' ? 0.05F : 0.1F);
        const double value = train_logistic_regression(layer, dataset, *optimizer,
                                                       {.epochs = 1000, .l2_regularization = l2});
        EXPECT_LT(value - minimum, 1e-5) << name;
        EXPECT_GE(value - minimum, -1e-7) << name; // nothing goes below the minimum
    }
}

// Mini-batches: 10 steps per epoch, each on a different shuffled tenth of the data. In the same
// 100 epochs (the same work) they get much closer than one full-batch step per epoch.
TEST(LogisticOptimization, MiniBatchesConvergeAndReportEveryEpoch) {
    const data::Dataset dataset = overlapping_clouds();
    const double minimum = newton_minimum(dataset);
    neural_network::Dense layer(2, 1);
    optimizer::StochasticGradientDescent gradient_descent{0.2F};
    std::vector<OptimizationReport> reports;
    train_logistic_regression(layer, dataset, gradient_descent,
                              {.epochs = 100, .batch_size = 40, .l2_regularization = l2},
                              [&](const OptimizationReport& report) { reports.push_back(report); });
    ASSERT_EQ(reports.size(), 100U);
    EXPECT_EQ(reports.front().steps, 10U);
    EXPECT_EQ(reports.back().steps, 1000U);
    EXPECT_GE(reports.back().seconds, reports.front().seconds);
    neural_network::Dense full_batch(2, 1);
    optimizer::StochasticGradientDescent full_batch_descent{0.2F};
    const double full_batch_value = train_logistic_regression(
        full_batch, dataset, full_batch_descent, {.epochs = 100, .l2_regularization = l2});
    EXPECT_LT(reports.back().objective - minimum, 0.01);
    EXPECT_LT(reports.back().objective - minimum, (full_batch_value - minimum) / 3);
}

TEST(LogisticOptimization, SparseInputsGiveTheSameMinimum) {
    const data::Dataset dataset = overlapping_clouds();
    const data::SparseDataset sparse{SparseMatrix::from_dense(dataset.inputs), dataset.targets};
    neural_network::Dense dense_layer(2, 1);
    neural_network::Dense sparse_layer(2, 1);
    const double dense_value = fit_logistic_lbfgs(dense_layer, dataset, l2);
    const double sparse_value = fit_logistic_lbfgs(sparse_layer, sparse, l2);
    EXPECT_NEAR(dense_value, sparse_value, 1e-12);
}

TEST(LogisticOptimization, RejectsBadSettings) {
    const data::Dataset dataset = overlapping_clouds();
    neural_network::Dense layer(2, 1);
    optimizer::StochasticGradientDescent gradient_descent{0.1F};
    EXPECT_THROW(train_logistic_regression(layer, dataset, gradient_descent, {.epochs = 0}),
                 std::invalid_argument);
    EXPECT_THROW(
        train_logistic_regression(layer, dataset, gradient_descent, {.l2_regularization = -1}),
        std::invalid_argument);
    neural_network::Dense two_outputs(2, 2);
    const data::Dataset two_targets{dataset.inputs, Tensor({dataset.size(), 2}, 0.0F)};
    EXPECT_THROW(fit_logistic_newton(two_outputs, two_targets, l2), std::invalid_argument);
    neural_network::Dense wrong_inputs(3, 1);
    EXPECT_THROW(fit_logistic_lbfgs(wrong_inputs, dataset, l2), std::invalid_argument);
}

} // namespace
} // namespace dl::models
