#include "dl/models/dense_regression.hpp"

#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/synthetic.hpp"

namespace dl::models {
namespace {

using neural_network::Dense;

void expect_near_all(const Tensor& actual, const Tensor& expected, double tolerance,
                     const char* what) {
    ASSERT_EQ(actual.shape(), expected.shape()) << what;
    for (Index i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tolerance) << what << " element " << i;
    }
}

// --- Noiseless hyperplanes: training must recover the generating weights exactly ----------

struct HyperplaneCase {
    std::string name;
    std::vector<Scalar> weights; ///< one output, so the weight matrix is [1, weights.size()]
    Scalar bias;
    Scalar input_min{-1};
    Scalar input_max{1};
    TrainingConfiguration configuration{.epochs = 600, .learning_rate = 0.5F};
};

void PrintTo(const HyperplaneCase& hyperplane, std::ostream* stream) {
    *stream << hyperplane.name;
}

class DenseRegressionHyperplane : public ::testing::TestWithParam<HyperplaneCase> {};

TEST_P(DenseRegressionHyperplane, RecoversWeightsAndBias) {
    const HyperplaneCase& hyperplane = GetParam();
    const Index inputs = hyperplane.weights.size();
    RandomNumberGenerator random_number_generator{11};
    const data::LinearSpecification specification{.weight = Tensor({1, inputs}, hyperplane.weights),
                                                  .bias = Tensor({1}, {hyperplane.bias}),
                                                  .input_min = hyperplane.input_min,
                                                  .input_max = hyperplane.input_max};
    const data::Dataset dataset = data::make_linear(200, specification, random_number_generator);

    Dense layer(inputs, 1);
    const TrainResult result = train_dense_regression(layer, dataset, hyperplane.configuration);

    EXPECT_LT(result.final_loss, 1e-6F);
    expect_near_all(layer.weight().value, specification.weight, 1e-3, "weight");
    expect_near_all(layer.bias().value, specification.bias, 1e-3, "bias");
}

INSTANTIATE_TEST_SUITE_P(
    OneInput, DenseRegressionHyperplane,
    ::testing::Values(
        HyperplaneCase{.name = "Identity", .weights = {1.0F}, .bias = 0.0F},
        HyperplaneCase{.name = "PositiveSlope", .weights = {2.0F}, .bias = 1.0F},
        HyperplaneCase{.name = "NegativeSlope", .weights = {-3.0F}, .bias = 0.5F},
        HyperplaneCase{.name = "SteepLine", .weights = {5.0F}, .bias = -2.0F},
        HyperplaneCase{.name = "LargeIntercept", .weights = {0.5F}, .bias = 10.0F},
        // A constant function: the weight goes to 0 and the value goes into the bias.
        HyperplaneCase{.name = "Constant", .weights = {0.0F}, .bias = 3.0F},
        // Inputs far from zero couple w and b strongly: learning rate 0.1 would diverge, and
        // convergence is slow. This is why inputs are standardized in practice.
        HyperplaneCase{.name = "ShiftedInputsNeedSmallerLearningRate",
                       .weights = {2.0F},
                       .bias = 1.0F,
                       .input_min = 2,
                       .input_max = 4,
                       .configuration = {.epochs = 6000, .learning_rate = 0.05F}}),
    [](const ::testing::TestParamInfo<HyperplaneCase>& parameter_info) {
        return parameter_info.param.name;
    });

INSTANTIATE_TEST_SUITE_P(
    SeveralInputs, DenseRegressionHyperplane,
    ::testing::Values(
        // Two inputs: a plane z = 3x - 2y + 1 through 3D points.
        HyperplaneCase{.name = "Plane", .weights = {3.0F, -2.0F}, .bias = 1.0F},
        // A plane through the origin, tilted along one axis only.
        HyperplaneCase{.name = "PlaneAlongOneAxis", .weights = {0.0F, 1.5F}, .bias = 0.0F},
        // Three inputs: RGB -> grayscale luminance, inputs in [0, 1].
        HyperplaneCase{.name = "Grayscale",
                       .weights = {0.299F, 0.587F, 0.114F},
                       .bias = 0.0F,
                       .input_min = 0,
                       .input_max = 1,
                       .configuration = {.epochs = 5000, .learning_rate = 0.3F}},
        // Eight inputs, one of which (index 5) does not matter: its weight must go to 0.
        HyperplaneCase{.name = "EightInputsOneUseless",
                       .weights = {1.0F, -1.0F, 0.5F, 2.0F, -0.25F, 0.0F, 3.0F, -2.0F},
                       .bias = -0.5F,
                       .configuration = {.epochs = 1500, .learning_rate = 0.5F}}),
    [](const ::testing::TestParamInfo<HyperplaneCase>& parameter_info) {
        return parameter_info.param.name;
    });

// --- One input: learning a single value -----------------------------------------------------

Dense neuron(Scalar weight, Scalar bias) {
    return Dense{Tensor({1, 1}, {weight}), Tensor({1}, {bias})};
}

// With input x = 0 the neuron reduces to its bias: y = b. Minimizing the mean squared error
// then drives b to the mean of the targets, and w never changes (its gradient g * x is 0).
TEST(DenseRegression, WithZeroInputLearnsTheMeanOfTheTargets) {
    const data::Dataset dataset{.inputs = Tensor({4, 1}, 0.0F),
                                .targets = Tensor({4, 1}, {2.0F, 4.0F, 9.0F, 5.0F})};
    Dense layer = neuron(0.7F, 0.0F);

    (void)train_dense_regression(layer, dataset, {.epochs = 200, .learning_rate = 0.1F});

    EXPECT_NEAR(layer.bias().value[0], 5.0F, 1e-4) << "mean of {2, 4, 9, 5}";
    EXPECT_FLOAT_EQ(layer.weight().value[0], 0.7F) << "weight must not move when x is always 0";
}

TEST(DenseRegression, LearnsANoisyConstant) {
    RandomNumberGenerator random_number_generator{7};
    const data::Dataset dataset = data::make_linear(2000,
                                                    {.weight = Tensor({1, 1}, {0.0F}),
                                                     .bias = Tensor({1}, {3.0F}),
                                                     .noise_standard_deviation = 0.5F},
                                                    random_number_generator);
    Dense layer(1, 1);

    (void)train_dense_regression(layer, dataset, {.epochs = 500, .learning_rate = 0.1F});

    // With 2000 samples the noise averages out: standard error of the mean is 0.5 / sqrt(2000).
    EXPECT_NEAR(layer.bias().value[0], 3.0F, 0.05);
    EXPECT_NEAR(layer.weight().value[0], 0.0F, 0.1);
}

// For y = w x + b, the minimum of the mean squared error has a simple closed form (ordinary
// least squares):  w* = cov(x, y) / var(x),  b* = mean(y) - w* mean(x)
TEST(DenseRegression, OneInputMatchesTheClosedFormLeastSquaresSolution) {
    RandomNumberGenerator random_number_generator{11};
    const data::Dataset dataset = data::make_linear(200,
                                                    {.weight = Tensor({1, 1}, {-1.5F}),
                                                     .bias = Tensor({1}, {0.25F}),
                                                     .noise_standard_deviation = 0.3F},
                                                    random_number_generator);
    const auto x = dataset.inputs.data();
    const auto y = dataset.targets.data();

    double mean_x = 0;
    double mean_y = 0;
    for (Index i = 0; i < dataset.size(); ++i) {
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x /= static_cast<double>(dataset.size());
    mean_y /= static_cast<double>(dataset.size());
    double covariance = 0;
    double variance = 0;
    for (Index i = 0; i < dataset.size(); ++i) {
        covariance += (x[i] - mean_x) * (y[i] - mean_y);
        variance += (x[i] - mean_x) * (x[i] - mean_x);
    }
    const double best_weight = covariance / variance;
    const double best_bias = mean_y - best_weight * mean_x;

    Dense layer(1, 1);
    (void)train_dense_regression(layer, dataset, {.epochs = 1000, .learning_rate = 0.1F});

    EXPECT_NEAR(layer.weight().value[0], best_weight, 1e-4);
    EXPECT_NEAR(layer.bias().value[0], best_bias, 1e-4);
}

// Each step overshoots the minimum by more than it corrects, so the loss grows every epoch.
// For the bias the loss curvature is 2, so any learning rate above 2 / 2 = 1 diverges.
TEST(DenseRegression, TooLargeLearningRateDiverges) {
    RandomNumberGenerator random_number_generator{5};
    const data::Dataset dataset =
        data::make_linear(32, {.weight = Tensor({1, 1}, {2.0F}), .bias = Tensor({1}, {1.0F})},
                          random_number_generator);
    Dense layer(1, 1);

    std::vector<Scalar> losses;
    (void)train_dense_regression(layer, dataset, {.epochs = 30, .learning_rate = 1.5F},
                                 [&](const EpochReport& report) { losses.push_back(report.loss); });

    EXPECT_GT(losses.back(), 1000.0F * losses.front());
}

// --- Several outputs --------------------------------------------------------------------------

TEST(DenseRegression, SeveralOutputsAreIndependentPlanes) {
    RandomNumberGenerator random_number_generator{12};
    const data::LinearSpecification specification{
        .weight = Tensor({2, 3}, {1.0F, 2.0F, 3.0F, -1.0F, 0.0F, 0.5F}),
        .bias = Tensor({2}, {0.5F, -2.0F})};
    const data::Dataset dataset = data::make_linear(200, specification, random_number_generator);

    Dense layer(3, 2);
    (void)train_dense_regression(layer, dataset, {.epochs = 800, .learning_rate = 0.5F});

    expect_near_all(layer.weight().value, specification.weight, 1e-3, "weight");
    expect_near_all(layer.bias().value, specification.bias, 1e-3, "bias");
}

// --- Noisy data: gradient descent must reach the least squares solution --------------------

/// Solves A * x = b for a small dense system by Gaussian elimination with partial pivoting.
std::vector<double> solve(std::vector<std::vector<double>> a, std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) {
                pivot = row;
            }
        }
        std::swap(a[column], a[pivot]);
        std::swap(b[column], b[pivot]);
        for (std::size_t row = column + 1; row < n; ++row) {
            const double factor = a[row][column] / a[column][column];
            for (std::size_t k = column; k < n; ++k) {
                a[row][k] -= factor * a[column][k];
            }
            b[row] -= factor * b[column];
        }
    }
    std::vector<double> x(n);
    for (std::size_t row = n; row-- > 0;) {
        double sum = b[row];
        for (std::size_t k = row + 1; k < n; ++k) {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    return x;
}

/// Normal equation (X~^T X~) beta = X~^T t, where X~ is X with a column of ones appended,
/// so beta = (w_1 ... w_n, b). Computed in double, independently of the training code.
std::vector<double> least_squares(const data::Dataset& dataset) {
    const Index features = dataset.features();
    const Index unknowns = features + 1;
    const auto augmented = [&](Index sample, Index column) {
        return column < features ? static_cast<double>(dataset.inputs(sample, column)) : 1.0;
    };
    std::vector<std::vector<double>> normal_matrix(unknowns, std::vector<double>(unknowns, 0.0));
    std::vector<double> right_hand_side(unknowns, 0.0);
    for (Index sample = 0; sample < dataset.size(); ++sample) {
        for (Index row = 0; row < unknowns; ++row) {
            for (Index column = 0; column < unknowns; ++column) {
                normal_matrix[row][column] += augmented(sample, row) * augmented(sample, column);
            }
            right_hand_side[row] +=
                augmented(sample, row) * static_cast<double>(dataset.targets(sample, 0));
        }
    }
    return solve(std::move(normal_matrix), std::move(right_hand_side));
}

TEST(DenseRegression, NoisyPlaneConvergesToNormalEquationSolution) {
    RandomNumberGenerator random_number_generator{13};
    const data::LinearSpecification specification{.weight = Tensor({1, 2}, {3.0F, -2.0F}),
                                                  .bias = Tensor({1}, {1.0F}),
                                                  .noise_standard_deviation = 0.3F};
    const data::Dataset dataset = data::make_linear(100, specification, random_number_generator);

    Dense layer(2, 1);
    (void)train_dense_regression(layer, dataset, {.epochs = 2000, .learning_rate = 0.5F});

    const std::vector<double> beta = least_squares(dataset);
    EXPECT_NEAR(layer.weight().value[0], beta[0], 1e-3);
    EXPECT_NEAR(layer.weight().value[1], beta[1], 1e-3);
    EXPECT_NEAR(layer.bias().value[0], beta[2], 1e-3);
    // Noise moves the best fit away from the generating plane, but not far.
    EXPECT_NEAR(beta[0], 3.0, 0.2);
    EXPECT_NEAR(beta[1], -2.0, 0.2);
}

// --- Feature scaling ---------------------------------------------------------------------

TEST(DenseRegression, StandardizationFixesShiftedInputs) {
    // Inputs far from zero, in [9, 11]: the bias gradient is dominated by the weights'.
    RandomNumberGenerator random_number_generator{14};
    const data::LinearSpecification specification{.weight = Tensor({1, 2}, {3.0F, -2.0F}),
                                                  .bias = Tensor({1}, {1.0F}),
                                                  .input_min = 9,
                                                  .input_max = 11};
    const data::Dataset raw = data::make_linear(200, specification, random_number_generator);
    const TrainingConfiguration configuration{.epochs = 500, .learning_rate = 0.1F};

    // The learning rate that is fine for inputs around 0 diverges here.
    Dense unscaled(2, 1);
    const TrainResult unscaled_result = train_dense_regression(unscaled, raw, configuration);
    EXPECT_FALSE(unscaled_result.final_loss < 1.0F) << "loss " << unscaled_result.final_loss;

    // Standardize, train with the same learning rate, then fold back to raw-input weights.
    const data::Standardization standardization = data::fit_standardization(raw.inputs);
    const data::Dataset scaled{.inputs = data::standardize(raw.inputs, standardization),
                               .targets = raw.targets};
    Dense layer(2, 1);
    const TrainResult result = train_dense_regression(layer, scaled, configuration);
    EXPECT_LT(result.final_loss, 1e-6F);

    const Dense folded = fold_standardization(layer, standardization);
    expect_near_all(folded.weight().value, specification.weight, 1e-3, "weight");
    expect_near_all(folded.bias().value, specification.bias, 1e-2, "bias");
    EXPECT_LT(evaluate_dense_regression(folded, raw), 1e-4F);
}

TEST(DenseRegression, FoldedLayerOnRawInputsEqualsLayerOnStandardizedInputs) {
    RandomNumberGenerator random_number_generator{15};
    const Dense layer = Dense::random(3, 2, random_number_generator);
    Tensor inputs({6, 3});
    for (Scalar& value : inputs.data()) {
        value = random_number_generator.uniform(-5.0F, 20.0F);
    }
    const data::Standardization standardization = data::fit_standardization(inputs);

    const Tensor expected = layer.forward(data::standardize(inputs, standardization));
    const Tensor actual = fold_standardization(layer, standardization).forward(inputs);
    expect_near_all(actual, expected, 1e-4, "output");
}

// --- Training behaviour ------------------------------------------------------------------

TEST(DenseRegression, LossDecreasesEveryEpochForSmallLearningRate) {
    RandomNumberGenerator random_number_generator{16};
    const data::Dataset dataset = data::make_linear(50,
                                                    {.weight = Tensor({1, 3}, {1.0F, -1.0F, 2.0F}),
                                                     .bias = Tensor({1}, {0.5F}),
                                                     .noise_standard_deviation = 0.1F},
                                                    random_number_generator);

    Dense layer(3, 1);
    std::vector<Scalar> losses;
    (void)train_dense_regression(layer, dataset, {.epochs = 100, .learning_rate = 0.05F},
                                 [&](const EpochReport& report) { losses.push_back(report.loss); });

    ASSERT_EQ(losses.size(), 100U);
    for (std::size_t i = 1; i < losses.size(); ++i) {
        EXPECT_LE(losses[i], losses[i - 1]) << "epoch " << i + 1;
    }
}

TEST(DenseRegression, RejectsMismatchedData) {
    RandomNumberGenerator random_number_generator;
    const data::Dataset plane = data::make_linear(
        10, {.weight = Tensor({1, 2}, 1.0F), .bias = Tensor({1})}, random_number_generator);
    const TrainingConfiguration configuration{};

    Dense three_inputs(3, 1);
    EXPECT_THROW((void)train_dense_regression(three_inputs, plane, configuration),
                 std::invalid_argument);
    Dense two_outputs(2, 2);
    EXPECT_THROW((void)train_dense_regression(two_outputs, plane, configuration),
                 std::invalid_argument);
    Dense layer(2, 1);
    EXPECT_THROW((void)train_dense_regression(layer, data::Dataset{}, configuration),
                 std::invalid_argument);
    EXPECT_THROW((void)train_dense_regression(layer, plane, {.epochs = 0}), std::invalid_argument);
    EXPECT_THROW((void)evaluate_dense_regression(three_inputs, plane), std::invalid_argument);
}

} // namespace
} // namespace dl::models
