#include "dl/models/single_neuron.hpp"

#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

// ---------------------------------------------------------------------------------------------
// Learning linear functions y = slope * x + intercept (noiseless, so the fit must be exact)
// ---------------------------------------------------------------------------------------------

struct LinearCase {
    std::string name;
    Scalar slope;
    Scalar intercept;
    Scalar x_min{-1};
    Scalar x_max{1};
    TrainingConfiguration training{.epochs = 500, .learning_rate = 0.1F};
};

void PrintTo(const LinearCase& linear_case, std::ostream* stream) {
    *stream << linear_case.name;
}

class SingleNeuronLearnsLinearFunction : public ::testing::TestWithParam<LinearCase> {};

TEST_P(SingleNeuronLearnsLinearFunction, RecoversSlopeAndIntercept) {
    const LinearCase& linear_case = GetParam();
    RandomNumberGenerator random_number_generator{42};
    const data::Dataset1D dataset = data::make_linear(64,
                                                      {.slope = linear_case.slope,
                                                       .intercept = linear_case.intercept,
                                                       .noise_standard_deviation = 0,
                                                       .x_min = linear_case.x_min,
                                                       .x_max = linear_case.x_max},
                                                      random_number_generator);
    neural_network::Neuron neuron{-0.5F, 0.0F};

    const TrainResult result = train_single_neuron(neuron, dataset, linear_case.training);

    EXPECT_NEAR(neuron.weight().value, linear_case.slope, 1e-3);
    EXPECT_NEAR(neuron.bias().value, linear_case.intercept, 1e-3);
    EXPECT_LT(result.final_loss, 1e-5F);
}

INSTANTIATE_TEST_SUITE_P(
    Lines, SingleNeuronLearnsLinearFunction,
    ::testing::Values(
        LinearCase{.name = "Identity", .slope = 1, .intercept = 0},
        LinearCase{.name = "PositiveSlope", .slope = 2, .intercept = 1},
        LinearCase{.name = "NegativeSlope", .slope = -3, .intercept = 0.5F},
        LinearCase{.name = "SteepLine", .slope = 5, .intercept = -2},
        LinearCase{.name = "LargeIntercept", .slope = 0.5F, .intercept = 10},
        // A constant function: the neuron learns w = 0 and puts the value into the bias.
        LinearCase{.name = "Constant", .slope = 0, .intercept = 3},
        // Inputs far from zero make w and b strongly coupled: learning rate 0.1 would diverge,
        // and convergence is slow. This is why inputs are usually normalized to around zero.
        LinearCase{.name = "ShiftedInputsNeedSmallerLearningRate",
                   .slope = 2,
                   .intercept = 1,
                   .x_min = 2,
                   .x_max = 4,
                   .training = {.epochs = 6000, .learning_rate = 0.05F}}),
    [](const ::testing::TestParamInfo<LinearCase>& parameter_info) {
        return parameter_info.param.name;
    });

// ---------------------------------------------------------------------------------------------
// Learning a single value
// ---------------------------------------------------------------------------------------------

// With input x = 0 the neuron reduces to its bias: y = b. Minimizing the mean squared error
// then drives b to the mean of the targets, and w never changes (its gradient g * x is 0).
TEST(SingleNeuron, WithZeroInputLearnsTheMeanOfTheTargets) {
    const data::Dataset1D dataset{.x = {0, 0, 0, 0}, .y = {2, 4, 9, 5}};
    neural_network::Neuron neuron{0.7F, 0.0F};

    train_single_neuron(neuron, dataset, {.epochs = 200, .learning_rate = 0.1F});

    EXPECT_NEAR(neuron.bias().value, 5.0F, 1e-4) << "mean of {2, 4, 9, 5}";
    EXPECT_FLOAT_EQ(neuron.weight().value, 0.7F) << "weight must not move when x is always 0";
}

TEST(SingleNeuron, LearnsANoisyConstant) {
    RandomNumberGenerator random_number_generator{7};
    const data::Dataset1D dataset =
        data::make_linear(2000, {.slope = 0, .intercept = 3, .noise_standard_deviation = 0.5F},
                          random_number_generator);
    neural_network::Neuron neuron;

    train_single_neuron(neuron, dataset, {.epochs = 500, .learning_rate = 0.1F});

    // With 2000 samples the noise averages out: standard error of the mean is 0.5 / sqrt(2000).
    EXPECT_NEAR(neuron.bias().value, 3.0F, 0.05);
    EXPECT_NEAR(neuron.weight().value, 0.0F, 0.1);
}

// ---------------------------------------------------------------------------------------------
// Noisy data: gradient descent must find the same answer as the exact formula
// ---------------------------------------------------------------------------------------------

// For y = w x + b, the mean squared error has a closed-form minimum (ordinary least squares):
//   w* = cov(x, y) / var(x),   b* = mean(y) - w* mean(x)
TEST(SingleNeuron, MatchesTheClosedFormLeastSquaresSolution) {
    RandomNumberGenerator random_number_generator{11};
    const data::Dataset1D dataset = data::make_linear(
        200, {.slope = -1.5F, .intercept = 0.25F, .noise_standard_deviation = 0.3F},
        random_number_generator);

    double mean_x = 0;
    double mean_y = 0;
    for (Index i = 0; i < dataset.size(); ++i) {
        mean_x += dataset.x[i];
        mean_y += dataset.y[i];
    }
    mean_x /= static_cast<double>(dataset.size());
    mean_y /= static_cast<double>(dataset.size());
    double covariance = 0;
    double variance = 0;
    for (Index i = 0; i < dataset.size(); ++i) {
        covariance += (dataset.x[i] - mean_x) * (dataset.y[i] - mean_y);
        variance += (dataset.x[i] - mean_x) * (dataset.x[i] - mean_x);
    }
    const double best_weight = covariance / variance;
    const double best_bias = mean_y - best_weight * mean_x;

    neural_network::Neuron neuron;
    train_single_neuron(neuron, dataset, {.epochs = 1000, .learning_rate = 0.1F});

    EXPECT_NEAR(neuron.weight().value, best_weight, 1e-4);
    EXPECT_NEAR(neuron.bias().value, best_bias, 1e-4);
}

// ---------------------------------------------------------------------------------------------
// Training dynamics
// ---------------------------------------------------------------------------------------------

TEST(SingleNeuron, LossDecreasesEveryEpoch) {
    RandomNumberGenerator random_number_generator{3};
    const data::Dataset1D dataset =
        data::make_linear(32, {.noise_standard_deviation = 0.1F}, random_number_generator);
    neural_network::Neuron neuron;

    std::vector<Scalar> losses;
    train_single_neuron(neuron, dataset, TrainingConfiguration{.epochs = 50, .learning_rate = 0.1F},
                        [&](const EpochReport& report) { losses.push_back(report.loss); });

    ASSERT_EQ(losses.size(), 50U);
    for (std::size_t i = 1; i < losses.size(); ++i) {
        EXPECT_LE(losses[i], losses[i - 1]) << "epoch " << i + 1;
    }
}

// Each step overshoots the minimum by more than it corrects, so the loss grows every epoch.
// For the bias the loss curvature is 2, so any learning rate above 2 / 2 = 1 diverges.
TEST(SingleNeuron, TooLargeLearningRateDiverges) {
    RandomNumberGenerator random_number_generator{5};
    const data::Dataset1D dataset = data::make_linear(32, {}, random_number_generator);
    neural_network::Neuron neuron;

    std::vector<Scalar> losses;
    train_single_neuron(neuron, dataset, {.epochs = 30, .learning_rate = 1.5F},
                        [&](const EpochReport& report) { losses.push_back(report.loss); });

    EXPECT_GT(losses.back(), 1000.0F * losses.front());
}

TEST(SingleNeuron, RejectsInvalidInput) {
    neural_network::Neuron neuron;
    const data::Dataset1D empty;
    EXPECT_THROW(train_single_neuron(neuron, empty, {}), std::invalid_argument);

    RandomNumberGenerator random_number_generator;
    const data::Dataset1D dataset = data::make_linear(4, {}, random_number_generator);
    EXPECT_THROW(train_single_neuron(neuron, dataset, {.epochs = 0}), std::invalid_argument);
}

} // namespace
} // namespace dl::models
