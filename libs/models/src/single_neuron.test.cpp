#include "dl/models/single_neuron.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

TEST(SingleNeuron, LearnsANoiselessLine) {
    RandomNumberGenerator random_number_generator{42};
    const data::Dataset1D dataset = data::make_linear(
        64, {.slope = 2, .intercept = 1, .noise_standard_deviation = 0}, random_number_generator);
    neural_network::Neuron neuron{-0.5F, 0.0F};

    const TrainResult result = train_single_neuron(
        neuron, dataset, TrainingConfiguration{.epochs = 500, .learning_rate = 0.1F});

    EXPECT_NEAR(neuron.weight().value, 2.0F, 1e-3);
    EXPECT_NEAR(neuron.bias().value, 1.0F, 1e-3);
    EXPECT_LT(result.final_loss, 1e-5F);
    EXPECT_LT(evaluate_single_neuron(neuron, dataset), 1e-5F);
}

TEST(SingleNeuron, LossDecreasesEveryEpoch) {
    RandomNumberGenerator random_number_generator{3};
    const data::Dataset1D dataset =
        data::make_linear(32, {.noise_standard_deviation = 0.1F}, random_number_generator);
    neural_network::Neuron neuron;

    std::vector<Scalar> losses;
    train_single_neuron(neuron, dataset, TrainingConfiguration{.epochs = 50, .learning_rate = 0.1F},
                        [&](const EpochReport& r) { losses.push_back(r.loss); });

    ASSERT_EQ(losses.size(), 50U);
    for (std::size_t i = 1; i < losses.size(); ++i) {
        EXPECT_LE(losses[i], losses[i - 1]) << "epoch " << i + 1;
    }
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
