#include "dl/models/single_neuron.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

TEST(SingleNeuron, LearnsANoiselessLine) {
    Rng rng{42};
    const data::Dataset1D ds =
        data::make_linear(64, {.slope = 2, .intercept = 1, .noise_stddev = 0}, rng);
    neural_network::Neuron neuron{-0.5F, 0.0F};

    const TrainResult result =
        train_single_neuron(neuron, ds, TrainConfig{.epochs = 500, .learning_rate = 0.1F});

    EXPECT_NEAR(neuron.weight().value, 2.0F, 1e-3);
    EXPECT_NEAR(neuron.bias().value, 1.0F, 1e-3);
    EXPECT_LT(result.final_loss, 1e-5F);
    EXPECT_LT(evaluate_single_neuron(neuron, ds), 1e-5F);
}

TEST(SingleNeuron, LossDecreasesEveryEpoch) {
    Rng rng{3};
    const data::Dataset1D ds = data::make_linear(32, {.noise_stddev = 0.1F}, rng);
    neural_network::Neuron neuron;

    std::vector<Scalar> losses;
    train_single_neuron(neuron, ds, TrainConfig{.epochs = 50, .learning_rate = 0.1F},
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

    Rng rng;
    const data::Dataset1D ds = data::make_linear(4, {}, rng);
    EXPECT_THROW(train_single_neuron(neuron, ds, {.epochs = 0}), std::invalid_argument);
}

} // namespace
} // namespace dl::models
