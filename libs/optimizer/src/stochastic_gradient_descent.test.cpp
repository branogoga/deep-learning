#include "dl/optimizer/stochastic_gradient_descent.hpp"

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::optimizer {
namespace {

TEST(StochasticGradientDescent, StepMovesEveryElementAgainstItsGradient) {
    neural_network::Parameter weight{Tensor({2, 2}, {1.0F, -1.0F, 0.5F, 0.0F})};
    weight.gradient = Tensor({2, 2}, {2.0F, -4.0F, 0.0F, 1.0F});
    neural_network::Parameter bias{Tensor({1}, {3.0F})};
    bias.gradient = Tensor({1}, {10.0F});
    const std::array<neural_network::ParameterReference, 2> parameters{weight, bias};

    const StochasticGradientDescent stochastic_gradient_descent{0.1F};
    stochastic_gradient_descent.step(parameters);

    EXPECT_FLOAT_EQ(weight.value[0], 0.8F);  // 1   - 0.1 * 2
    EXPECT_FLOAT_EQ(weight.value[1], -0.6F); // -1  - 0.1 * -4
    EXPECT_FLOAT_EQ(weight.value[2], 0.5F);  // zero gradient: unchanged
    EXPECT_FLOAT_EQ(weight.value[3], -0.1F); // 0   - 0.1 * 1
    EXPECT_FLOAT_EQ(bias.value[0], 2.0F);    // 3   - 0.1 * 10
    EXPECT_FLOAT_EQ(weight.gradient[0], 2.0F) << "step must not touch gradients";
}

TEST(StochasticGradientDescent, RejectsNonPositiveLearningRate) {
    EXPECT_THROW(StochasticGradientDescent{0.0F}, std::invalid_argument);
    EXPECT_THROW(StochasticGradientDescent{-0.1F}, std::invalid_argument);
}

} // namespace
} // namespace dl::optimizer
