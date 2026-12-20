#include "dl/optimizer/stochastic_gradient_descent.hpp"

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::optimizer {
namespace {

TEST(StochasticGradientDescent, StepMovesAgainstGradient) {
    neural_network::Parameter a{1.0F, 2.0F};
    neural_network::Parameter b{-1.0F, -4.0F};
    const std::array<neural_network::ParameterReference, 2> parameters{a, b};

    const StochasticGradientDescent stochastic_gradient_descent{0.1F};
    stochastic_gradient_descent.step(parameters);

    EXPECT_FLOAT_EQ(a.value, 0.8F);
    EXPECT_FLOAT_EQ(b.value, -0.6F);
    EXPECT_FLOAT_EQ(a.gradient, 2.0F) << "step must not touch gradients";
}

TEST(StochasticGradientDescent, RejectsNonPositiveLearningRate) {
    EXPECT_THROW(StochasticGradientDescent{0.0F}, std::invalid_argument);
    EXPECT_THROW(StochasticGradientDescent{-0.1F}, std::invalid_argument);
}

} // namespace
} // namespace dl::optimizer
