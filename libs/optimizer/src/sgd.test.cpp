#include "dl/optimizer/sgd.hpp"

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::optimizer {
namespace {

TEST(Sgd, StepMovesAgainstGradient) {
    neural_network::Parameter a{1.0F, 2.0F};
    neural_network::Parameter b{-1.0F, -4.0F};
    const std::array<neural_network::Parameter*, 2> parameters{&a, &b};

    const Sgd sgd{0.1F};
    sgd.step(parameters);

    EXPECT_FLOAT_EQ(a.value, 0.8F);
    EXPECT_FLOAT_EQ(b.value, -0.6F);
    EXPECT_FLOAT_EQ(a.gradient, 2.0F) << "step must not touch gradients";
}

TEST(Sgd, RejectsNonPositiveLearningRate) {
    EXPECT_THROW(Sgd{0.0F}, std::invalid_argument);
    EXPECT_THROW(Sgd{-0.1F}, std::invalid_argument);
}

} // namespace
} // namespace dl::optimizer
