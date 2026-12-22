#include "dl/models/least_squares.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/dense_regression.hpp"

namespace dl::models {
namespace {

TEST(LeastSquares, RecoversNoiselessPlanesExactly) {
    RandomNumberGenerator random_number_generator{21};
    const data::LinearSpecification specification{
        .weight = Tensor({2, 3}, {1.0F, 2.0F, 3.0F, -1.0F, 0.0F, 0.5F}),
        .bias = Tensor({2}, {0.5F, -2.0F})};
    const data::Dataset dataset = data::make_linear(50, specification, random_number_generator);

    const neural_network::Dense layer = fit_least_squares(dataset);

    for (Index i = 0; i < specification.weight.size(); ++i) {
        EXPECT_NEAR(layer.weight().value[i], specification.weight[i], 1e-5);
    }
    EXPECT_NEAR(layer.bias().value[0], 0.5F, 1e-5);
    EXPECT_NEAR(layer.bias().value[1], -2.0F, 1e-5);
}

TEST(LeastSquares, NoFeaturesGivesTheMeanAsBias) {
    const data::Dataset dataset{.inputs = Tensor({4, 0}),
                                .targets = Tensor({4, 1}, {2.0F, 4.0F, 9.0F, 5.0F})};
    const neural_network::Dense layer = fit_least_squares(dataset);
    EXPECT_EQ(layer.inputs(), 0U);
    EXPECT_FLOAT_EQ(layer.bias().value[0], 5.0F);
}

// Gradient descent on the same objective must arrive at the same point, with and without L2.
TEST(LeastSquares, MatchesGradientDescentOnTheSameObjective) {
    RandomNumberGenerator random_number_generator{22};
    const data::Dataset dataset = data::make_linear(80,
                                                    {.weight = Tensor({1, 3}, {2.0F, -1.0F, 0.5F}),
                                                     .bias = Tensor({1}, {1.0F}),
                                                     .noise_standard_deviation = 0.2F},
                                                    random_number_generator);

    for (const Scalar l2 : {0.0F, 0.05F, 0.5F}) {
        const neural_network::Dense exact = fit_least_squares(dataset, l2);
        neural_network::Dense trained(3, 1);
        (void)train_dense_regression(
            trained, dataset, {.epochs = 3000, .learning_rate = 0.3F, .l2_regularization = l2});
        for (Index i = 0; i < 3; ++i) {
            EXPECT_NEAR(trained.weight().value[i], exact.weight().value[i], 1e-4)
                << "l2 = " << l2 << ", weight " << i;
        }
        EXPECT_NEAR(trained.bias().value[0], exact.bias().value[0], 1e-4) << "l2 = " << l2;
    }
}

TEST(LeastSquares, RegularizationShrinksWeightsButNotTheBias) {
    // Constant targets far from zero and a feature that only fits noise.
    RandomNumberGenerator random_number_generator{23};
    const data::Dataset dataset = data::make_linear(30,
                                                    {.weight = Tensor({1, 1}, {0.0F}),
                                                     .bias = Tensor({1}, {10.0F}),
                                                     .noise_standard_deviation = 0.5F},
                                                    random_number_generator);

    const neural_network::Dense plain = fit_least_squares(dataset);
    const neural_network::Dense strong = fit_least_squares(dataset, 100.0F);

    EXPECT_LT(std::abs(strong.weight().value[0]), 0.1F * std::abs(plain.weight().value[0]));
    EXPECT_NEAR(strong.bias().value[0], 10.0F, 0.3F) << "the bias is not pulled towards 0";
}

TEST(LeastSquares, RejectsSingularAndInvalidProblems) {
    // Two identical features: infinitely many solutions without regularization.
    const data::Dataset duplicated{.inputs = Tensor({3, 2}, {1, 1, 2, 2, 3, 3}),
                                   .targets = Tensor({3, 1}, {1, 2, 3})};
    EXPECT_THROW((void)fit_least_squares(duplicated), std::runtime_error);
    EXPECT_NO_THROW((void)fit_least_squares(duplicated, 0.01F)) << "L2 makes it solvable";

    EXPECT_THROW((void)fit_least_squares(data::Dataset{}), std::invalid_argument);
    EXPECT_THROW((void)fit_least_squares(duplicated, -1.0F), std::invalid_argument);
}

} // namespace
} // namespace dl::models
