#include "dl/loss-function/binary_cross_entropy.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/testing/gradient_check.hpp"

namespace dl::loss_function {
namespace {

Scalar sigmoid(Scalar z) {
    return 1.0F / (1.0F + std::exp(-z));
}

TEST(BinaryCrossEntropy, KnownValues) {
    // A coin flip (p = 0.5) costs ln 2 whatever the target.
    EXPECT_NEAR(binary_cross_entropy(Tensor({2, 1}, {0.5F, 0.5F}), Tensor({2, 1}, {0.0F, 1.0F})),
                std::numbers::ln2, 1e-6);
    // p = 0.9 for a 1 costs -ln 0.9; p = 0.2 for a 0 costs -ln 0.8.
    EXPECT_NEAR(binary_cross_entropy(Tensor({2, 1}, {0.9F, 0.2F}), Tensor({2, 1}, {1.0F, 0.0F})),
                -(std::log(0.9) + std::log(0.8)) / 2, 1e-6);
}

TEST(BinaryCrossEntropy, ConfidentMistakesAreExpensiveButFinite) {
    const Scalar wrong =
        binary_cross_entropy(Tensor({1, 1}, {0.0F}), Tensor({1, 1}, {1.0F})); // p = 0 for a 1
    EXPECT_TRUE(std::isfinite(wrong));
    EXPECT_NEAR(wrong, -std::log(1e-7), 1e-3); // clamped at 1e-7: about 16.1
    EXPECT_NEAR(binary_cross_entropy(Tensor({1, 1}, {1.0F}), Tensor({1, 1}, {1.0F})), 0.0F, 1e-6);
}

TEST(BinaryCrossEntropy, GradientMatchesNumericalEstimate) {
    Tensor probabilities({4, 1}, {0.1F, 0.4F, 0.7F, 0.95F});
    const Tensor targets({4, 1}, {0.0F, 1.0F, 1.0F, 0.0F});
    const Tensor gradient = binary_cross_entropy_gradient(probabilities, targets);
    for (Index i = 0; i < probabilities.size(); ++i) {
        EXPECT_NEAR(gradient[i],
                    testing::numerical_gradient(
                        [&] { return binary_cross_entropy(probabilities, targets); },
                        probabilities[i], 1e-3F),
                    2e-2)
            << "element " << i;
    }
}

TEST(BinaryCrossEntropy, WithLogitsEqualsLossOfSigmoid) {
    const Tensor logits({5, 1}, {-3.0F, -0.5F, 0.0F, 1.2F, 4.0F});
    const Tensor targets({5, 1}, {0.0F, 1.0F, 1.0F, 0.0F, 1.0F});
    Tensor probabilities = logits;
    for (Scalar& value : probabilities.data()) {
        value = sigmoid(value);
    }
    EXPECT_NEAR(binary_cross_entropy_with_logits(logits, targets),
                binary_cross_entropy(probabilities, targets), 1e-6);
}

TEST(BinaryCrossEntropy, WithLogitsGradientIsProbabilityMinusTarget) {
    Tensor logits({3, 1}, {-2.0F, 0.0F, 3.0F});
    const Tensor targets({3, 1}, {1.0F, 0.0F, 1.0F});
    const Tensor gradient = binary_cross_entropy_with_logits_gradient(logits, targets);
    for (Index i = 0; i < logits.size(); ++i) {
        EXPECT_NEAR(gradient[i], (sigmoid(logits[i]) - targets[i]) / 3.0F, 1e-7);
        EXPECT_NEAR(gradient[i],
                    testing::numerical_gradient(
                        [&] { return binary_cross_entropy_with_logits(logits, targets); },
                        logits[i], 1e-3F),
                    1e-4)
            << "element " << i;
    }
}

TEST(BinaryCrossEntropy, WithLogitsStaysFiniteForHugeLogits) {
    // sigmoid(-200) rounds to 0 in float, so the probability form would hit the clamp; the logit
    // form gets the exact answer: the loss of a wrong z = -200 is 200.
    const Tensor logits({2, 1}, {-200.0F, 200.0F});
    const Tensor targets({2, 1}, {1.0F, 1.0F});
    EXPECT_NEAR(binary_cross_entropy_with_logits(logits, targets), 100.0F, 1e-3);
    const Tensor gradient = binary_cross_entropy_with_logits_gradient(logits, targets);
    EXPECT_NEAR(gradient[0], -0.5F, 1e-7);
    EXPECT_NEAR(gradient[1], 0.0F, 1e-7);
}

TEST(BinaryCrossEntropy, RejectsMismatchedShapes) {
    EXPECT_THROW((void)binary_cross_entropy(Tensor({2, 1}), Tensor({1, 2})), std::invalid_argument);
    EXPECT_THROW((void)binary_cross_entropy_with_logits(Tensor(), Tensor()), std::invalid_argument);
}

} // namespace
} // namespace dl::loss_function
