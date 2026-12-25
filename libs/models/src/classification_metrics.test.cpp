#include "dl/models/classification_metrics.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

// Ten patients, four of them sick (1). The model's probabilities, highest first:
//   0.95 sick, 0.85 healthy, 0.80 sick, 0.60 sick, 0.55 healthy, 0.40 sick, 0.30 healthy, ...
const Tensor kProbabilities({10, 1},
                            {0.95F, 0.85F, 0.80F, 0.60F, 0.55F, 0.40F, 0.30F, 0.20F, 0.10F, 0.05F});
const Tensor kTargets({10, 1}, {1, 0, 1, 1, 0, 1, 0, 0, 0, 0});

TEST(ConfusionMatrix, CountsAndRatesAtThreshold) {
    // At 0.5: called sick are the first five rows: 3 sick (true positives), 2 healthy (false
    // alarms). Row 6 (0.40, sick) is missed.
    const ConfusionMatrix matrix = confusion_matrix(kProbabilities, kTargets);
    EXPECT_EQ(matrix.true_positives, 3U);
    EXPECT_EQ(matrix.false_positives, 2U);
    EXPECT_EQ(matrix.false_negatives, 1U);
    EXPECT_EQ(matrix.true_negatives, 4U);
    EXPECT_DOUBLE_EQ(matrix.accuracy(), 0.7);
    EXPECT_DOUBLE_EQ(matrix.precision(), 0.6); // 3 of the 5 called sick
    EXPECT_DOUBLE_EQ(matrix.recall(), 0.75);   // 3 of the 4 sick found
    EXPECT_DOUBLE_EQ(matrix.specificity(), 4.0 / 6.0);
    EXPECT_NEAR(matrix.f1(), 2 * 0.6 * 0.75 / 1.35, 1e-12);
}

TEST(ConfusionMatrix, LowerThresholdTradesPrecisionForRecall) {
    const ConfusionMatrix strict = confusion_matrix(kProbabilities, kTargets, 0.9F);
    const ConfusionMatrix lenient = confusion_matrix(kProbabilities, kTargets, 0.35F);
    EXPECT_DOUBLE_EQ(strict.precision(), 1.0);
    EXPECT_DOUBLE_EQ(strict.recall(), 0.25);
    EXPECT_DOUBLE_EQ(lenient.recall(), 1.0);
    EXPECT_DOUBLE_EQ(lenient.precision(), 4.0 / 6.0);
    // Nobody called sick: precision is undefined.
    EXPECT_TRUE(std::isnan(confusion_matrix(kProbabilities, kTargets, 0.99F).precision()));
}

TEST(RocCurve, StepsThroughEveryThreshold) {
    const std::vector<RocPoint> curve = roc_curve(kProbabilities, kTargets);
    ASSERT_EQ(curve.size(), 11U);
    EXPECT_DOUBLE_EQ(curve.front().false_positive_rate, 0.0);
    EXPECT_DOUBLE_EQ(curve.front().true_positive_rate, 0.0);
    EXPECT_DOUBLE_EQ(curve[1].true_positive_rate, 0.25);     // 0.95: one sick found
    EXPECT_DOUBLE_EQ(curve[2].false_positive_rate, 1.0 / 6); // 0.85: first false alarm
    EXPECT_DOUBLE_EQ(curve.back().false_positive_rate, 1.0);
    EXPECT_DOUBLE_EQ(curve.back().true_positive_rate, 1.0);
}

TEST(RocCurve, AreaCountsCorrectlyOrderedPairs) {
    // 4 sick x 6 healthy = 24 pairs. Misordered: 0.85 (healthy) above 0.80, 0.60 and 0.40 (3),
    // 0.55 (healthy) above 0.40 (1). So 20 of 24 are right.
    EXPECT_NEAR(area_under_roc(kProbabilities, kTargets), 20.0 / 24.0, 1e-12);
    // Perfect ranking and the reverse.
    const Tensor targets({4, 1}, {1, 1, 0, 0});
    EXPECT_DOUBLE_EQ(area_under_roc(Tensor({4, 1}, {0.9F, 0.8F, 0.2F, 0.1F}), targets), 1.0);
    EXPECT_DOUBLE_EQ(area_under_roc(Tensor({4, 1}, {0.1F, 0.2F, 0.8F, 0.9F}), targets), 0.0);
    // All probabilities equal: every pair is a tie, worth half.
    EXPECT_DOUBLE_EQ(area_under_roc(Tensor({4, 1}, 0.5F), targets), 0.5);
}

TEST(RocCurve, NeedsBothClasses) {
    EXPECT_THROW((void)area_under_roc(Tensor({2, 1}, {0.2F, 0.7F}), Tensor({2, 1}, 1.0F)),
                 std::invalid_argument);
    EXPECT_THROW((void)roc_curve(Tensor({2, 1}), Tensor({1, 2})), std::invalid_argument);
}

} // namespace
} // namespace dl::models
