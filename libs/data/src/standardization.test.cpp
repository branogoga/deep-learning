#include "dl/data/standardization.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(Standardization, FitsMeanAndStandardDeviationPerColumn) {
    // Column 0: 1, 2, 3, 4  -> mean 2.5, population standard deviation sqrt(1.25)
    // Column 1: 100 each    -> constant, standard deviation replaced by 1
    const Tensor inputs({4, 2}, {1.0F, 100.0F, 2.0F, 100.0F, 3.0F, 100.0F, 4.0F, 100.0F});

    const Standardization standardization = fit_standardization(inputs);

    EXPECT_FLOAT_EQ(standardization.mean[0], 2.5F);
    EXPECT_FLOAT_EQ(standardization.mean[1], 100.0F);
    EXPECT_FLOAT_EQ(standardization.standard_deviation[0], std::sqrt(1.25F));
    EXPECT_FLOAT_EQ(standardization.standard_deviation[1], 1.0F);
}

TEST(Standardization, StandardizedColumnsHaveZeroMeanAndUnitDeviation) {
    const Tensor inputs(
        {5, 2}, {1000.0F, -3.0F, 1002.0F, 5.0F, 1004.0F, 1.0F, 1006.0F, 0.0F, 1008.0F, 2.0F});
    const Tensor standardized = standardize(inputs, fit_standardization(inputs));
    const Standardization again = fit_standardization(standardized);

    for (Index feature = 0; feature < 2; ++feature) {
        EXPECT_NEAR(again.mean[feature], 0.0F, 1e-6);
        EXPECT_NEAR(again.standard_deviation[feature], 1.0F, 1e-5);
    }
}

// A large offset is exactly where a naive sum-of-squares formula loses all precision in float.
TEST(Standardization, StaysAccurateWithLargeOffset) {
    const Tensor inputs({4, 1}, {10000.0F, 10001.0F, 10002.0F, 10003.0F});
    const Standardization standardization = fit_standardization(inputs);
    EXPECT_FLOAT_EQ(standardization.mean[0], 10001.5F);
    EXPECT_FLOAT_EQ(standardization.standard_deviation[0], std::sqrt(1.25F));
}

TEST(Standardization, RejectsBadShapes) {
    EXPECT_THROW((void)fit_standardization(Tensor({3})), std::invalid_argument);
    EXPECT_THROW((void)fit_standardization(Tensor({0, 2})), std::invalid_argument);
    const Standardization two_features = fit_standardization(Tensor({2, 2}, 1.0F));
    EXPECT_THROW((void)standardize(Tensor({2, 3}), two_features), std::invalid_argument);
}

} // namespace
} // namespace dl::data
