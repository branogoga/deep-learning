#include "dl/data/correlation.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(Correlation, LinesGivePlusOrMinusOneAndBalancedPatternsZero) {
    // Columns: x, 2x + 1, -x, and a pattern that is uncorrelated with x.
    const Tensor inputs({4, 4}, {1, 3, -1, 1,  //
                                 2, 5, -2, -1, //
                                 3, 7, -3, -1, //
                                 4, 9, -4, 1});
    const Tensor correlation = correlation_matrix(inputs);
    EXPECT_FLOAT_EQ(correlation(0, 0), 1);
    EXPECT_FLOAT_EQ(correlation(0, 1), 1);
    EXPECT_FLOAT_EQ(correlation(0, 2), -1);
    EXPECT_NEAR(correlation(0, 3), 0, 1e-7);
    EXPECT_EQ(correlation(3, 0), correlation(0, 3)) << "symmetric";
}

TEST(Correlation, RanksSeeAnyRisingRelation) {
    // y = x^3 rises everywhere but not along a line; y = x^2 on a symmetric range neither rises
    // nor falls, so both correlations miss it although y is fixed by x.
    Tensor inputs({7, 3});
    for (Index i = 0; i < 7; ++i) {
        const auto x = static_cast<Scalar>(i) - 3;
        inputs(i, 0) = x;
        inputs(i, 1) = x * x * x;
        inputs(i, 2) = x * x;
    }
    const Tensor pearson = correlation_matrix(inputs);
    const Tensor spearman = rank_correlation_matrix(inputs);
    EXPECT_LT(pearson(0, 1), 0.95F);
    EXPECT_FLOAT_EQ(spearman(0, 1), 1);
    EXPECT_NEAR(pearson(0, 2), 0, 1e-7);
    EXPECT_NEAR(spearman(0, 2), 0, 1e-7);
}

TEST(Correlation, TiedValuesShareTheirRank) {
    // Ranks of (1, 2, 2, 3) are (0, 1.5, 1.5, 3); against (0, 1, 2, 3) that is r = 0.9487.
    const Tensor inputs({4, 2}, {1, 0, 2, 1, 2, 2, 3, 3});
    EXPECT_NEAR(rank_correlation_matrix(inputs)(0, 1), 3 / std::sqrt(10.0), 1e-6);
}

TEST(Correlation, RSquaredFromTheCorrelationMatrix) {
    // Worked example: features x and y uncorrelated, z correlated a with x and b with y. Then
    // z's best linear prediction from x and y explains R^2 = a^2 + b^2, and x's from y and z
    // explains a^2 / (1 - b^2).
    const Scalar a = 0.6F;
    const Scalar b = 0.5F;
    const Tensor correlation({3, 3}, {1, 0, a, 0, 1, b, a, b, 1});
    const std::vector<double> r_squared = r_squared_from_others(correlation);
    EXPECT_NEAR(r_squared[2], 0.36 + 0.25, 1e-6);
    EXPECT_NEAR(r_squared[0], 0.36 / 0.75, 1e-6);
    EXPECT_NEAR(r_squared[1], 0.25 / 0.64, 1e-6);
    // Two features: R^2 is just r^2.
    EXPECT_NEAR(r_squared_from_others(Tensor({2, 2}, {1, 0.9F, 0.9F, 1}))[0], 0.81, 1e-6);
}

TEST(Correlation, ExactCombinationsHaveRSquaredOne) {
    // Column 2 = column 0 + column 1.
    const Tensor inputs({5, 3}, {1, 0, 1, 2, 1, 3, 0, 3, 3, 4, 1, 5, 2, 2, 4});
    const std::vector<double> r_squared = r_squared_from_others(correlation_matrix(inputs));
    for (const double value : r_squared) {
        EXPECT_NEAR(value, 1.0, 1e-6);
    }
}

TEST(Correlation, RejectsConstantColumnsAndTooFewSamples) {
    EXPECT_THROW((void)correlation_matrix(Tensor({3, 2}, {1, 5, 2, 5, 3, 5})),
                 std::invalid_argument);
    EXPECT_THROW((void)correlation_matrix(Tensor({1, 2}, {1, 2})), std::invalid_argument);
}

} // namespace
} // namespace dl::data
