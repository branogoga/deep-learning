#include "dl/tensor/eigen_decomposition.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl {
namespace {

TEST(EigenDecomposition, TwoCorrelatedFeatures) {
    // The correlation matrix of two features with correlation r: eigenvalues 1 + r and 1 - r,
    // eigenvectors (1, 1)/sqrt(2) ("both larger") and (1, -1)/sqrt(2) ("one larger than the
    // other"). With iris petal length and width, r = 0.96: 1.96 and 0.04.
    const EigenDecomposition eigen =
        symmetric_eigen_decomposition(Tensor({2, 2}, {1, 0.96F, 0.96F, 1}));
    ASSERT_EQ(eigen.values.size(), 2U);
    EXPECT_NEAR(eigen.values[0], 1.96, 1e-6);
    EXPECT_NEAR(eigen.values[1], 0.04, 1e-6);
    const double half = std::sqrt(0.5);
    EXPECT_NEAR(eigen.vectors[0][0], half, 1e-9);
    EXPECT_NEAR(eigen.vectors[0][1], half, 1e-9);
    EXPECT_NEAR(std::abs(eigen.vectors[1][0]), half, 1e-9);
    EXPECT_NEAR(eigen.vectors[1][0], -eigen.vectors[1][1], 1e-9);
}

TEST(EigenDecomposition, SatisfiesTheDefinition) {
    const Tensor matrix({4, 4}, {4, 1, -2, 2, 1, 2, 0, 1, -2, 0, 3, -2, 2, 1, -2, -1});
    const EigenDecomposition eigen = symmetric_eigen_decomposition(matrix);
    double sum = 0;
    for (Index k = 0; k < 4; ++k) {
        sum += eigen.values[k];
        if (k > 0) {
            EXPECT_GE(eigen.values[k - 1], eigen.values[k]) << "largest first";
        }
        for (Index row = 0; row < 4; ++row) {
            double product = 0; // (A v)_row
            for (Index column = 0; column < 4; ++column) {
                product += matrix(row, column) * eigen.vectors[k][column];
            }
            EXPECT_NEAR(product, eigen.values[k] * eigen.vectors[k][row], 1e-9);
        }
        for (Index other = 0; other < 4; ++other) {
            double dot = 0;
            for (Index i = 0; i < 4; ++i) {
                dot += eigen.vectors[k][i] * eigen.vectors[other][i];
            }
            EXPECT_NEAR(dot, k == other ? 1.0 : 0.0, 1e-9) << "unit and perpendicular";
        }
    }
    EXPECT_NEAR(sum, 4 + 2 + 3 - 1, 1e-9); // the eigenvalues add up to the trace
}

TEST(EigenDecomposition, DiagonalAndSingularMatrices) {
    const EigenDecomposition diagonal =
        symmetric_eigen_decomposition(Tensor({3, 3}, {2, 0, 0, 0, 5, 0, 0, 0, 1}));
    EXPECT_EQ(diagonal.values, (std::vector<double>{5, 2, 1}));
    // Rank 1: every row is a multiple of (1, 2, 3), so two eigenvalues are 0.
    const EigenDecomposition singular =
        symmetric_eigen_decomposition(Tensor({3, 3}, {1, 2, 3, 2, 4, 6, 3, 6, 9}));
    EXPECT_NEAR(singular.values[0], 14, 1e-9);
    EXPECT_NEAR(singular.values[1], 0, 1e-9);
    EXPECT_NEAR(singular.values[2], 0, 1e-9);
}

TEST(EigenDecomposition, RejectsNonSymmetricMatrices) {
    EXPECT_THROW((void)symmetric_eigen_decomposition(Tensor({2, 3})), std::invalid_argument);
    EXPECT_THROW((void)symmetric_eigen_decomposition(Tensor({2, 2}, {1, 2, 3, 4})),
                 std::invalid_argument);
}

} // namespace
} // namespace dl
