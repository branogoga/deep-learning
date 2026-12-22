#include "dl/data/polynomial_features.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(PolynomialFeatures, BasisValuesMatchClosedForms) {
    const double u = 0.5;
    const std::vector<double> power = basis_values(PolynomialBasis::power, 4, u);
    EXPECT_DOUBLE_EQ(power[3], 0.125);
    EXPECT_DOUBLE_EQ(power[4], 0.0625);

    const std::vector<double> legendre = basis_values(PolynomialBasis::legendre, 4, u);
    EXPECT_DOUBLE_EQ(legendre[0], 1.0);
    EXPECT_DOUBLE_EQ(legendre[1], u);
    EXPECT_DOUBLE_EQ(legendre[2], (3 * u * u - 1) / 2);
    EXPECT_DOUBLE_EQ(legendre[3], (5 * u * u * u - 3 * u) / 2);
    EXPECT_DOUBLE_EQ(legendre[4], (35 * std::pow(u, 4) - 30 * u * u + 3) / 8);

    const std::vector<double> chebyshev = basis_values(PolynomialBasis::chebyshev, 4, u);
    EXPECT_DOUBLE_EQ(chebyshev[2], 2 * u * u - 1);
    EXPECT_DOUBLE_EQ(chebyshev[3], 4 * u * u * u - 3 * u);
    EXPECT_DOUBLE_EQ(chebyshev[4], 8 * std::pow(u, 4) - 8 * u * u + 1);
}

TEST(PolynomialFeatures, ChebyshevIsCosineOfMultipleAngle) {
    for (const double angle : {0.1, 0.7, 1.3, 2.9}) {
        const std::vector<double> values =
            basis_values(PolynomialBasis::chebyshev, 9, std::cos(angle));
        for (Index n = 0; n <= 9; ++n) {
            EXPECT_NEAR(values[n], std::cos(static_cast<double>(n) * angle), 1e-12)
                << "n = " << n << ", angle = " << angle;
        }
    }
}

// Integrate P_m * P_n over [-1, 1] with a fine midpoint rule: 0 for m != n, 2 / (2n + 1) for m = n.
TEST(PolynomialFeatures, LegendreIsOrthogonalWithWeightOne) {
    constexpr int steps = 20000;
    constexpr Index degree = 6;
    std::vector<std::vector<double>> integral(degree + 1, std::vector<double>(degree + 1, 0.0));
    for (int step = 0; step < steps; ++step) {
        const double u = -1.0 + (step + 0.5) * 2.0 / steps;
        const std::vector<double> values = basis_values(PolynomialBasis::legendre, degree, u);
        for (Index m = 0; m <= degree; ++m) {
            for (Index n = 0; n <= degree; ++n) {
                integral[m][n] += values[m] * values[n] * 2.0 / steps;
            }
        }
    }
    for (Index m = 0; m <= degree; ++m) {
        for (Index n = 0; n <= degree; ++n) {
            const double expected = m == n ? 2.0 / (2.0 * static_cast<double>(n) + 1.0) : 0.0;
            EXPECT_NEAR(integral[m][n], expected, 1e-6) << "m = " << m << ", n = " << n;
        }
    }
}

// At the K Chebyshev nodes cos((2k - 1) pi / 2K), the sums of T_m * T_n vanish exactly for
// m != n < K: the discrete version of orthogonality with weight 1 / sqrt(1 - u^2).
TEST(PolynomialFeatures, ChebyshevIsOrthogonalAtChebyshevNodes) {
    constexpr int nodes = 12;
    constexpr Index degree = 8;
    for (Index m = 0; m <= degree; ++m) {
        for (Index n = 0; n <= degree; ++n) {
            double sum = 0;
            for (int k = 1; k <= nodes; ++k) {
                const double u = std::cos((2.0 * k - 1.0) * std::numbers::pi / (2.0 * nodes));
                const std::vector<double> values =
                    basis_values(PolynomialBasis::chebyshev, degree, u);
                sum += values[m] * values[n];
            }
            const double expected = m != n ? 0.0 : m == 0 ? nodes : nodes / 2.0;
            EXPECT_NEAR(sum, expected, 1e-9) << "m = " << m << ", n = " << n;
        }
    }
}

TEST(PolynomialFeatures, ExpandMapsInputsToMinusOneOne) {
    // x in [0, 1] -> u = 2x - 1
    const PolynomialFeatures features{
        .basis = PolynomialBasis::power, .degree = 3, .input_min = 0, .input_max = 1};
    const Tensor expanded = features.expand(Tensor({3, 1}, {0.0F, 0.5F, 1.0F}));

    ASSERT_EQ(expanded.shape(), (Tensor::Shape{3, 3}));
    EXPECT_FLOAT_EQ(expanded(0, 0), -1.0F); // u
    EXPECT_FLOAT_EQ(expanded(0, 1), 1.0F);  // u^2
    EXPECT_FLOAT_EQ(expanded(0, 2), -1.0F); // u^3
    EXPECT_FLOAT_EQ(expanded(1, 0), 0.0F);
    EXPECT_FLOAT_EQ(expanded(2, 2), 1.0F);
}

TEST(PolynomialFeatures, DegreeZeroHasNoFeatures) {
    const PolynomialFeatures features{.basis = PolynomialBasis::legendre, .degree = 0};
    EXPECT_EQ(features.expand(Tensor({4, 1})).shape(), (Tensor::Shape{4, 0}));
}

TEST(PolynomialFeatures, ParsesBasisNames) {
    EXPECT_EQ(parse_polynomial_basis("legendre"), PolynomialBasis::legendre);
    EXPECT_EQ(basis_name(parse_polynomial_basis("chebyshev")), "chebyshev");
    EXPECT_THROW((void)parse_polynomial_basis("hermite"), std::invalid_argument);
}

TEST(PolynomialFeatures, RejectsBadInput) {
    const PolynomialFeatures features{.degree = 2};
    EXPECT_THROW((void)features.expand(Tensor({4, 2})), std::invalid_argument);
    const PolynomialFeatures empty_range{.degree = 2, .input_min = 1, .input_max = 1};
    EXPECT_THROW((void)empty_range.expand(Tensor({4, 1})), std::invalid_argument);
}

} // namespace
} // namespace dl::data
