#pragma once

#include <string_view>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Families of polynomials that span the same functions (all polynomials up to a degree), but
/// behave very differently as features for fitting.
enum class PolynomialBasis {
    power,     ///< 1, u, u^2, u^3, ...: simple, but nearly parallel at high degree
    legendre,  ///< P_n: orthogonal on [-1, 1] with weight 1
    chebyshev, ///< T_n(cos t) = cos(n t): orthogonal on [-1, 1] with weight 1 / sqrt(1 - u^2)
};

[[nodiscard]] std::string_view basis_name(PolynomialBasis basis);
/// "power", "legendre" or "chebyshev". Throws std::invalid_argument otherwise.
[[nodiscard]] PolynomialBasis parse_polynomial_basis(std::string_view name);

/// Values of the basis polynomials of degree 0 ... degree at the point u, computed with the
/// three-term recurrences:
///     power      p_{n+1} = u p_n
///     Legendre   (n + 1) P_{n+1} = (2n + 1) u P_n - n P_{n-1}
///     Chebyshev  T_{n+1} = 2u T_n - T_{n-1}
[[nodiscard]] std::vector<double> basis_values(PolynomialBasis basis, Index degree, double u);

/// Expands one input x into the polynomial features of degree 1 ... degree. Degree 0, the
/// constant, is left out because the bias of the Dense layer plays its role.
///
/// x is first mapped linearly from [input_min, input_max] to u in [-1, 1], the interval on
/// which the orthogonal families are defined (the same map for every basis, so the bases are
/// compared fairly).
struct PolynomialFeatures {
    PolynomialBasis basis{PolynomialBasis::power};
    Index degree{1};
    Scalar input_min{-1};
    Scalar input_max{1};

    /// [samples, 1] -> [samples, degree]. Throws std::invalid_argument if inputs is not a
    /// single column or input_min >= input_max.
    [[nodiscard]] Tensor expand(const Tensor& inputs) const;
};

} // namespace dl::data
