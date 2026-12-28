#pragma once

#include <vector>

#include "dl/tensor/tensor.hpp"

namespace dl {

/// The eigenvalues and eigenvectors of a symmetric matrix A: unit vectors v_k and numbers
/// lambda_k with A v_k = lambda_k v_k. For a symmetric matrix they are real, the vectors are
/// perpendicular to each other, and A = sum over k of lambda_k v_k v_k^T.
struct EigenDecomposition {
    std::vector<double> values;               ///< largest first
    std::vector<std::vector<double>> vectors; ///< vectors[k] belongs to values[k]; its largest
                                              ///< component (in size) is positive
};

/// By the Jacobi rotation method, in double precision: rotate one pair of axes at a time so that
/// the matrix element linking them becomes 0, and sweep over all pairs until every off-diagonal
/// element is negligible. The diagonal is then the eigenvalues, and the product of the rotations
/// holds the eigenvectors. Slow for big matrices (each sweep costs n^3) but simple, accurate and
/// always converging; fine for a correlation matrix of a few dozen features.
/// Throws std::invalid_argument unless the matrix is square and symmetric.
[[nodiscard]] EigenDecomposition symmetric_eigen_decomposition(const Tensor& matrix);

} // namespace dl
