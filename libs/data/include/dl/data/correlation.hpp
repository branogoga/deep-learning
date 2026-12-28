#pragma once

#include <vector>

#include "dl/tensor/eigen_decomposition.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// How the features (columns) of a [samples, features] matrix depend on each other.

/// Pearson correlation of every pair of columns, [features, features]:
///     r_ab = sum_i (x_ia - mean_a)(x_ib - mean_b) / (n sd_a sd_b),
/// from -1 (one falls exactly as the other rises along a line) through 0 (no linear relation) to
/// +1. Computed in double precision. Throws std::invalid_argument for fewer than two samples or a
/// column that never changes (its correlation is undefined).
[[nodiscard]] Tensor correlation_matrix(const Tensor& inputs);

/// Spearman correlation: the Pearson correlation of the ranks (1st, 2nd, ... smallest; tied
/// values share their average rank). +1 for any relation that only ever rises, straight or not:
/// area = pi r^2 has Spearman 1 against r, Pearson less.
[[nodiscard]] Tensor rank_correlation_matrix(const Tensor& inputs);

/// For every feature, the R^2 of the best linear prediction of it from all the other features:
/// 0 if they say nothing about it, 1 if it is an exact combination of them. From the correlation
/// matrix R alone: R^2_j = 1 - 1 / (R^-1)_jj, where (R^-1)_jj, the variance inflation factor,
/// is sum over k of v_kj^2 / lambda_k (the eigen decomposition of R). A tiny eigenvalue makes it
/// huge: that direction is an almost exact linear relation between the features.
[[nodiscard]] std::vector<double> r_squared_from_others(const Tensor& correlation);
[[nodiscard]] std::vector<double> r_squared_from_others(const EigenDecomposition& correlation);

} // namespace dl::data
