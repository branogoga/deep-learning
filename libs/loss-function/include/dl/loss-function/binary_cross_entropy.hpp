#pragma once

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::loss_function {

/// Binary cross-entropy of predicted probabilities p in (0, 1) against targets t in {0, 1} (or
/// anywhere in [0, 1]), averaged over all N elements:
///     L = -1/N * sum_i [ t_i * ln(p_i) + (1 - t_i) * ln(1 - p_i) ]
/// It is the negative log-likelihood of the targets when p_i is the probability of t_i = 1.
/// Probabilities are clamped to [1e-7, 1 - 1e-7], so p = 0 or 1 gives a large loss, not inf.
/// Throws std::invalid_argument if the shapes differ or are empty.
[[nodiscard]] Scalar binary_cross_entropy(const Tensor& probabilities, const Tensor& targets);

/// dL/dp_i = 1/N * (p_i - t_i) / (p_i * (1 - p_i)), with the same clamping.
[[nodiscard]] Tensor binary_cross_entropy_gradient(const Tensor& probabilities,
                                                   const Tensor& targets);

/// The same loss computed from the logits z (p = sigmoid(z)) without ever forming p:
///     per element:  max(z, 0) - z * t + ln(1 + e^-|z|)
/// This never takes the logarithm of 0 and never overflows, however large |z| gets.
[[nodiscard]] Scalar binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets);

/// dL/dz_i = 1/N * (sigmoid(z_i) - t_i): the sigmoid's derivative p * (1 - p) cancels the
/// denominator of binary_cross_entropy_gradient().
[[nodiscard]] Tensor binary_cross_entropy_with_logits_gradient(const Tensor& logits,
                                                               const Tensor& targets);

} // namespace dl::loss_function
