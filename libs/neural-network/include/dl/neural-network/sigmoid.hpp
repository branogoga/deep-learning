#pragma once

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::neural_network {

/// The logistic sigmoid  sigma(z) = 1 / (1 + e^-z): squashes any number into (0, 1).
/// sigma(0) = 0.5, sigma(-z) = 1 - sigma(z), and its derivative is sigma(z) * (1 - sigma(z)).
/// Computed so that e^z never overflows: for z < 0 it uses e^z / (1 + e^z).
[[nodiscard]] Scalar sigmoid(Scalar z) noexcept;

/// Derivative of the sigmoid at z:  sigma'(z) = sigma(z) * (1 - sigma(z)), at most 1/4 (at z = 0).
[[nodiscard]] Scalar sigmoid_derivative(Scalar z) noexcept;

/// An activation layer that applies the sigmoid to every element. It has no parameters.
///
///     forward:   P = sigma(Z)                      (any shape, elementwise)
///     backward:  dL/dZ = dL/dP * P * (1 - P)       (from the outputs P, no need to keep Z)
class Sigmoid {
public:
    [[nodiscard]] Tensor forward(const Tensor& inputs) const;

    /// `outputs` must be what forward() returned. Throws std::invalid_argument if the shapes of
    /// `outputs` and `output_gradient` differ.
    [[nodiscard]] Tensor backward(const Tensor& outputs, const Tensor& output_gradient) const;
};

} // namespace dl::neural_network
