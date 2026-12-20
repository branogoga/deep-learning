#pragma once

#include <array>

#include "dl/core/types.hpp"
#include "dl/neural-network/parameter.hpp"

namespace dl::neural_network {

/// Stage 1: a single neuron with one input, one output and no activation.
///
///     y = w * x + b
///
/// Backpropagation by hand (chain rule), given g = dL/dy:
///     dL/dw = g * x
///     dL/db = g
///     dL/dx = g * w
class Neuron {
public:
    explicit Neuron(Scalar weight = Scalar{0}, Scalar bias = Scalar{0});

    [[nodiscard]] Scalar forward(Scalar x) const noexcept;

    /// Accumulates dL/dw and dL/db (call zero_gradient() between steps) and returns dL/dx.
    Scalar backward(Scalar x, Scalar output_gradient) noexcept;

    void zero_gradient() noexcept;

    [[nodiscard]] std::array<ParameterReference, 2> parameters() noexcept {
        return {weight_, bias_};
    }

    [[nodiscard]] Parameter& weight() noexcept { return weight_; }
    [[nodiscard]] const Parameter& weight() const noexcept { return weight_; }
    [[nodiscard]] Parameter& bias() noexcept { return bias_; }
    [[nodiscard]] const Parameter& bias() const noexcept { return bias_; }

private:
    Parameter weight_;
    Parameter bias_;
};

} // namespace dl::neural_network
