#pragma once

#include <algorithm>
#include <functional>
#include <utility>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::neural_network {

/// A trainable tensor together with the gradient of the loss with respect to it.
///
/// `gradient` always has the same shape as `value`: one partial derivative per element.
/// A dense layer's weight is [outputs, inputs]; with one input and one output that is [1, 1].
struct Parameter {
    Tensor value;
    Tensor gradient;

    Parameter() = default;
    explicit Parameter(Tensor initial_value)
        : value(std::move(initial_value)), gradient(Tensor::zeros(value.shape())) {}

    void zero_gradient() noexcept { std::ranges::fill(gradient.data(), Scalar{0}); }
};

/// Non-owning, never-null handle to a Parameter owned by a layer. Layers hand these to
/// optimizers through parameters(); unlike Parameter&, it can be stored in containers.
/// The layer must outlive every ParameterReference to its parameters.
using ParameterReference = std::reference_wrapper<Parameter>;

} // namespace dl::neural_network
