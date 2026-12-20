#pragma once

#include <functional>

#include "dl/core/types.hpp"

namespace dl::neural_network {

/// A trainable value together with the gradient of the loss with respect to it.
///
/// Stage 1 works with scalars. When layers grow to vectors/matrices, `value` and
/// `gradient` become Tensors and optimizers keep working on the same idea.
struct Parameter {
    Scalar value{0};
    Scalar gradient{0};

    void zero_gradient() noexcept { gradient = Scalar{0}; }
};

/// Non-owning, never-null handle to a Parameter owned by a layer. Layers hand these to
/// optimizers through parameters(); unlike Parameter&, it can be stored in containers.
/// The layer must outlive every ParameterReference to its parameters.
using ParameterReference = std::reference_wrapper<Parameter>;

} // namespace dl::neural_network
