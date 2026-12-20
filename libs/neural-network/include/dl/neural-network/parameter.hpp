#pragma once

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

} // namespace dl::neural_network
