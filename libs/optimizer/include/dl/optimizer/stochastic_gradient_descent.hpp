#pragma once

#include <span>

#include "dl/core/types.hpp"
#include "dl/neural-network/parameter.hpp"

namespace dl::optimizer {

/// Plain stochastic gradient descent:  value -= learning_rate * gradient
class StochasticGradientDescent {
public:
    /// Throws std::invalid_argument unless learning_rate > 0.
    explicit StochasticGradientDescent(Scalar learning_rate);

    void step(std::span<const neural_network::ParameterReference> parameters) const noexcept;

    [[nodiscard]] Scalar learning_rate() const noexcept { return learning_rate_; }

private:
    Scalar learning_rate_;
};

} // namespace dl::optimizer
