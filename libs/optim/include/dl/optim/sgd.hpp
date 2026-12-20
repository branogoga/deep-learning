#pragma once

#include <span>

#include "dl/core/types.hpp"
#include "dl/nn/parameter.hpp"

namespace dl::optim {

/// Plain stochastic gradient descent:  value -= learning_rate * grad
class Sgd {
public:
    /// Throws std::invalid_argument unless learning_rate > 0.
    explicit Sgd(Scalar learning_rate);

    void step(std::span<nn::Parameter* const> params) const noexcept;

    [[nodiscard]] Scalar learning_rate() const noexcept { return learning_rate_; }

private:
    Scalar learning_rate_;
};

} // namespace dl::optim
