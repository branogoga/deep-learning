#pragma once

#include <span>
#include <string>

#include "dl/core/types.hpp"
#include "dl/neural-network/parameter.hpp"
#include "dl/optimizer/optimizer.hpp"

namespace dl::optimizer {

/// Plain stochastic gradient descent:  value -= learning_rate * gradient
class StochasticGradientDescent final : public Optimizer {
public:
    /// Throws std::invalid_argument unless learning_rate > 0.
    explicit StochasticGradientDescent(Scalar learning_rate);

    void step(std::span<const neural_network::ParameterReference> parameters) noexcept override;
    [[nodiscard]] std::string name() const override { return "gradient descent"; }
    [[nodiscard]] Scalar learning_rate() const noexcept override { return learning_rate_; }

private:
    Scalar learning_rate_;
};

} // namespace dl::optimizer
