#include "dl/optimizer/stochastic_gradient_descent.hpp"

#include <stdexcept>

namespace dl::optimizer {

StochasticGradientDescent::StochasticGradientDescent(Scalar learning_rate)
    : learning_rate_(learning_rate) {
    if (!(learning_rate > Scalar{0})) {
        throw std::invalid_argument("StochasticGradientDescent: learning rate must be positive");
    }
}

void StochasticGradientDescent::step(
    std::span<const neural_network::ParameterReference> parameters) const noexcept {
    for (neural_network::Parameter& parameter : parameters) {
        parameter.value -= learning_rate_ * parameter.gradient;
    }
}

} // namespace dl::optimizer
