#include "dl/optimizer/stochastic_gradient_descent.hpp"

#include <cassert>
#include <stdexcept>
#include <utility>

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
        const auto values = parameter.value.data();
        const auto gradients = std::as_const(parameter.gradient).data();
        assert(values.size() == gradients.size() && "gradient must have the shape of the value");
        for (Index i = 0; i < values.size(); ++i) {
            values[i] -= learning_rate_ * gradients[i];
        }
    }
}

} // namespace dl::optimizer
