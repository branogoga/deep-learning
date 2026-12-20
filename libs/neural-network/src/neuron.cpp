#include "dl/neural-network/neuron.hpp"

namespace dl::neural_network {

Neuron::Neuron(Scalar weight, Scalar bias) : weight_{weight, 0}, bias_{bias, 0} {}

Scalar Neuron::forward(Scalar x) const noexcept {
    return weight_.value * x + bias_.value;
}

Scalar Neuron::backward(Scalar x, Scalar output_gradient) noexcept {
    weight_.gradient += output_gradient * x;
    bias_.gradient += output_gradient;
    return output_gradient * weight_.value;
}

void Neuron::zero_gradient() noexcept {
    weight_.zero_gradient();
    bias_.zero_gradient();
}

} // namespace dl::neural_network
