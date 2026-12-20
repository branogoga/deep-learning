#include "dl/neural-network/neuron.hpp"

namespace dl::neural_network {

Neuron::Neuron(Scalar weight, Scalar bias) : weight_{weight, 0}, bias_{bias, 0} {}

Scalar Neuron::forward(Scalar x) const noexcept {
    return weight_.value * x + bias_.value;
}

Scalar Neuron::backward(Scalar x, Scalar grad_output) noexcept {
    weight_.grad += grad_output * x;
    bias_.grad += grad_output;
    return grad_output * weight_.value;
}

void Neuron::zero_grad() noexcept {
    weight_.zero_grad();
    bias_.zero_grad();
}

} // namespace dl::neural_network
