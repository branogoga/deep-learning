#include "dl/neural-network/sigmoid.hpp"

#include <cmath>
#include <format>
#include <stdexcept>

namespace dl::neural_network {

Scalar sigmoid(Scalar z) noexcept {
    if (z >= Scalar{0}) {
        return Scalar{1} / (Scalar{1} + std::exp(-z));
    }
    const Scalar exponential = std::exp(z); // in (0, 1): no overflow for very negative z
    return exponential / (Scalar{1} + exponential);
}

Scalar sigmoid_derivative(Scalar z) noexcept {
    const Scalar probability = sigmoid(z);
    return probability * (Scalar{1} - probability);
}

Tensor Sigmoid::forward(const Tensor& inputs) const {
    Tensor outputs = inputs;
    for (Scalar& value : outputs.data()) {
        value = sigmoid(value);
    }
    return outputs;
}

Tensor Sigmoid::backward(const Tensor& outputs, const Tensor& output_gradient) const {
    if (outputs.shape() != output_gradient.shape()) {
        throw std::invalid_argument(
            std::format("Sigmoid::backward: outputs {} and gradient {} differ in shape",
                        to_string(outputs.shape()), to_string(output_gradient.shape())));
    }
    Tensor input_gradient = output_gradient;
    for (Index i = 0; i < input_gradient.size(); ++i) {
        input_gradient[i] *= outputs[i] * (Scalar{1} - outputs[i]);
    }
    return input_gradient;
}

} // namespace dl::neural_network
