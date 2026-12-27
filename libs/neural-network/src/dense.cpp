#include "dl/neural-network/dense.hpp"

#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>

namespace dl::neural_network {

Dense::Dense(Index inputs, Index outputs) : Dense(Tensor({outputs, inputs}), Tensor({outputs})) {}

Dense::Dense(Tensor weight, Tensor bias) : weight_{std::move(weight)}, bias_{std::move(bias)} {
    const Tensor::Shape& weight_shape = weight_.value.shape();
    if (weight_shape.size() != 2 || weight_shape[0] == 0) {
        throw std::invalid_argument(std::format(
            "Dense: weight must be an [outputs, inputs] matrix with outputs > 0, got {}",
            to_string(weight_shape)));
    }
    if (bias_.value.shape() != Tensor::Shape{weight_shape[0]}) {
        throw std::invalid_argument(
            std::format("Dense: bias must be [{}] to match weight {}, got {}", weight_shape[0],
                        to_string(weight_shape), to_string(bias_.value.shape())));
    }
}

Dense Dense::random(Index inputs, Index outputs, RandomNumberGenerator& random_number_generator) {
    Dense layer(inputs, outputs);
    if (inputs == 0) {
        return layer;
    }
    const Scalar limit = Scalar{1} / std::sqrt(static_cast<Scalar>(inputs));
    for (Scalar& weight : layer.weight_.value.data()) {
        weight = random_number_generator.uniform(-limit, limit);
    }
    return layer;
}

void Dense::require_batch(const Tensor::Shape& shape, Index columns, const char* name) const {
    if (shape.size() != 2 || shape[1] != columns) {
        throw std::invalid_argument(
            std::format("Dense: {} must be [batch, {}], got {}", name, columns, to_string(shape)));
    }
}

void Dense::require_gradient(Index batch, const Tensor& output_gradient) const {
    require_batch(output_gradient.shape(), outputs(), "output gradient");
    if (output_gradient.dim(0) != batch) {
        throw std::invalid_argument(
            std::format("Dense: batch size mismatch (inputs {}, output gradient {})", batch,
                        output_gradient.dim(0)));
    }
}

Tensor Dense::add_bias(Tensor outputs) const {
    // + b: the same bias row is added to every sample (row).
    for (Index sample = 0; sample < outputs.dim(0); ++sample) {
        for (Index output = 0; output < outputs.dim(1); ++output) {
            outputs(sample, output) += bias_.value[output];
        }
    }
    return outputs;
}

void Dense::accumulate_bias_gradient(const Tensor& output_gradient) {
    // dL/db_j = sum over samples of g_ij  ->  column sums of G
    for (Index sample = 0; sample < output_gradient.dim(0); ++sample) {
        for (Index output = 0; output < output_gradient.dim(1); ++output) {
            bias_.gradient[output] += output_gradient(sample, output);
        }
    }
}

Tensor Dense::forward(const Tensor& inputs) const {
    require_batch(inputs.shape(), this->inputs(), "inputs");
    // Y = X * W^T: row i of Y holds every neuron's weighted sum for sample i.
    return add_bias(matmul(inputs, transpose(weight_.value)));
}

Tensor Dense::forward(const SparseMatrix& inputs) const {
    require_batch(inputs.shape(), this->inputs(), "inputs");
    // The same X * W^T, adding up only the inputs that are not 0.
    return add_bias(matmul(inputs, transpose(weight_.value)));
}

void Dense::accumulate_gradients(const Tensor& inputs, const Tensor& output_gradient) {
    require_batch(inputs.shape(), this->inputs(), "inputs");
    require_gradient(inputs.dim(0), output_gradient);
    // dL/dw_jk = sum over samples of g_ij * x_ik  ->  G^T * X
    weight_.gradient += matmul(transpose(output_gradient), inputs);
    accumulate_bias_gradient(output_gradient);
}

void Dense::accumulate_gradients(const SparseMatrix& inputs, const Tensor& output_gradient) {
    require_batch(inputs.shape(), this->inputs(), "inputs");
    require_gradient(inputs.rows(), output_gradient);
    // G^T * X again; only the weights of inputs that are not 0 in some sample get a gradient.
    weight_.gradient += matmul(transpose(output_gradient), inputs);
    accumulate_bias_gradient(output_gradient);
}

Tensor Dense::backward(const Tensor& inputs, const Tensor& output_gradient) {
    accumulate_gradients(inputs, output_gradient);
    // dL/dx_ik = sum over neurons of g_ij * w_jk  ->  G * W
    return matmul(output_gradient, weight_.value);
}

void Dense::zero_gradient() noexcept {
    weight_.zero_gradient();
    bias_.zero_gradient();
}

} // namespace dl::neural_network
