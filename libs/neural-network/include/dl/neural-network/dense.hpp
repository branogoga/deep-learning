#pragma once

#include <array>

#include "dl/core/random_number_generator.hpp"
#include "dl/core/types.hpp"
#include "dl/neural-network/parameter.hpp"
#include "dl/tensor/input_batch.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::neural_network {

/// A fully connected (dense) layer of `outputs` neurons. Each neuron sees all
/// `inputs` and has no activation.
///
/// Row j of the weight is neuron j's weight vector (w_j1 ... w_jn), so the weight has shape
/// [outputs, inputs] and the bias [outputs]: the layout of PyTorch's Linear and ONNX's Gemm
/// with transB = 1. With one output it is a single neuron with n inputs, and with one input and
/// one output it is the simplest neuron, y = w * x + b.
///
/// A batch of samples is processed at once, one sample per row:
///     X  [batch, inputs]     Y = X * W^T + b     Y  [batch, outputs]
///
/// Backpropagation, given G = dL/dY with shape [batch, outputs]:
///     dL/dW = G^T * X              [outputs, inputs]
///     dL/db = column sums of G     [outputs]
///     dL/dX = G * W                [batch, inputs]
///
/// forward() and accumulate_gradients() take any InputBatch: a dense Tensor or, for data that is
/// mostly zeros such as word counts, a SparseMatrix. The two give exactly the same results; the
/// sparse one does work in proportion to the non-zeros instead of batch x inputs. backward()
/// takes only a dense Tensor: dL/dX is a dense [batch, inputs] matrix, as large as what sparsity
/// saves, and only a layer before this one needs it. Sparse inputs come straight from the data,
/// so there is no such layer.
class Dense {
public:
    /// All weights and biases zero. Fine for a single layer, where the loss is convex;
    /// deeper networks need random initialization (see random()).
    Dense(Index inputs, Index outputs);

    /// Throws std::invalid_argument unless weight is [outputs, inputs] and bias [outputs], with
    /// outputs > 0. Zero inputs is allowed: the layer is then a constant, y = b.
    Dense(Tensor weight, Tensor bias);

    /// Weights drawn from U(-1/sqrt(inputs), 1/sqrt(inputs)), biases zero.
    [[nodiscard]] static Dense random(Index inputs, Index outputs,
                                      RandomNumberGenerator& random_number_generator);

    [[nodiscard]] Index inputs() const noexcept { return weight_.value.shape()[1]; }
    [[nodiscard]] Index outputs() const noexcept { return weight_.value.shape()[0]; }

    /// [batch, inputs] -> [batch, outputs]. Throws std::invalid_argument on a shape mismatch.
    template <InputBatch Batch>
    [[nodiscard]] Tensor forward(const Batch& inputs) const {
        require_batch(inputs.shape(), this->inputs(), "inputs");
        // Y = X * W^T: row i of Y holds every neuron's weighted sum for sample i.
        return add_bias(matmul(inputs, transpose(weight_.value)));
    }

    /// Adds dL/dW and dL/db to the gradients and returns dL/dX.
    /// `inputs` must be the batch that was passed to forward().
    Tensor backward(const Tensor& inputs, const Tensor& output_gradient);

    /// The first half of backward(): adds dL/dW and dL/db to the gradients, without computing
    /// dL/dX. For the first layer of a network, where nothing needs dL/dX.
    template <InputBatch Batch>
    void accumulate_gradients(const Batch& inputs, const Tensor& output_gradient) {
        require_batch(inputs.shape(), this->inputs(), "inputs");
        require_gradient(inputs.shape()[0], output_gradient);
        // dL/dw_jk = sum over samples of g_ij * x_ik  ->  G^T * X
        weight_.gradient += matmul(transpose(output_gradient), inputs);
        accumulate_bias_gradient(output_gradient);
    }

    void zero_gradient() noexcept;

    /// Handles for the optimizer. Valid while this layer is alive and not moved from.
    [[nodiscard]] std::array<ParameterReference, 2> parameters() noexcept {
        return {weight_, bias_};
    }

    [[nodiscard]] Parameter& weight() noexcept { return weight_; }
    [[nodiscard]] const Parameter& weight() const noexcept { return weight_; }
    [[nodiscard]] Parameter& bias() noexcept { return bias_; }
    [[nodiscard]] const Parameter& bias() const noexcept { return bias_; }

private:
    void require_batch(const Tensor::Shape& shape, Index columns, const char* name) const;
    void require_gradient(Index batch, const Tensor& output_gradient) const;
    [[nodiscard]] Tensor add_bias(Tensor outputs) const;
    /// dL/db_j = sum over samples of g_ij: the column sums of G.
    void accumulate_bias_gradient(const Tensor& output_gradient);

    Parameter weight_;
    Parameter bias_;
};

} // namespace dl::neural_network
