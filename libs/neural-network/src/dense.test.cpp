#include "dl/neural-network/dense.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/tensor/matmul_backend.hpp"
#include "dl/testing/gradient_check.hpp"

namespace dl::neural_network {
namespace {

Tensor random_tensor(Tensor::Shape shape, RandomNumberGenerator& random_number_generator) {
    Tensor tensor(std::move(shape));
    for (Scalar& value : tensor.data()) {
        value = random_number_generator.uniform(-1.0F, 1.0F);
    }
    return tensor;
}

TEST(Dense, ForwardComputesWeightedSumPerNeuronAndSample) {
    // Two neurons with three inputs each:  y1 = 1*x1 + 2*x2 + 3*x3 + 10
    //                                      y2 = -x1 + 0*x2 + x3 - 1
    const Dense layer(Tensor({2, 3}, {1.0F, 2.0F, 3.0F, -1.0F, 0.0F, 1.0F}),
                      Tensor({2}, {10.0F, -1.0F}));
    const Tensor inputs({2, 3}, {1.0F, 1.0F, 1.0F,    // sample 0
                                 2.0F, 0.0F, -1.0F}); // sample 1

    const Tensor outputs = layer.forward(inputs);

    ASSERT_EQ(outputs.shape(), (Tensor::Shape{2, 2}));
    EXPECT_FLOAT_EQ(outputs(0, 0), 16.0F); // 1 + 2 + 3 + 10
    EXPECT_FLOAT_EQ(outputs(0, 1), -1.0F); // -1 + 0 + 1 - 1
    EXPECT_FLOAT_EQ(outputs(1, 0), 9.0F);  // 2 + 0 - 3 + 10
    EXPECT_FLOAT_EQ(outputs(1, 1), -4.0F); // -2 + 0 - 1 - 1
}

// The worked example of the README theory chapter: one input, one sample.
// w = 2, b = 1, x = 3, target t = 5.
TEST(Dense, OneInputWorkedExample) {
    Dense layer(Tensor({1, 1}, {2.0F}), Tensor({1}, {1.0F}));
    const Tensor inputs({1, 1}, {3.0F});
    const Tensor targets({1, 1}, {5.0F});

    const Tensor outputs = layer.forward(inputs);
    EXPECT_FLOAT_EQ(outputs[0], 7.0F);                                          // y = 2 * 3 + 1
    EXPECT_FLOAT_EQ(loss_function::mean_squared_error(outputs, targets), 4.0F); // (7 - 5)^2

    const Tensor output_gradient = loss_function::mean_squared_error_gradient(outputs, targets);
    EXPECT_FLOAT_EQ(output_gradient[0], 4.0F); // g = 2 * (7 - 5)

    const Tensor input_gradient = layer.backward(inputs, output_gradient);
    EXPECT_FLOAT_EQ(layer.weight().gradient[0], 12.0F); // dL/dw = g * x
    EXPECT_FLOAT_EQ(layer.bias().gradient[0], 4.0F);    // dL/db = g
    EXPECT_FLOAT_EQ(input_gradient[0], 8.0F);           // dL/dx = g * w
}

// The plane worked example of the README theory chapter: two inputs, two samples from
// the plane y = 3 x1 - 2 x2 + 1, starting from w = (1, 1), b = 0.
TEST(Dense, PlaneWorkedExample) {
    Dense layer(Tensor({1, 2}, {1.0F, 1.0F}), Tensor({1}, {0.0F}));
    const Tensor inputs({2, 2}, {1.0F, 2.0F, -1.0F, 0.5F});
    const Tensor targets({2, 1}, {0.0F, -3.0F});

    const Tensor outputs = layer.forward(inputs);
    EXPECT_FLOAT_EQ(outputs[0], 3.0F);
    EXPECT_FLOAT_EQ(outputs[1], -0.5F);
    EXPECT_FLOAT_EQ(loss_function::mean_squared_error(outputs, targets), 7.625F);

    layer.backward(inputs, loss_function::mean_squared_error_gradient(outputs, targets));
    EXPECT_FLOAT_EQ(layer.weight().gradient[0], 0.5F);  // 3 * 1 + 2.5 * (-1)
    EXPECT_FLOAT_EQ(layer.weight().gradient[1], 7.25F); // 3 * 2 + 2.5 * 0.5
    EXPECT_FLOAT_EQ(layer.bias().gradient[0], 5.5F);    // 3 + 2.5
}

TEST(Dense, BackwardKnownValues) {
    // One neuron, two inputs, two samples.
    Dense layer(Tensor({1, 2}, {3.0F, -2.0F}), Tensor({1}, {0.0F}));
    const Tensor inputs({2, 2}, {1.0F, 2.0F, -1.0F, 4.0F});
    const Tensor output_gradient({2, 1}, {0.5F, 2.0F});

    const Tensor input_gradient = layer.backward(inputs, output_gradient);

    // dL/dw_k = sum_i g_i * x_ik
    EXPECT_FLOAT_EQ(layer.weight().gradient(0, 0), 0.5F * 1.0F + 2.0F * -1.0F);
    EXPECT_FLOAT_EQ(layer.weight().gradient(0, 1), 0.5F * 2.0F + 2.0F * 4.0F);
    // dL/db = sum_i g_i
    EXPECT_FLOAT_EQ(layer.bias().gradient[0], 2.5F);
    // dL/dx_ik = g_i * w_k
    EXPECT_FLOAT_EQ(input_gradient(0, 0), 1.5F);
    EXPECT_FLOAT_EQ(input_gradient(0, 1), -1.0F);
    EXPECT_FLOAT_EQ(input_gradient(1, 0), 6.0F);
    EXPECT_FLOAT_EQ(input_gradient(1, 1), -4.0F);
}

TEST(Dense, BackwardAccumulatesUntilZeroGradient) {
    Dense layer(Tensor({1, 2}, {1.0F, 1.0F}), Tensor({1}, {0.0F}));
    const Tensor inputs({1, 2}, {1.0F, 2.0F});
    const Tensor output_gradient({1, 1}, {1.0F});

    layer.backward(inputs, output_gradient);
    layer.backward(inputs, output_gradient);
    EXPECT_FLOAT_EQ(layer.weight().gradient(0, 1), 4.0F);
    EXPECT_FLOAT_EQ(layer.bias().gradient[0], 2.0F);

    layer.zero_gradient();
    EXPECT_FLOAT_EQ(layer.weight().gradient(0, 1), 0.0F);
    EXPECT_FLOAT_EQ(layer.bias().gradient[0], 0.0F);
}

// The main correctness check: every analytic partial derivative from backward() must
// match a finite difference of the full loss.
TEST(Dense, GradientMatchesNumericalEstimate) {
    RandomNumberGenerator random_number_generator{7};
    Dense layer(random_tensor({3, 4}, random_number_generator),
                random_tensor({3}, random_number_generator));
    Tensor inputs = random_tensor({5, 4}, random_number_generator);
    const Tensor targets = random_tensor({5, 3}, random_number_generator);
    const auto loss = [&] {
        return loss_function::mean_squared_error(layer.forward(inputs), targets);
    };

    layer.zero_gradient();
    const Tensor input_gradient = layer.backward(
        inputs, loss_function::mean_squared_error_gradient(layer.forward(inputs), targets));

    constexpr double tolerance = 2e-3;
    for (Index i = 0; i < layer.weight().value.size(); ++i) {
        EXPECT_NEAR(layer.weight().gradient[i],
                    testing::numerical_gradient(loss, layer.weight().value[i]), tolerance)
            << "weight element " << i;
    }
    for (Index i = 0; i < layer.bias().value.size(); ++i) {
        EXPECT_NEAR(layer.bias().gradient[i],
                    testing::numerical_gradient(loss, layer.bias().value[i]), tolerance)
            << "bias element " << i;
    }
    for (Index i = 0; i < inputs.size(); ++i) {
        EXPECT_NEAR(input_gradient[i], testing::numerical_gradient(loss, inputs[i]), tolerance)
            << "input element " << i;
    }
}

TEST(Dense, ParametersExposeWeightAndBias) {
    Dense layer(2, 3);
    const auto parameters = layer.parameters();
    EXPECT_EQ(&parameters[0].get(), &layer.weight());
    EXPECT_EQ(&parameters[1].get(), &layer.bias());
    EXPECT_EQ(layer.weight().value.shape(), (Tensor::Shape{3, 2}));
    EXPECT_EQ(layer.weight().gradient.shape(), (Tensor::Shape{3, 2}));
    EXPECT_EQ(layer.bias().value.shape(), (Tensor::Shape{3}));
    EXPECT_EQ(layer.inputs(), 2U);
    EXPECT_EQ(layer.outputs(), 3U);
}

TEST(Dense, RandomInitializationIsBoundedAndSeeded) {
    RandomNumberGenerator first{1};
    RandomNumberGenerator second{1};
    const Dense layer = Dense::random(16, 4, first);
    const Dense same = Dense::random(16, 4, second);

    EXPECT_EQ(layer.weight().value, same.weight().value);
    for (const Scalar weight : layer.weight().value.data()) {
        EXPECT_LE(std::abs(weight), 0.25F); // 1 / sqrt(16)
    }
    for (const Scalar bias : layer.bias().value.data()) {
        EXPECT_EQ(bias, 0.0F);
    }
}

TEST(Dense, RejectsBadShapes) {
    EXPECT_THROW(Dense(Tensor({2, 3}), Tensor({3})), std::invalid_argument); // bias != outputs
    EXPECT_THROW(Dense(Tensor({6}), Tensor({6})), std::invalid_argument);    // weight not 2-D
    EXPECT_THROW(Dense(1, 0), std::invalid_argument);                        // no outputs

    Dense layer(3, 2);
    EXPECT_THROW((void)layer.forward(Tensor({4, 2})), std::invalid_argument); // wrong features
    EXPECT_THROW((void)layer.forward(Tensor({3})), std::invalid_argument);    // not a batch
    EXPECT_THROW(layer.backward(Tensor({4, 3}), Tensor({5, 2})), std::invalid_argument);
    EXPECT_THROW(layer.backward(Tensor({4, 3}), Tensor({4, 3})), std::invalid_argument);
    EXPECT_THROW((void)layer.forward(SparseMatrix(4, 2)), std::invalid_argument);
    EXPECT_THROW(layer.accumulate_gradients(SparseMatrix(4, 3), Tensor({5, 2})),
                 std::invalid_argument);
}

TEST(Dense, SparseInputsGiveExactlyTheDenseResults) {
    // The sparse products add in the reference loop's order; the libraries' don't.
    const ScopedMatmulBackend reference{MatmulBackend::reference};
    RandomNumberGenerator random_number_generator{3};
    // 6 samples, 10 inputs, mostly zeros (one row entirely).
    Tensor dense_inputs({6, 10});
    for (Index sample = 0; sample < 5; ++sample) {
        for (Index input = sample; input < 10; input += 4) {
            dense_inputs(sample, input) = random_number_generator.uniform(-1, 1);
        }
    }
    dense_inputs(1, 9) = 0; // now input 9 is 0 in every sample
    const SparseMatrix sparse_inputs = SparseMatrix::from_dense(dense_inputs);
    const Tensor output_gradient({6, 2}, {1, -2, 0.5F, 0, 3, 1, -1, -1, 2, 0.25F, 0, 4});

    Dense dense_layer = Dense::random(10, 2, random_number_generator);
    Dense sparse_layer = dense_layer;
    EXPECT_EQ(sparse_layer.forward(sparse_inputs), dense_layer.forward(dense_inputs));

    (void)dense_layer.backward(dense_inputs, output_gradient);
    sparse_layer.accumulate_gradients(sparse_inputs, output_gradient);
    EXPECT_EQ(sparse_layer.weight().gradient, dense_layer.weight().gradient);
    EXPECT_EQ(sparse_layer.bias().gradient, dense_layer.bias().gradient);
    // An input that is 0 in every sample gets no gradient.
    EXPECT_EQ(sparse_layer.weight().gradient(0, 9), 0);
    EXPECT_EQ(sparse_layer.weight().gradient(1, 9), 0);
}

TEST(Dense, AccumulateGradientsIsBackwardWithoutTheInputGradient) {
    RandomNumberGenerator random_number_generator{5};
    Dense first = Dense::random(3, 2, random_number_generator);
    Dense second = first;
    const Tensor inputs({4, 3}, {1, 2, 3, 0, -1, 2, 0.5F, 0.5F, 0, 2, 2, -2});
    const Tensor output_gradient({4, 2}, {1, 0, -1, 2, 0.5F, 0.5F, 3, -3});
    (void)first.backward(inputs, output_gradient);
    second.accumulate_gradients(inputs, output_gradient);
    EXPECT_EQ(second.weight().gradient, first.weight().gradient);
    EXPECT_EQ(second.bias().gradient, first.bias().gradient);
}

} // namespace
} // namespace dl::neural_network
