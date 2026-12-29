// What one neuron can and can't separate: the 16 Boolean functions of two inputs, and two ways
// around XOR (a product feature, and a hidden layer of gates).
#include <vector>

#include <gtest/gtest.h>

#include "dl/data/logic_gates.hpp"
#include "dl/models/logistic_regression.hpp"

namespace dl::models {
namespace {

constexpr TrainingConfiguration kTraining{.epochs = 2000, .learning_rate = 1.0F};

Scalar trained_accuracy(const data::Dataset& dataset) {
    neural_network::Dense layer(dataset.features(), 1);
    train_logistic_regression(layer, dataset, kTraining);
    return classification_accuracy(predict_probabilities(layer, dataset.inputs), dataset.targets);
}

// Function number f gives row r (inputs 00, 01, 10, 11) the output bit r of f: 6 is XOR
// (0110 read from row 0), 9 is XNOR. Only those two are out of reach of a straight line.
TEST(Separability, FourteenOfTheSixteenFunctionsOfTwoInputs) {
    const data::Dataset gate = data::make_logic_gate(data::LogicGate::and_gate);
    std::vector<unsigned> unlearned;
    for (unsigned function = 0; function < 16; ++function) {
        data::Dataset dataset = gate;
        for (Index row = 0; row < 4; ++row) {
            dataset.targets(row, 0) = ((function >> row) & 1U) != 0 ? 1.0F : 0.0F;
        }
        if (trained_accuracy(dataset) < 1.0F) {
            unlearned.push_back(function);
        }
    }
    EXPECT_EQ(unlearned, (std::vector<unsigned>{6, 9}));
}

// A third input x1 * x2 makes XOR separable: z = a (x1 + x2 - 2 x1 x2) - a / 2 works for a > 0.
TEST(Separability, XorWithAProductFeature) {
    const data::Dataset xor_gate = data::make_logic_gate(data::LogicGate::xor_gate);
    data::Dataset with_product{.inputs = Tensor({4, 3}), .targets = xor_gate.targets};
    for (Index row = 0; row < 4; ++row) {
        const Scalar x1 = xor_gate.inputs(row, 0);
        const Scalar x2 = xor_gate.inputs(row, 1);
        with_product.inputs(row, 0) = x1;
        with_product.inputs(row, 1) = x2;
        with_product.inputs(row, 2) = x1 * x2;
    }
    EXPECT_EQ(trained_accuracy(with_product), 1.0F);
}

// XOR = AND(OR, NAND): two neurons trained on OR and NAND make a hidden layer in whose outputs
// XOR is separable, and a third neuron learns it from them.
TEST(Separability, XorFromAHiddenLayerOfGates) {
    const data::Dataset xor_gate = data::make_logic_gate(data::LogicGate::xor_gate);
    data::Dataset hidden{.inputs = Tensor({4, 2}), .targets = xor_gate.targets};
    Index column = 0;
    for (const data::LogicGate gate : {data::LogicGate::or_gate, data::LogicGate::nand_gate}) {
        const data::Dataset table = data::make_logic_gate(gate);
        neural_network::Dense neuron(2, 1);
        train_logistic_regression(neuron, table, kTraining);
        const Tensor p = predict_probabilities(neuron, xor_gate.inputs);
        for (Index row = 0; row < 4; ++row) {
            hidden.inputs(row, column) = p(row, 0);
        }
        ++column;
    }
    EXPECT_EQ(trained_accuracy(hidden), 1.0F);
}

} // namespace
} // namespace dl::models
