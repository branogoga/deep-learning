#include "dl/data/logic_gates.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

std::vector<Scalar> targets_of(LogicGate gate) {
    const Dataset dataset = make_logic_gate(gate);
    const auto values = dataset.targets.data();
    return {values.begin(), values.end()};
}

TEST(LogicGates, TwoInputTruthTablesInCountingOrder) {
    const Dataset dataset = make_logic_gate(LogicGate::and_gate);
    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{4, 2}));
    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{4, 1}));
    EXPECT_EQ(dataset.inputs, Tensor({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1}));

    EXPECT_EQ(targets_of(LogicGate::and_gate), (std::vector<Scalar>{0, 0, 0, 1}));
    EXPECT_EQ(targets_of(LogicGate::or_gate), (std::vector<Scalar>{0, 1, 1, 1}));
    EXPECT_EQ(targets_of(LogicGate::nand_gate), (std::vector<Scalar>{1, 1, 1, 0}));
    EXPECT_EQ(targets_of(LogicGate::nor_gate), (std::vector<Scalar>{1, 0, 0, 0}));
    EXPECT_EQ(targets_of(LogicGate::xor_gate), (std::vector<Scalar>{0, 1, 1, 0}));
}

TEST(LogicGates, NotHasOneInput) {
    const Dataset dataset = make_logic_gate(LogicGate::not_gate);
    EXPECT_EQ(dataset.inputs, Tensor({2, 1}, {0, 1}));
    EXPECT_EQ(dataset.targets, Tensor({2, 1}, {1, 0}));
}

TEST(LogicGates, NamesRoundTrip) {
    for (const LogicGate gate : all_logic_gates) {
        EXPECT_EQ(parse_logic_gate(logic_gate_name(gate)), gate);
    }
    EXPECT_THROW((void)parse_logic_gate("AND"), std::invalid_argument);
    EXPECT_THROW((void)parse_logic_gate("implies"), std::invalid_argument);
}

} // namespace
} // namespace dl::data
