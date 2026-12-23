#include "dl/data/logic_gates.hpp"

#include <format>
#include <stdexcept>
#include <string>

namespace dl::data {

std::string_view logic_gate_name(LogicGate gate) {
    switch (gate) {
    case LogicGate::not_gate:
        return "not";
    case LogicGate::and_gate:
        return "and";
    case LogicGate::or_gate:
        return "or";
    case LogicGate::nand_gate:
        return "nand";
    case LogicGate::nor_gate:
        return "nor";
    case LogicGate::xor_gate:
        return "xor";
    }
    return "unknown";
}

LogicGate parse_logic_gate(std::string_view name) {
    for (const LogicGate gate : all_logic_gates) {
        if (name == logic_gate_name(gate)) {
            return gate;
        }
    }
    throw std::invalid_argument(std::format(
        "unknown logic gate '{}' (expected not, and, or, nand, nor or xor)", std::string{name}));
}

Index logic_gate_inputs(LogicGate gate) {
    return gate == LogicGate::not_gate ? 1 : 2;
}

bool logic_gate_output(LogicGate gate, bool first, bool second) {
    switch (gate) {
    case LogicGate::not_gate:
        return !first;
    case LogicGate::and_gate:
        return first && second;
    case LogicGate::or_gate:
        return first || second;
    case LogicGate::nand_gate:
        return !(first && second);
    case LogicGate::nor_gate:
        return !(first || second);
    case LogicGate::xor_gate:
        return first != second;
    }
    return false;
}

Dataset make_logic_gate(LogicGate gate) {
    const Index inputs = logic_gate_inputs(gate);
    const Index rows = Index{1} << inputs;
    Dataset dataset{.inputs = Tensor({rows, inputs}), .targets = Tensor({rows, 1})};
    for (Index row = 0; row < rows; ++row) {
        // Counting order: the first input is the most significant bit (00, 01, 10, 11).
        const bool first = ((row >> (inputs - 1)) & 1U) != 0;
        const bool second = inputs == 2 && (row & 1U) != 0;
        dataset.inputs(row, 0) = first ? 1.0F : 0.0F;
        if (inputs == 2) {
            dataset.inputs(row, 1) = second ? 1.0F : 0.0F;
        }
        dataset.targets(row, 0) = logic_gate_output(gate, first, second) ? 1.0F : 0.0F;
    }
    return dataset;
}

} // namespace dl::data
