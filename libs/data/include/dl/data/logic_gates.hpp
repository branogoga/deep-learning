#pragma once

#include <array>
#include <string_view>

#include "dl/data/dataset.hpp"

namespace dl::data {

/// Boolean functions of 0/1 inputs. NOT has one input, the others two.
enum class LogicGate {
    not_gate,
    and_gate,
    or_gate,
    nand_gate,
    nor_gate,
    xor_gate, ///< not linearly separable: no single neuron can compute it
};

inline constexpr std::array<LogicGate, 6> all_logic_gates{LogicGate::not_gate, LogicGate::and_gate,
                                                          LogicGate::or_gate,  LogicGate::nand_gate,
                                                          LogicGate::nor_gate, LogicGate::xor_gate};

/// "not", "and", "or", "nand", "nor" or "xor".
[[nodiscard]] std::string_view logic_gate_name(LogicGate gate);
/// The inverse of logic_gate_name(). Throws std::invalid_argument for any other name.
[[nodiscard]] LogicGate parse_logic_gate(std::string_view name);

[[nodiscard]] Index logic_gate_inputs(LogicGate gate);
/// The gate's output for 0/1 inputs (one value for NOT, two for the others).
[[nodiscard]] bool logic_gate_output(LogicGate gate, bool first, bool second = false);

/// The complete truth table: every combination of 0/1 inputs in counting order (00, 01, 10, 11)
/// with the gate's output as the target. Inputs [rows, inputs], targets [rows, 1].
[[nodiscard]] Dataset make_logic_gate(LogicGate gate);

} // namespace dl::data
