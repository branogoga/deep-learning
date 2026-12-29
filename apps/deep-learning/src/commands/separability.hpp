#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train xor` (XOR with plain inputs, a product feature, or a hidden layer of gates)
/// and `train shapes` (one neuron on a disc inside a ring and on two moons).
void register_separability_commands(CLI::App& train);

} // namespace dl::cli
