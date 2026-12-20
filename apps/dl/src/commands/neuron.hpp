#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train neuron` and `predict neuron` (stage 1: y = w*x + b).
void register_neuron_commands(CLI::App& train, CLI::App& predict);

} // namespace dl::cli
