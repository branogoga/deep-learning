#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train neuron`, `predict neuron` and `export neuron` (stage 1: y = w*x + b).
void register_neuron_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter);

} // namespace dl::cli
