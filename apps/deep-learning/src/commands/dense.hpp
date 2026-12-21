#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train dense`, `predict dense` and `export dense`
/// (one neuron with one or more inputs, y = w1*x1 + ... + wn*xn + b).
void register_dense_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter);

} // namespace dl::cli
