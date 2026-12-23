#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train logistic`, `predict logistic` and `export logistic`
/// (one neuron with a sigmoid, p = sigmoid(w1*x1 + ... + wn*xn + b), trained on logic gates).
void register_logistic_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter);

} // namespace dl::cli
