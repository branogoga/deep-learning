#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `correlations iris` and `correlations breast-cancer`: how the features of a dataset
/// depend on each other (correlations, R^2 from the other features, eigenvalues).
void register_correlations_command(CLI::App& app);

} // namespace dl::cli
