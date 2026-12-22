#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train polynomial`: Bishop's curve-fitting example, polynomials of several degrees
/// fitted to noisy samples of sin(2 pi x), with training and test errors.
void register_polynomial_commands(CLI::App& train);

} // namespace dl::cli
