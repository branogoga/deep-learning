#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `optimizers`: gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam, L-BFGS
/// and Newton's method on the same problem (a narrow valley, Rosenbrock's function, the tumors,
/// the movie reviews), each first-order method with the learning rate that suits it best.
void register_optimizers_command(CLI::App& app);

} // namespace dl::cli
