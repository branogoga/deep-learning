#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `benchmark density`, `benchmark cache` and `benchmark sparse-sparse`: how fast
/// sparse and dense matrix products are on this computer, and why.
void register_benchmark_command(CLI::App& app);

} // namespace dl::cli
