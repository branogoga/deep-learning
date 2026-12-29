#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train eigenfaces` (who is in this photo, and are two photos of the same person?,
/// by the principal components of the pixels) and `predict eigenfaces` (compare photos).
void register_eigenfaces_commands(CLI::App& train, CLI::App& predict);

} // namespace dl::cli
