#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train housing`: linear regression of median house values on the California
/// housing dataset (see scripts/download_california_housing.sh).
void register_housing_commands(CLI::App& train);

} // namespace dl::cli
