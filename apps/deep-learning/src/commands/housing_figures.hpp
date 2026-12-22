#pragma once

#include <cstdint>
#include <filesystem>

namespace dl::cli {

/// Writes the figures of the house price chapter into directory, from cal_housing.data.
void generate_housing_figures(const std::filesystem::path& directory,
                              const std::filesystem::path& data, std::uint64_t seed);

} // namespace dl::cli
