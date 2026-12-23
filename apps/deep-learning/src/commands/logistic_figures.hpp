#pragma once

#include <cstdint>
#include <filesystem>

namespace dl::cli {

/// The logistic regression figures: the sigmoid and its derivative, the gradient each loss gives
/// a wrong prediction, AND's decision boundary while it trains, and the confidently wrong start.
void generate_logistic_figures(const std::filesystem::path& directory, std::uint64_t seed);

} // namespace dl::cli
