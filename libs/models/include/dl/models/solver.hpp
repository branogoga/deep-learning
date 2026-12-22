#pragma once

#include <string_view>

namespace dl::models {

/// How the weights of a linear model are found.
enum class Solver {
    normal_equation,  ///< exact, in one step (see fit_least_squares)
    gradient_descent, ///< iterative, as every neural network is trained
};

[[nodiscard]] std::string_view solver_name(Solver solver);
/// "normal" or "gradient". Throws std::invalid_argument otherwise.
[[nodiscard]] Solver parse_solver(std::string_view name);

} // namespace dl::models
