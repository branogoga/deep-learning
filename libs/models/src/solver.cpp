#include "dl/models/solver.hpp"

#include <format>
#include <stdexcept>

namespace dl::models {

std::string_view solver_name(Solver solver) {
    switch (solver) {
    case Solver::normal_equation:
        return "normal";
    case Solver::gradient_descent:
        return "gradient";
    }
    return "unknown";
}

Solver parse_solver(std::string_view name) {
    for (const Solver solver : {Solver::normal_equation, Solver::gradient_descent}) {
        if (name == solver_name(solver)) {
            return solver;
        }
    }
    throw std::invalid_argument(
        std::format("unknown solver '{}' (expected normal or gradient)", name));
}

} // namespace dl::models
