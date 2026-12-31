#include "commands/optimizers.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "commands/data_files.hpp"
#include "commands/figures.hpp"
#include "dl/data/breast_cancer.hpp"
#include "dl/data/movie_reviews.hpp"
#include "dl/data/standardization.hpp"
#include "dl/models/logistic_optimization.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/models/sentiment.hpp"
#include "dl/neural-network/parameter.hpp"
#include "dl/optimizer/lbfgs.hpp"
#include "dl/optimizer/optimizer.hpp"
#include "dl/plot/svg_plot.hpp"
#include "dl/text/bag_of_words.hpp"
#include "dl/text/vocabulary.hpp"

namespace dl::cli {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct OptimizersOptions {
    std::string problem{"valley"};
    Index steps{0};      ///< steps (valley, rosenbrock) or epochs (tumors, reviews); 0: default
    double target{0};    ///< 0: the problem's default
    double l2{-1};       ///< < 0: the problem's default
    Index batch_size{0}; ///< 0: the whole dataset
    bool standardize{false};
    double smallest_learning_rate{0}; ///< 0: the problem's default
    double largest_learning_rate{0};
    Index rates_per_decade{0};
    std::string data_directory{"data/imdb"};
    std::uint64_t seed{42};
    Index history{10}; ///< L-BFGS: the pairs (s, y) it remembers
    std::string figures_directory;
};

// Every method keeps its color in every figure.
constexpr std::array<std::string_view, 8> method_keys{
    "gradient-descent", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "lbfgs", "newton"};

std::string color_of(std::string_view key) {
    const auto found = std::ranges::find(method_keys, key);
    return plot::colors::series[static_cast<std::size_t>(found - method_keys.begin())];
}

/// One method with one setting: the value (or the gap to the minimum) after every step,
/// starting with the value at the start.
struct Run {
    std::string key;
    std::string label;
    double learning_rate{0}; ///< 0 for L-BFGS and Newton
    std::vector<double> values{};
    std::vector<double> seconds{};
    std::vector<std::array<double, 2>> path{}; ///< the two-dimensional problems only
    std::vector<Index> evaluations{};          ///< L-BFGS: evaluations so far, per step
    bool diverged{false};
};

/// The first step at which the value is at most the target.
std::optional<Index> steps_to(const Run& run, double target) {
    for (Index step = 0; step < run.values.size(); ++step) {
        if (run.values[step] <= target) {
            return step;
        }
    }
    return std::nullopt;
}

double final_value(const Run& run, Index budget) {
    return run.diverged || run.values.size() <= budget ? std::numeric_limits<double>::quiet_NaN()
                                                       : run.values[budget];
}

std::vector<double> learning_rate_grid(double smallest, double largest, Index per_decade) {
    const auto k = static_cast<double>(per_decade);
    const auto first = static_cast<long>(std::lround(std::log10(smallest) * k));
    const auto last = static_cast<long>(std::lround(std::log10(largest) * k));
    std::vector<double> rates;
    for (long i = first; i <= last; ++i) {
        rates.push_back(std::pow(10.0, static_cast<double>(i) / k));
    }
    return rates;
}

/// The run that reaches the target in the fewest steps, or, if none does, the one that ends
/// lowest. Diverged runs never win, unless every run diverged.
const Run& best_run(const std::vector<Run>& runs, double target, Index budget) {
    const Run* best = &runs.front();
    const auto rank = [&](const Run& run) {
        const std::optional<Index> steps = steps_to(run, target);
        const double value = final_value(run, budget);
        return std::pair{
            run.diverged ? 2 : (steps ? 0 : 1),
            steps ? static_cast<double>(*steps)
                  : (std::isfinite(value) ? value : std::numeric_limits<double>::infinity())};
    };
    for (const Run& run : runs) {
        if (rank(run) < rank(*best)) {
            best = &run;
        }
    }
    return *best;
}

std::string format_rate(double rate) {
    return rate >= 0.01 ? std::format("{:.3g}", rate) : std::format("{:.2e}", rate);
}

/// "0.01 to 0.1 (5 of 17)": the learning rates whose runs reach the target.
std::string working_rates(const std::vector<Run>& runs, double target) {
    std::vector<double> rates;
    for (const Run& run : runs) {
        if (!run.diverged && steps_to(run, target)) {
            rates.push_back(run.learning_rate);
        }
    }
    if (rates.empty()) {
        return "none";
    }
    return std::format("{} to {} ({} of {})", format_rate(rates.front()), format_rate(rates.back()),
                       rates.size(), runs.size());
}

std::string format_value(double value) {
    return std::isfinite(value) ? std::format("{:.2e}", value) : std::string{"diverged"};
}

/// At most about `limit` points of a long path (always the first and the last).
std::vector<std::array<double, 2>> thinned(const std::vector<std::array<double, 2>>& path,
                                           Index limit) {
    if (path.size() <= limit) {
        return path;
    }
    const Index every = (path.size() + limit - 1) / limit;
    std::vector<std::array<double, 2>> result;
    for (Index i = 0; i < path.size(); i += every) {
        result.push_back(path[i]);
    }
    result.push_back(path.back());
    return result;
}

struct Comparison {
    std::vector<std::vector<Run>> first_order; ///< per optimizer, one run per learning rate
    std::vector<Run> best;                     ///< the chosen run of every method
};

void print_table(const Comparison& comparison, double target, Index budget,
                 std::string_view step_noun, bool timed) {
    std::cout << std::format("  {:<17} {:>13}  {:>22}  {:>19}{}  {}\n", "method", "learning rate",
                             std::format("{} to target", step_noun),
                             std::format("after {} {}", budget, step_noun),
                             timed ? std::format("  {:>17}", "seconds to target") : "",
                             "learning rates that reach the target");
    for (Index i = 0; i < comparison.best.size(); ++i) {
        const Run& run = comparison.best[i];
        const std::optional<Index> steps = steps_to(run, target);
        std::string reached = steps ? std::to_string(*steps) : std::string{"not reached"};
        if (steps && !run.evaluations.empty()) {
            reached += std::format(" ({} evaluations)", run.evaluations[*steps]);
        }
        const double after = run.values.size() > budget ? run.values[budget] : run.values.back();
        std::cout << std::format(
            "  {:<17} {:>13}  {:>22}  {:>19}{}  {}\n", run.label,
            run.learning_rate > 0 ? format_rate(run.learning_rate) : "-", reached,
            run.diverged ? "diverged" : format_value(after),
            timed ? std::format("  {:>17}", steps ? std::format("{:.3f}", run.seconds[*steps])
                                                  : std::string{"-"})
                  : "",
            i < comparison.first_order.size() ? working_rates(comparison.first_order[i], target)
                                              : "-");
    }
}

/// For every first-order method, against the learning rate: the steps it needs to reach the
/// target (with a target; a missing point never got there), or else its value after the budget
/// (a missing point diverged).
plot::Figure sensitivity_figure(const Comparison& comparison, Index budget,
                                std::optional<double> target, const std::string& title,
                                const std::string& value_label) {
    plot::Figure figure;
    figure.title = title;
    figure.x_axis = {.label = "learning rate", .logarithmic = true};
    figure.y_axis = {.label = value_label, .logarithmic = true};
    for (const std::vector<Run>& runs : comparison.first_order) {
        plot::Series series{.label = runs.front().label, .color = color_of(runs.front().key)};
        for (const Run& run : runs) {
            series.x.push_back(run.learning_rate);
            const std::optional<Index> steps =
                target && !run.diverged ? steps_to(run, *target) : std::nullopt;
            series.y.push_back(target ? (steps ? static_cast<double>(*steps)
                                               : std::numeric_limits<double>::quiet_NaN())
                                      : final_value(run, budget));
        }
        figure.series.push_back(std::move(series));
    }
    figure.width = 600;
    figure.height = 400;
    return figure;
}

// ---- Two-dimensional problems ----------------------------------------------------------------

struct Surface {
    std::string title;
    std::string formula;
    std::function<double(double, double)> value;
    std::function<std::array<double, 2>(double, double)> gradient;
    std::function<std::array<double, 3>(double, double)> hessian; ///< xx, xy, yy
    std::array<double, 2> start;
    std::array<double, 2> minimum;
    std::array<double, 4> view; ///< x_min, x_max, y_min, y_max
    Index steps;
    double target;
    double smallest_learning_rate;
    double largest_learning_rate;
};

Surface valley() {
    constexpr double curvature = 50;
    return {.title = "A narrow valley",
            .formula = "f(x, y) = (x^2 + 50 y^2) / 2",
            .value = [](double x, double y) { return (x * x + curvature * y * y) / 2; },
            .gradient = [](double x, double y) { return std::array{x, curvature * y}; },
            .hessian = [](double, double) { return std::array{1.0, 0.0, curvature}; },
            .start = {-9, 1.5},
            .minimum = {0, 0},
            .view = {-10, 4, -2, 2},
            .steps = 1000,
            .target = 1e-6,
            .smallest_learning_rate = 1e-4,
            .largest_learning_rate = 10};
}

/// The same valley turned by 20 degrees: its axes are no longer the coordinate axes, so the
/// two coordinates are coupled. In the turned coordinates u = c x + s y, v = -s x + c y
/// (c = cos 20 degrees, s = sin 20 degrees) it is (u^2 + 50 v^2) / 2.
Surface tilted_valley() {
    constexpr double curvature = 50;
    const double c = std::cos(20.0 * std::numbers::pi / 180);
    const double s = std::sin(20.0 * std::numbers::pi / 180);
    // The Hessian R diag(1, 50) R^T, constant.
    const std::array<double, 3> hessian{c * c + curvature * s * s, (1 - curvature) * c * s,
                                        s * s + curvature * c * c};
    const auto gradient = [hessian](double x, double y) {
        return std::array{hessian[0] * x + hessian[1] * y, hessian[1] * x + hessian[2] * y};
    };
    return {.title = "The valley turned by 20 degrees",
            .formula =
                "f = (u^2 + 50 v^2) / 2 with u = x cos 20 + y sin 20, v = y cos 20 - x sin 20",
            .value =
                [hessian](double x, double y) {
                    return (hessian[0] * x * x + 2 * hessian[1] * x * y + hessian[2] * y * y) / 2;
                },
            .gradient = gradient,
            .hessian = [hessian](double, double) { return hessian; },
            // (u, v) = (-9, 1.5), as for the valley that is not turned.
            .start = {-9 * c - 1.5 * s, -9 * s + 1.5 * c},
            .minimum = {0, 0},
            .view = {-10, 4, -5, 2},
            .steps = 1000,
            .target = 1e-6,
            .smallest_learning_rate = 1e-4,
            .largest_learning_rate = 10};
}

Surface rosenbrock() {
    return {.title = "Rosenbrock's banana valley",
            .formula = "f(x, y) = (1 - x)^2 + 100 (y - x^2)^2",
            .value = [](double x,
                        double y) { return (1 - x) * (1 - x) + 100 * (y - x * x) * (y - x * x); },
            .gradient =
                [](double x, double y) {
                    return std::array{-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)};
                },
            .hessian =
                [](double x, double y) {
                    return std::array{2 - 400 * (y - x * x) + 800 * x * x, -400 * x, 200.0};
                },
            .start = {-1.2, 1},
            .minimum = {1, 1},
            .view = {-2, 2, -1, 3},
            .steps = 20000,
            .target = 1e-6,
            .smallest_learning_rate = 1e-5,
            .largest_learning_rate = 10};
}

Run first_order_on_surface(const Surface& surface, std::string_view key, double learning_rate,
                           Index steps) {
    const auto optimizer = optimizer::make_optimizer(key, static_cast<Scalar>(learning_rate));
    Run run{.key = std::string{key}, .label = optimizer->name(), .learning_rate = learning_rate};
    neural_network::Parameter point{Tensor(
        {2}, {static_cast<Scalar>(surface.start[0]), static_cast<Scalar>(surface.start[1])})};
    const std::array<neural_network::ParameterReference, 1> parameters{point};
    const double start_value = surface.value(surface.start[0], surface.start[1]);
    run.values.push_back(start_value);
    run.path.push_back(surface.start);
    for (Index step = 1; step <= steps; ++step) {
        const double x = point.value[0];
        const double y = point.value[1];
        const auto [gx, gy] = surface.gradient(x, y);
        point.gradient[0] = static_cast<Scalar>(gx);
        point.gradient[1] = static_cast<Scalar>(gy);
        optimizer->step(parameters);
        const double next_x = point.value[0];
        const double next_y = point.value[1];
        const double value = surface.value(next_x, next_y);
        if (!std::isfinite(value) || value > 1e6 * start_value) {
            run.diverged = true;
            break;
        }
        run.values.push_back(value);
        run.path.push_back({next_x, next_y});
    }
    return run;
}

Run lbfgs_on_surface(const Surface& surface, Index steps, Index history) {
    Run run{.key = "lbfgs", .label = "L-BFGS"};
    run.values.push_back(surface.value(surface.start[0], surface.start[1]));
    run.path.push_back(surface.start);
    run.evaluations.push_back(1);
    const auto objective = [&](std::span<const double> x, std::span<double> gradient) {
        const auto [gx, gy] = surface.gradient(x[0], x[1]);
        gradient[0] = gx;
        gradient[1] = gy;
        return surface.value(x[0], x[1]);
    };
    (void)optimizer::minimize_lbfgs(
        objective, {surface.start[0], surface.start[1]},
        {.history = history, .iterations = steps, .gradient_tolerance = 1e-12},
        [&](const optimizer::LbfgsReport& report) {
            run.values.push_back(report.value);
            run.path.push_back({report.x[0], report.x[1]});
            run.evaluations.push_back(report.evaluations);
        });
    return run;
}

/// Newton's method with backtracking; where the Hessian is not positive definite it steps along
/// minus the gradient instead.
Run newton_on_surface(const Surface& surface, Index steps) {
    Run run{.key = "newton", .label = "Newton"};
    double x = surface.start[0];
    double y = surface.start[1];
    double value = surface.value(x, y);
    run.values.push_back(value);
    run.path.push_back({x, y});
    for (Index step = 1; step <= steps; ++step) {
        const auto [gx, gy] = surface.gradient(x, y);
        if (std::max(std::abs(gx), std::abs(gy)) < 1e-12) {
            break;
        }
        const auto [hxx, hxy, hyy] = surface.hessian(x, y);
        const double determinant = hxx * hyy - hxy * hxy;
        double dx = -gx;
        double dy = -gy;
        if (hxx > 0 && determinant > 0) {
            dx = -(hyy * gx - hxy * gy) / determinant;
            dy = -(hxx * gy - hxy * gx) / determinant;
        }
        const double slope = gx * dx + gy * dy;
        double length = 1;
        while (surface.value(x + length * dx, y + length * dy) > value + 1e-4 * length * slope &&
               length > 1e-12) {
            length /= 2;
        }
        x += length * dx;
        y += length * dy;
        value = surface.value(x, y);
        run.values.push_back(value);
        run.path.push_back({x, y});
    }
    return run;
}

void compare_on_surface(const Surface& surface, const OptimizersOptions& options,
                        const std::string& file_prefix) {
    const Index steps = options.steps > 0 ? options.steps : surface.steps;
    const double target = options.target > 0 ? options.target : surface.target;
    const std::vector<double> rates =
        learning_rate_grid(options.smallest_learning_rate > 0 ? options.smallest_learning_rate
                                                              : surface.smallest_learning_rate,
                           options.largest_learning_rate > 0 ? options.largest_learning_rate
                                                             : surface.largest_learning_rate,
                           options.rates_per_decade > 0 ? options.rates_per_decade : 4);

    std::cout << std::format("{}: {}, from ({:.4g}, {:.4g}); the minimum is f({}, {}) = 0\n",
                             surface.title, surface.formula, surface.start[0], surface.start[1],
                             surface.minimum[0], surface.minimum[1]);
    std::cout << std::format("Each first-order method tries {} learning rates from {} to {} for "
                             "up to {} steps and keeps the one that first gets f below {:.0e}.\n",
                             rates.size(), format_rate(rates.front()), format_rate(rates.back()),
                             steps, target);
    Comparison comparison;
    for (Index i = 0; i < 6; ++i) {
        std::vector<Run> runs;
        for (const double rate : rates) {
            runs.push_back(first_order_on_surface(surface, method_keys[i], rate, steps));
        }
        comparison.best.push_back(best_run(runs, target, steps));
        comparison.first_order.push_back(std::move(runs));
    }
    comparison.best.push_back(lbfgs_on_surface(surface, steps, options.history));
    comparison.best.push_back(newton_on_surface(surface, steps));
    print_table(comparison, target, steps, "steps", false);

    if (options.figures_directory.empty()) {
        return;
    }
    // The paths over the values of f, on a logarithmic scale (darker = higher).
    plot::Figure paths;
    paths.title = std::format("{}: the paths to the minimum", surface.title);
    paths.x_axis = {.label = "x"};
    paths.y_axis = {.label = "y"};
    constexpr std::size_t cells = 100;
    const auto [x_min, x_max, y_min, y_max] = surface.view;
    plot::Heatmap heatmap{.columns = cells,
                          .rows = cells,
                          .values = std::vector<double>(cells * cells),
                          .x_min = x_min,
                          .x_max = x_max,
                          .y_min = y_min,
                          .y_max = y_max};
    for (std::size_t row = 0; row < cells; ++row) {
        for (std::size_t column = 0; column < cells; ++column) {
            const double x = x_min + (static_cast<double>(column) + 0.5) * (x_max - x_min) / cells;
            const double y = y_min + (static_cast<double>(row) + 0.5) * (y_max - y_min) / cells;
            heatmap.values[row * cells + column] = std::log10(surface.value(x, y) + 0.01);
        }
    }
    // Only the lower half of the color scale, so that the paths stand out everywhere.
    const auto [lowest, highest] = std::ranges::minmax(heatmap.values);
    heatmap.value_min = lowest;
    heatmap.value_max = lowest + 2 * (highest - lowest);
    paths.heatmap = heatmap;
    paths.x_axis.min = x_min;
    paths.x_axis.max = x_max;
    paths.y_axis.min = y_min;
    paths.y_axis.max = y_max;
    for (const Run& run : comparison.best) {
        if (run.key != "gradient-descent" && run.key != "momentum" && run.key != "adam" &&
            run.key != "lbfgs" && run.key != "newton") {
            continue;
        }
        plot::Series series{.label = run.label, .color = color_of(run.key)};
        // Up to the step that reaches the target: after it, the path only circles the minimum.
        const std::optional<Index> reached = steps_to(run, target);
        std::vector<std::array<double, 2>> path = run.path;
        if (reached) {
            path.resize(*reached + 1);
        }
        for (const auto& [x, y] : thinned(path, 600)) {
            series.x.push_back(x);
            series.y.push_back(y);
        }
        paths.series.push_back(std::move(series));
    }
    paths.width = 600;
    paths.height = 440;
    save_figure(options.figures_directory, file_prefix + "_paths.svg", paths);
    save_figure(options.figures_directory, file_prefix + "_sensitivity.svg",
                sensitivity_figure(comparison, steps, target,
                                   std::format("{}: steps to f < {:.0e}", surface.title, target),
                                   "steps to the target"));
}

// ---- Logistic regression on data -------------------------------------------------------------

struct DataProblem {
    std::string description;
    Index epochs;
    double target;
    double l2;
    double smallest_learning_rate;
    double largest_learning_rate;
    Index rates_per_decade;
};

template <InputBatch Batch>
Run first_order_on_data(const data::BasicDataset<Batch>& data, std::string_view key,
                        double learning_rate, Index epochs, const OptimizersOptions& options,
                        double l2, double minimum) {
    const auto optimizer = optimizer::make_optimizer(key, static_cast<Scalar>(learning_rate));
    Run run{.key = std::string{key}, .label = optimizer->name(), .learning_rate = learning_rate};
    neural_network::Dense layer(data.features(), 1);
    const auto l2_regularization = static_cast<Scalar>(l2);
    run.values.push_back(models::logistic_objective(layer, data, l2_regularization) - minimum);
    run.seconds.push_back(0);
    double seconds = 0;
    for (Index epoch = 1; epoch <= epochs; ++epoch) {
        // One epoch at a time, so that a diverging run stops early. The optimizer keeps its
        // state between the calls; the seed changes so that every epoch shuffles differently.
        const double value = models::train_logistic_regression(
            layer, data, *optimizer,
            {.epochs = 1,
             .batch_size = options.batch_size,
             .l2_regularization = l2_regularization,
             .seed = options.seed + epoch},
            [&](const models::OptimizationReport& report) { seconds += report.seconds; });
        if (!std::isfinite(value) || value > 100) {
            run.diverged = true;
            break;
        }
        run.values.push_back(value - minimum);
        run.seconds.push_back(seconds);
    }
    return run;
}

template <InputBatch Batch>
/// Up to `evaluations` evaluations, each a pass over the data, as many as the epochs of the
/// first-order methods.
Run lbfgs_on_data(const data::BasicDataset<Batch>& data, Index evaluations, Index history,
                  double l2, double minimum) {
    Run run{.key = "lbfgs", .label = "L-BFGS"};
    neural_network::Dense layer(data.features(), 1);
    const auto l2_regularization = static_cast<Scalar>(l2);
    run.values.push_back(models::logistic_objective(layer, data, l2_regularization) - minimum);
    run.seconds.push_back(0);
    run.evaluations.push_back(1);
    const auto start = Clock::now();
    (void)models::fit_logistic_lbfgs(
        layer, data, l2_regularization,
        {.history = history, .iterations = evaluations, .gradient_tolerance = 1e-10},
        [&](const optimizer::LbfgsReport& report) {
            if (report.evaluations > evaluations) {
                return; // past the budget
            }
            run.values.push_back(report.value - minimum);
            run.seconds.push_back(seconds_since(start));
            run.evaluations.push_back(report.evaluations);
        });
    return run;
}

template <InputBatch Batch>
void compare_on_data(const data::BasicDataset<Batch>& data, const DataProblem& problem,
                     const OptimizersOptions& options, double minimum, std::vector<Run> others,
                     const std::string& file_prefix) {
    const Index epochs = options.steps > 0 ? options.steps : problem.epochs;
    const double target = options.target > 0 ? options.target : problem.target;
    const std::vector<double> rates = learning_rate_grid(
        options.smallest_learning_rate > 0 ? options.smallest_learning_rate
                                           : problem.smallest_learning_rate,
        options.largest_learning_rate > 0 ? options.largest_learning_rate
                                          : problem.largest_learning_rate,
        options.rates_per_decade > 0 ? options.rates_per_decade : problem.rates_per_decade);
    std::cout << std::format(
        "Each first-order method tries {} learning rates from {} to {} for up to {} epochs{} and "
        "keeps the one that first gets within {:.0e} of the minimum.\n",
        rates.size(), format_rate(rates.front()), format_rate(rates.back()), epochs,
        options.batch_size > 0 ? std::format(" (batches of {})", options.batch_size)
                               : std::string{" (one step per epoch)"},
        target);
    const auto start = Clock::now();
    Comparison comparison;
    for (Index i = 0; i < 6; ++i) {
        std::vector<Run> runs;
        for (const double rate : rates) {
            runs.push_back(first_order_on_data(data, method_keys[i], rate, epochs, options,
                                               problem.l2, minimum));
        }
        comparison.best.push_back(best_run(runs, target, epochs));
        comparison.first_order.push_back(std::move(runs));
    }
    for (Run& run : others) {
        comparison.best.push_back(std::move(run));
    }
    std::cout << std::format("  ({} training runs in {:.1f} s)\n", 6 * rates.size(),
                             seconds_since(start));
    std::cout << "The gap is J minus its minimum. L-BFGS counts iterations (and its evaluations, "
                 "each one pass over the data); Newton counts iterations.\n";
    print_table(comparison, target, epochs, "epochs", true);

    if (options.figures_directory.empty()) {
        return;
    }
    // The gap against passes over the data (Newton's passes cost more: it is left out).
    plot::Figure loss;
    loss.title = std::format("{}: the gap to the minimum", problem.description);
    loss.x_axis = {.label = "passes over the data (epochs; L-BFGS: evaluations)"};
    loss.y_axis = {.label = "J - minimum", .logarithmic = true};
    plot::Figure time;
    time.title = std::format("{}: the gap against time", problem.description);
    time.x_axis = {.label = "seconds of training"};
    time.y_axis = {.label = "J - minimum", .logarithmic = true};
    for (const Run& run : comparison.best) {
        plot::Series by_pass{.label = run.label, .color = color_of(run.key)};
        plot::Series by_time{.label = run.label, .color = color_of(run.key)};
        for (Index i = 0; i < run.values.size(); ++i) {
            const double pass = run.evaluations.empty() ? static_cast<double>(i)
                                                        : static_cast<double>(run.evaluations[i]);
            if (pass > static_cast<double>(epochs)) {
                break;
            }
            by_pass.x.push_back(pass);
            by_pass.y.push_back(run.values[i]);
            by_time.x.push_back(run.seconds[i]);
            by_time.y.push_back(run.values[i]);
        }
        if (run.key != "newton") {
            loss.series.push_back(std::move(by_pass));
        }
        time.series.push_back(std::move(by_time));
    }
    for (plot::Figure* figure : {&loss, &time}) {
        figure->y_axis.min = target / 100;
        figure->width = 600;
        figure->height = 400;
    }
    save_figure(options.figures_directory, file_prefix + "_gap.svg", loss);
    save_figure(options.figures_directory, file_prefix + "_time.svg", time);
    save_figure(
        options.figures_directory, file_prefix + "_sensitivity.svg",
        sensitivity_figure(comparison, epochs, std::nullopt,
                           std::format("{}: the gap after {} epochs", problem.description, epochs),
                           "J - minimum after the last epoch"));
}

void compare_on_tumors(const OptimizersOptions& options) {
    const data::Dataset raw = data::load_breast_cancer(find_data_file(breast_cancer_data_file));
    const data::Dataset dataset =
        options.standardize ? data::Dataset{.inputs = data::standardize(
                                                raw.inputs, data::fit_standardization(raw.inputs)),
                                            .targets = raw.targets}
                            : raw;
    const DataProblem problem{.description = options.standardize ? "Tumors, standardized"
                                                                 : "Tumors, as measured",
                              .epochs = 1000,
                              .target = 1e-4,
                              .l2 = options.l2 >= 0 ? options.l2 : 1e-3,
                              .smallest_learning_rate = 1e-7,
                              .largest_learning_rate = 10,
                              .rates_per_decade = 4};
    std::cout << std::format("Logistic regression on {} tumors, {} features {}, L2 {}: minimize\n"
                             "  J = mean cross-entropy + {} * (sum of squared weights)\n",
                             dataset.size(), dataset.features(),
                             options.standardize ? "standardized"
                                                 : "as measured (not standardized)",
                             problem.l2, problem.l2);
    std::cout << std::format("  largest eigenvalue of [X 1]^T [X 1] / N: {:.4g}\n",
                             models::largest_input_eigenvalue(dataset.inputs));

    std::vector<Run> others;
    Run newton{.key = "newton", .label = "Newton"};
    neural_network::Dense layer(dataset.features(), 1);
    const auto l2 = static_cast<Scalar>(problem.l2);
    newton.values.push_back(models::logistic_objective(layer, dataset, l2));
    newton.seconds.push_back(0);
    const auto start = Clock::now();
    (void)models::fit_logistic_newton(layer, dataset, l2,
                                      {.iterations = 100, .gradient_tolerance = 1e-12},
                                      [&](const models::NewtonReport& report) {
                                          newton.values.push_back(report.value);
                                          newton.seconds.push_back(seconds_since(start));
                                      });
    // In double precision, before the weights are rounded to float.
    const double minimum = newton.values.back();
    std::cout << std::format("The minimum by Newton's method: J = {:.10f} after {} iterations "
                             "({:.3f} s)\n",
                             minimum, newton.values.size() - 1, newton.seconds.back());
    for (double& value : newton.values) {
        value -= minimum;
    }
    others.push_back(lbfgs_on_data(dataset, options.steps > 0 ? options.steps : problem.epochs,
                                   options.history, problem.l2, minimum));
    others.push_back(std::move(newton));
    compare_on_data(
        dataset, problem, options, minimum, std::move(others),
        std::format("optimizers_tumors{}{}", options.standardize ? "_standardized" : "",
                    options.batch_size > 0 ? std::format("_batch{}", options.batch_size) : ""));
}

void compare_on_reviews(const OptimizersOptions& options) {
    const auto start = Clock::now();
    const data::MovieReviews reviews =
        data::read_movie_reviews(options.data_directory + "/train.tsv");
    const models::TextFeatures features{.weighting = text::WordWeighting::presence,
                                        .word_pairs = false};
    std::vector<text::Document> documents;
    documents.reserve(reviews.size());
    for (const std::string& review : reviews.texts) {
        documents.push_back(models::text_document(review, features));
    }
    const text::Vocabulary vocabulary =
        text::Vocabulary::build(documents, {.minimum_documents = 5, .maximum_size = 0});
    const data::SparseDataset dataset{
        .inputs = text::bag_of_words(documents, vocabulary, features.weighting),
        .targets = reviews.targets};
    documents.clear();
    const DataProblem problem{.description = "Movie reviews",
                              .epochs = 100,
                              .target = 1e-3,
                              .l2 = options.l2 >= 0 ? options.l2 : 1e-4,
                              .smallest_learning_rate = 1e-3,
                              .largest_learning_rate = 10,
                              .rates_per_decade = 2};
    std::cout << std::format(
        "Logistic regression on {} movie reviews, {} words (present or not), L2 {} ({:.1f} s to "
        "read them)\n",
        dataset.size(), dataset.features(), problem.l2, seconds_since(start));

    // The reference: L-BFGS for many more iterations than any comparison runs.
    const auto lbfgs_start = Clock::now();
    neural_network::Dense layer(dataset.features(), 1);
    Index iterations = 0;
    double minimum = 0; // in double precision, before the weights are rounded to float
    (void)models::fit_logistic_lbfgs(
        layer, dataset, static_cast<Scalar>(problem.l2),
        {.history = 10, .iterations = 2000, .gradient_tolerance = 1e-9},
        [&](const optimizer::LbfgsReport& report) {
            iterations = report.iteration;
            minimum = report.value;
        });
    std::cout << std::format("The minimum by L-BFGS: J = {:.10f} after {} iterations ({:.1f} s)\n",
                             minimum, iterations, seconds_since(lbfgs_start));
    std::vector<Run> others;
    others.push_back(lbfgs_on_data(dataset, options.steps > 0 ? options.steps : problem.epochs,
                                   options.history, problem.l2, minimum));
    compare_on_data(
        dataset, problem, options, minimum, std::move(others),
        std::format("optimizers_reviews{}",
                    options.batch_size > 0 ? std::format("_batch{}", options.batch_size) : ""));
}

void compare_optimizers(const OptimizersOptions& options) {
    const auto start = Clock::now();
    if (options.problem == "valley") {
        compare_on_surface(valley(), options, "optimizers_valley");
    } else if (options.problem == "tilted-valley") {
        compare_on_surface(tilted_valley(), options, "optimizers_tilted_valley");
    } else if (options.problem == "rosenbrock") {
        compare_on_surface(rosenbrock(), options, "optimizers_rosenbrock");
    } else if (options.problem == "tumors") {
        compare_on_tumors(options);
    } else {
        compare_on_reviews(options);
    }
    std::cout << std::format("Done in {:.1f} s\n", seconds_since(start));
}

} // namespace

void register_optimizers_command(CLI::App& app) {
    auto options = std::make_shared<OptimizersOptions>();
    auto* command = app.add_subcommand(
        "optimizers", "Compare gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam, "
                      "L-BFGS and Newton's method on one problem");
    command
        ->add_option("--problem", options->problem,
                     "valley (a narrow quadratic), tilted-valley (the same turned by 20 degrees), "
                     "rosenbrock, tumors (breast cancer) or reviews "
                     "(IMDB)")
        ->check(CLI::IsMember({"valley", "tilted-valley", "rosenbrock", "tumors", "reviews"}))
        ->capture_default_str();
    command
        ->add_option("--steps,--epochs", options->steps,
                     "The budget: steps (valley, rosenbrock) or epochs (tumors, reviews); "
                     "default 1000, 20000, 1000, 100")
        ->check(CLI::PositiveNumber);
    command
        ->add_option("--target", options->target,
                     "Reach f (or J minus its minimum) at most this; default 1e-6, 1e-6, 1e-4, "
                     "1e-3")
        ->check(CLI::PositiveNumber);
    command->add_option("--l2", options->l2, "L2 regularization (tumors 0.001, reviews 0.0001)")
        ->check(CLI::NonNegativeNumber);
    command
        ->add_option("--batch-size", options->batch_size,
                     "Samples per step for the first-order methods (default: all)")
        ->check(CLI::PositiveNumber);
    command->add_flag("--standardize", options->standardize,
                      "tumors: standardize the features first");
    command
        ->add_option("--smallest-learning-rate", options->smallest_learning_rate,
                     "The learning rates tried start here")
        ->check(CLI::PositiveNumber);
    command
        ->add_option("--largest-learning-rate", options->largest_learning_rate, "... and end here")
        ->check(CLI::PositiveNumber);
    command
        ->add_option("--rates-per-decade", options->rates_per_decade,
                     "Learning rates tried per factor of 10")
        ->check(CLI::PositiveNumber);
    command
        ->add_option("--data", options->data_directory,
                     "reviews: folder with train.tsv (bash scripts/download_imdb.sh)")
        ->capture_default_str();
    command->add_option("--history", options->history, "L-BFGS: how many recent steps it remembers")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--seed", options->seed, "Random seed for the mini-batches")
        ->capture_default_str();
    command->add_option("--figures-directory", options->figures_directory,
                        "Also draw the paths, the gaps and the learning rates here");
    command->callback([options] { compare_optimizers(*options); });
}

} // namespace dl::cli
