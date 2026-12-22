#include "commands/housing_figures.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

#include "commands/figures.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/california_housing.hpp"
#include "dl/data/split.hpp"
#include "dl/models/least_squares.hpp"
#include "dl/models/linear_regression.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

constexpr Index kShownDistricts = 500; // more points only hide each other (and bloat the SVG)

/// The first kShownDistricts samples of a random order.
data::Dataset sample(const data::Dataset& dataset, RandomNumberGenerator& random_number_generator) {
    std::vector<Index> order(dataset.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::shuffle(order, random_number_generator.engine());
    order.resize(std::min(kShownDistricts, order.size()));
    return data::select_samples(dataset, order);
}

std::vector<double> values(const Tensor& tensor, Index column = 0) {
    std::vector<double> result;
    for (Index i = 0; i < tensor.dim(0); ++i) {
        result.push_back(tensor(i, column));
    }
    return result;
}

} // namespace

void generate_housing_figures(const std::filesystem::path& directory,
                              const std::filesystem::path& data, std::uint64_t seed) {
    // The same split as `train housing --seed`.
    const data::Dataset dataset = data::load_california_housing(data);
    RandomNumberGenerator random_number_generator{seed};
    const data::DatasetSplit split = data::split_dataset(dataset, 0.2F, random_number_generator);
    const models::LinearRegression model = models::fit_linear_regression(
        split.training, {.solver = models::Solver::normal_equation, .standardize = true});

    // 1. Median income against price, with the line of a one-feature model.
    {
        const data::Dataset shown = sample(split.training, random_number_generator);
        Tensor income({split.training.size(), 1});
        for (Index i = 0; i < split.training.size(); ++i) {
            income[i] = split.training.inputs(i, Index{0});
        }
        const neural_network::Dense line =
            models::fit_least_squares({.inputs = income, .targets = split.training.targets});
        const double slope = line.weight().value[0];
        const double intercept = line.bias().value[0];
        save_figure(directory, "housing_income_vs_value.svg",
                    {.title = "Median income and house value (500 districts)",
                     .x_axis = {.label = "median income ($10,000)", .min = 0, .max = 15},
                     .y_axis = {.label = "median house value ($100,000)", .min = 0, .max = 6},
                     .series = {{.label = "districts",
                                 .x = values(shown.inputs, 0),
                                 .y = values(shown.targets),
                                 .style = plot::SeriesStyle::points,
                                 .color = plot::colors::series[0]},
                                {.label = "least squares line",
                                 .x = {0.0, 15.0},
                                 .y = {intercept, intercept + 15 * slope},
                                 .color = plot::colors::series[1]}}});
    }

    // 2. Predicted against actual price on test districts.
    {
        const data::Dataset shown = sample(split.test, random_number_generator);
        save_figure(directory, "housing_predicted_vs_actual.svg",
                    {.title = "Linear model on test districts (500 of 4,128)",
                     .x_axis = {.label = "actual value ($100,000)", .min = 0, .max = 6},
                     .y_axis = {.label = "predicted value ($100,000)", .min = -1, .max = 7},
                     .series = {{.label = "perfect prediction",
                                 .x = {0.0, 6.0},
                                 .y = {0.0, 6.0},
                                 .style = plot::SeriesStyle::dashed_line,
                                 .color = plot::colors::text_secondary},
                                {.label = "test districts",
                                 .x = values(shown.targets),
                                 .y = values(model.layer.forward(shown.inputs)),
                                 .style = plot::SeriesStyle::points,
                                 .color = plot::colors::series[0]}}});
    }

    // 3. Gradient descent on raw and on standardized inputs.
    {
        constexpr Index epochs = 1000;
        const neural_network::Dense exact = models::fit_least_squares(split.training);
        const double minimum = [&] {
            double sum = 0;
            const Tensor predictions = exact.forward(split.training.inputs);
            for (Index i = 0; i < predictions.size(); ++i) {
                const double error = predictions[i] - split.training.targets[i];
                sum += error * error;
            }
            return sum / static_cast<double>(predictions.size());
        }();
        plot::Figure figure{.title = "Gradient descent, 8 features, 16,512 districts",
                            .x_axis = {.label = "epoch", .min = 0, .max = epochs},
                            .y_axis = {.label = "training MSE above its minimum",
                                       .min = 1e-6,
                                       .max = 10,
                                       .logarithmic = true}};
        struct Run {
            const char* label;
            bool standardize;
            Scalar learning_rate;
        };
        std::size_t slot = 0;
        for (const Run run : {Run{"raw inputs, learning rate 2·10⁻⁷", false, 2e-7F},
                              Run{"standardized, learning rate 0.1", true, 0.1F}}) {
            plot::Series series{.label = run.label, .color = plot::colors::series[slot++]};
            (void)models::fit_linear_regression(
                split.training,
                {.solver = models::Solver::gradient_descent,
                 .standardize = run.standardize,
                 .training = {.epochs = epochs, .learning_rate = run.learning_rate}},
                [&](const models::EpochReport& report) {
                    series.x.push_back(static_cast<double>(report.epoch));
                    series.y.push_back(static_cast<double>(report.loss) - minimum);
                });
            figure.series.push_back(std::move(series));
        }
        save_figure(directory, "housing_gradient_descent.svg", figure);
    }
}

} // namespace dl::cli
