#include "commands/iris.hpp"

#include <format>
#include <memory>
#include <string>

#include "commands/classification_report.hpp"
#include "commands/data_files.hpp"
#include "commands/figures.hpp"
#include "dl/data/correlation.hpp"
#include "dl/data/iris.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

ClassificationProblem iris_problem(const data::Iris& iris, data::IrisTask task) {
    ClassificationProblem problem;
    std::vector<Index> rows;
    problem.dataset = data::iris_task_dataset(iris, task, &rows);
    for (const Index row : rows) {
        problem.file_rows.push_back(row + 1);
    }
    for (const std::string_view feature : data::iris_features) {
        problem.feature_names.push_back(std::format("{} (cm)", feature));
    }
    problem.sample_noun = "flowers";
    switch (task) {
    case data::IrisTask::setosa:
        problem.title = "Iris: setosa or not?";
        problem.positive_name = "setosa";
        problem.negative_name = "other";
        break;
    case data::IrisTask::virginica:
        problem.title = "Iris: virginica or versicolor?";
        problem.positive_name = "virginica";
        problem.negative_name = "versicolor";
        break;
    case data::IrisTask::versicolor:
        problem.title = "Iris: versicolor or not?";
        problem.positive_name = "versicolor";
        problem.negative_name = "other";
        break;
    }
    return problem;
}

} // namespace

void register_iris_commands(CLI::App& train) {
    struct Options {
        std::string data{iris_data_file};
        std::string task{"virginica"};
        ClassificationOptions classification{};
    };
    auto options = std::make_shared<Options>();
    auto* command =
        train.add_subcommand("iris", "Tell iris species apart with logistic regression");
    command
        ->add_option("--data", options->data, "iris.data, Fisher's 150 flowers (in the repository)")
        ->capture_default_str();
    command
        ->add_option("--task", options->task,
                     "setosa (or not), virginica (or versicolor), versicolor (or not)")
        ->check(CLI::IsMember({"setosa", "virginica", "versicolor"}))
        ->capture_default_str();
    add_classification_options(*command, options->classification);
    command->callback([options] {
        const data::Iris iris = data::load_iris(find_data_file(options->data));
        run_classification(iris_problem(iris, data::parse_iris_task(options->task)),
                           options->classification);
    });
}

void generate_iris_figures(const std::filesystem::path& directory,
                           const std::filesystem::path& data) {
    const data::Iris iris = data::load_iris(find_data_file(data));
    plot::Figure figure{.title = "Iris petals: three species",
                        .x_axis = {.label = "petal length (cm)", .min = 0, .max = 7},
                        .y_axis = {.label = "petal width (cm)", .min = 0, .max = 2.6}};
    for (Index species = 0; species < data::iris_species_names.size(); ++species) {
        plot::Series series{.label = std::string{data::iris_species_names[species]},
                            .style = plot::SeriesStyle::points,
                            .color = plot::colors::series[species]};
        for (Index row = 0; row < iris.species.size(); ++row) {
            if (static_cast<Index>(iris.species[row]) == species) {
                series.x.push_back(iris.measurements(row, 2));
                series.y.push_back(iris.measurements(row, 3));
            }
        }
        figure.series.push_back(std::move(series));
    }
    save_figure(directory, "iris_petals.svg", figure);

    // All four measurements, seen along their two directions of largest spread.
    const data::PrincipalComponents components = data::principal_components(iris.measurements);
    const Tensor scores = data::principal_component_scores(components, iris.measurements, 2);
    const auto& values = components.directions.values;
    plot::Figure principal{
        .title = "Iris: the first two principal components",
        .x_axis = {.label = std::format("component 1 ({:.1f}% of the spread)", 25 * values[0])},
        .y_axis = {.label = std::format("component 2 ({:.1f}% of the spread)", 25 * values[1])}};
    for (Index species = 0; species < data::iris_species_names.size(); ++species) {
        plot::Series series{.label = std::string{data::iris_species_names[species]},
                            .style = plot::SeriesStyle::points,
                            .color = plot::colors::series[species]};
        for (Index row = 0; row < iris.species.size(); ++row) {
            if (static_cast<Index>(iris.species[row]) == species) {
                series.x.push_back(scores(row, 0));
                series.y.push_back(scores(row, 1));
            }
        }
        principal.series.push_back(std::move(series));
    }
    save_figure(directory, "iris_principal_components.svg", principal);
}

} // namespace dl::cli
