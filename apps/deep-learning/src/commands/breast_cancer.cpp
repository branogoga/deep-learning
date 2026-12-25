#include "commands/breast_cancer.hpp"

#include <format>
#include <memory>
#include <string>

#include "commands/classification_report.hpp"
#include "commands/figures.hpp"
#include "dl/data/breast_cancer.hpp"
#include "dl/models/classification_metrics.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

ClassificationProblem breast_cancer_problem(const std::filesystem::path& path) {
    ClassificationProblem problem{.title = "Breast cancer: malignant or benign?",
                                  .positive_name = "malignant",
                                  .negative_name = "benign",
                                  .sample_noun = "tumors",
                                  .feature_names = {},
                                  .dataset = data::load_breast_cancer(path),
                                  .file_rows = {}};
    for (Index feature = 0; feature < data::breast_cancer_feature_count; ++feature) {
        problem.feature_names.push_back(data::breast_cancer_feature_name(feature));
    }
    for (Index row = 0; row < problem.dataset.size(); ++row) {
        problem.file_rows.push_back(row + 1);
    }
    return problem;
}

} // namespace

void register_breast_cancer_commands(CLI::App& train) {
    struct Options {
        std::string data{"data/breast_cancer/wdbc.data"};
        ClassificationOptions classification{};
    };
    auto options = std::make_shared<Options>();
    auto* command = train.add_subcommand(
        "breast-cancer", "Tell malignant from benign tumors with logistic regression");
    command
        ->add_option("--data", options->data, "wdbc.data (bash scripts/download_breast_cancer.sh)")
        ->check(CLI::ExistingFile)
        ->capture_default_str();
    add_classification_options(*command, options->classification);
    command->callback([options] {
        run_classification(breast_cancer_problem(options->data), options->classification);
    });
}

void generate_breast_cancer_figures(const std::filesystem::path& directory,
                                    const std::filesystem::path& data) {
    const ClassificationResult result =
        run_classification(breast_cancer_problem(data), ClassificationOptions{}, false);
    plot::Series curve{.label = "logistic regression (test set)", .color = plot::colors::series[0]};
    for (const models::RocPoint& point :
         models::roc_curve(result.test_probabilities, result.test.targets)) {
        curve.x.push_back(point.false_positive_rate);
        curve.y.push_back(point.true_positive_rate);
    }
    plot::Series marks{.label = "thresholds 0.9, 0.5, 0.1",
                       .style = plot::SeriesStyle::points,
                       .color = plot::colors::series[1]};
    for (const Scalar threshold : {0.9F, 0.5F, 0.1F}) {
        const models::ConfusionMatrix matrix =
            models::confusion_matrix(result.test_probabilities, result.test.targets, threshold);
        marks.x.push_back(1.0 - matrix.specificity());
        marks.y.push_back(matrix.recall());
    }
    save_figure(
        directory, "breast_cancer_roc.svg",
        {.title = "Breast cancer: ROC curve on the test set",
         .x_axis = {.label = "false positive rate (benign called malignant)", .min = 0, .max = 1},
         .y_axis = {.label = "true positive rate (malignant found)", .min = 0, .max = 1},
         .series = {std::move(curve),
                    std::move(marks),
                    {.label = "guessing",
                     .x = {0, 1},
                     .y = {0, 1},
                     .style = plot::SeriesStyle::dashed_line,
                     .color = plot::colors::text_secondary}}});
}

} // namespace dl::cli
