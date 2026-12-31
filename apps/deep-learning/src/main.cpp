#include <exception>
#include <iostream>

#include <CLI/CLI.hpp>

#include "commands/benchmark.hpp"
#include "commands/breast_cancer.hpp"
#include "commands/clusters.hpp"
#include "commands/correlations.hpp"
#include "commands/dense.hpp"
#include "commands/eigenfaces.hpp"
#include "commands/figures.hpp"
#include "commands/housing.hpp"
#include "commands/iris.hpp"
#include "commands/logistic.hpp"
#include "commands/optimizers.hpp"
#include "commands/polynomial.hpp"
#include "commands/sentiment.hpp"
#include "commands/separability.hpp"
#include "commands/spoken_word.hpp"

int main(int argc, char** argv) {
    CLI::App app{
        "deep-learning (alias: dl) - neural networks from scratch, from a single neuron to U-Net"};
    app.require_subcommand(1);

    auto* train = app.add_subcommand("train", "Train a model");
    auto* predict = app.add_subcommand("predict", "Run a trained model");
    auto* exporter = app.add_subcommand("export", "Export a trained model to ONNX");
    for (auto* command : {train, predict, exporter}) {
        command->require_subcommand(1);
    }

    // Each model registers its own `train|predict|export <model>` subcommands.
    dl::cli::register_dense_commands(*train, *predict, *exporter);
    dl::cli::register_logistic_commands(*train, *predict, *exporter);
    dl::cli::register_clusters_commands(*train);
    dl::cli::register_iris_commands(*train);
    dl::cli::register_breast_cancer_commands(*train);
    dl::cli::register_sentiment_commands(*train, *predict);
    dl::cli::register_spoken_word_commands(app, *train, *predict);
    dl::cli::register_eigenfaces_commands(*train, *predict);
    dl::cli::register_separability_commands(*train);
    dl::cli::register_polynomial_commands(*train);
    dl::cli::register_housing_commands(*train);
    dl::cli::register_optimizers_command(app);
    dl::cli::register_correlations_command(app);
    dl::cli::register_benchmark_command(app);
    dl::cli::register_figures_command(app);

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        return app.exit(e);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
