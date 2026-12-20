#include <exception>
#include <iostream>

#include <CLI/CLI.hpp>

#include "commands/neuron.hpp"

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

    // Each stage registers its own `train|predict|export <model>` subcommands.
    dl::cli::register_neuron_commands(*train, *predict, *exporter);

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
