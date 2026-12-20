#include <exception>
#include <iostream>

#include <CLI/CLI.hpp>

#include "commands/neuron.hpp"

int main(int argc, char** argv) {
    CLI::App app{"dl - neural networks from scratch, from a single neuron to U-Net"};
    app.require_subcommand(1);

    auto* train = app.add_subcommand("train", "Train a model");
    auto* predict = app.add_subcommand("predict", "Run a trained model");
    train->require_subcommand(1);
    predict->require_subcommand(1);

    // Each stage registers its own `train <model>` / `predict <model>` subcommands.
    dl::cli::register_neuron_commands(*train, *predict);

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
