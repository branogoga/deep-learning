#include "commands/figures.hpp"

#include <cstdint>
#include <format>
#include <iostream>
#include <memory>

#include "commands/breast_cancer.hpp"
#include "commands/clusters.hpp"
#include "commands/housing_figures.hpp"
#include "commands/iris.hpp"
#include "commands/logistic_figures.hpp"
#include "commands/polynomial_figures.hpp"

namespace dl::cli {

void save_figure(const std::filesystem::path& directory, const std::string& name,
                 const plot::Figure& figure) {
    const std::filesystem::path path = directory / name;
    plot::save_svg(path, figure);
    std::cout << std::format("  {}\n", path.string());
}

void register_figures_command(CLI::App& app) {
    struct Options {
        std::string output_directory{"docs/images"};
        std::string housing_data{"data/california_housing/cal_housing.data"};
        std::string iris_data{"data/iris/iris.data"};
        std::string breast_cancer_data{"data/breast_cancer/wdbc.data"};
        std::uint64_t seed{42};
    };
    auto options = std::make_shared<Options>();
    auto* command =
        app.add_subcommand("figures", "Regenerate the SVG figures of the documentation");
    command
        ->add_option("-o,--output-directory", options->output_directory,
                     "Directory for the SVG files")
        ->capture_default_str();
    command
        ->add_option("--housing-data", options->housing_data,
                     "cal_housing.data for the house price figures (skipped if missing)")
        ->capture_default_str();
    command
        ->add_option("--iris-data", options->iris_data,
                     "iris.data for the iris figure (skipped if missing)")
        ->capture_default_str();
    command
        ->add_option("--breast-cancer-data", options->breast_cancer_data,
                     "wdbc.data for the breast cancer figure (skipped if missing)")
        ->capture_default_str();
    command->add_option("--seed", options->seed, "Random seed")->capture_default_str();
    command->callback([options] {
        std::filesystem::create_directories(options->output_directory);
        std::cout << std::format("Writing figures (seed {}):\n", options->seed);
        generate_polynomial_figures(options->output_directory, options->seed);
        generate_logistic_figures(options->output_directory, options->seed);
        generate_clusters_figures(options->output_directory, options->seed);
        const auto with_data = [](const std::string& path, const char* what, const char* script,
                                  const auto& generate) {
            if (std::filesystem::exists(path)) {
                generate();
            } else {
                std::cout << std::format("  skipped the {} figures: {} not found (run bash "
                                         "scripts/{})\n",
                                         what, path, script);
            }
        };
        with_data(options->iris_data, "iris", "download_iris.sh",
                  [&] { generate_iris_figures(options->output_directory, options->iris_data); });
        with_data(options->breast_cancer_data, "breast cancer", "download_breast_cancer.sh", [&] {
            generate_breast_cancer_figures(options->output_directory, options->breast_cancer_data);
        });
        if (std::filesystem::exists(options->housing_data)) {
            generate_housing_figures(options->output_directory, options->housing_data,
                                     options->seed);
        } else {
            std::cout << std::format("  skipped the house price figures: {} not found (run bash "
                                     "scripts/download_california_housing.sh)\n",
                                     options->housing_data);
        }
    });
}

} // namespace dl::cli
