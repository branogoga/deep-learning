#include "commands/correlations.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands/data_files.hpp"
#include "dl/data/breast_cancer.hpp"
#include "dl/data/correlation.hpp"
#include "dl/data/iris.hpp"
#include "dl/tensor/eigen_decomposition.hpp"
#include "dl/tensor/sparse_matrix.hpp"

namespace dl::cli {

namespace {

struct CorrelationOptions {
    Index shown{10}; ///< how many pairs, features and eigenvalues to list for big datasets
};

/// The rows of `inputs` whose `keep` is true.
Tensor keep_rows(const Tensor& inputs, const std::vector<bool>& keep) {
    std::vector<Index> rows;
    for (Index row = 0; row < keep.size(); ++row) {
        if (keep[row]) {
            rows.push_back(row);
        }
    }
    return select_rows(inputs, rows);
}

void print_matrix(const std::vector<std::string>& names, const Tensor& pearson,
                  const Tensor& spearman) {
    std::cout << "Correlations (Pearson above the diagonal, Spearman on ranks below):\n";
    std::cout << std::format("  {:<20}", "");
    for (const std::string& name : names) {
        std::cout << std::format("{:>14}", name);
    }
    std::cout << '\n';
    for (Index row = 0; row < names.size(); ++row) {
        std::cout << std::format("  {:<20}", names[row]);
        for (Index column = 0; column < names.size(); ++column) {
            const Scalar value = row == column  ? Scalar{1}
                                 : row < column ? pearson(row, column)
                                                : spearman(row, column);
            std::cout << std::format("{:>14}", std::format("{:+.3f}", value));
        }
        std::cout << '\n';
    }
}

void print_strongest_pairs(const std::vector<std::string>& names, const Tensor& pearson,
                           const Tensor& spearman, Index shown) {
    struct Pair {
        Index first;
        Index second;
    };
    std::vector<Pair> pairs;
    Index above_09 = 0;
    Index above_07 = 0;
    for (Index first = 0; first < names.size(); ++first) {
        for (Index second = first + 1; second < names.size(); ++second) {
            pairs.push_back({first, second});
            const Scalar size = std::abs(pearson(first, second));
            above_09 += size > Scalar{0.9F} ? 1 : 0;
            above_07 += size > Scalar{0.7F} ? 1 : 0;
        }
    }
    std::ranges::stable_sort(pairs, [&](const Pair& a, const Pair& b) {
        return std::abs(pearson(a.first, a.second)) > std::abs(pearson(b.first, b.second));
    });
    std::cout << std::format("Correlations: {} pairs, {} with |r| > 0.9, {} with |r| > 0.7. "
                             "Strongest:\n",
                             pairs.size(), above_09, above_07);
    std::cout << std::format("  {:<58}{:>9}{:>11}\n", "", "Pearson", "Spearman");
    for (Index i = 0; i < std::min(shown, pairs.size()); ++i) {
        const Pair& pair = pairs[i];
        std::cout << std::format("  {:<58}{:>+9.3f}{:>+11.3f}\n",
                                 std::format("{} ~ {}", names[pair.first], names[pair.second]),
                                 pearson(pair.first, pair.second),
                                 spearman(pair.first, pair.second));
    }
}

void print_r_squared(const std::vector<std::string>& names, const std::vector<double>& r_squared,
                     Index shown) {
    std::vector<Index> order(names.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::stable_sort(order, [&](Index a, Index b) { return r_squared[a] > r_squared[b]; });
    std::cout << "Each feature predicted from all the others (R^2 of the best linear fit; "
                 "VIF = 1 / (1 - R^2)):\n";
    std::cout << std::format("  {:<30}{:>10}{:>12}\n", "feature", "R^2", "VIF");
    const auto print_row = [&](Index feature) {
        const double r2 = r_squared[feature];
        std::cout << std::format("  {:<30}{:>10.4f}{:>12}\n", names[feature], r2,
                                 r2 >= 1.0 ? std::string{"infinite"}
                                           : std::format("{:.1f}", 1.0 / (1.0 - r2)));
    };
    const bool shorten = names.size() > shown + 3;
    for (Index i = 0; i < (shorten ? shown : names.size()); ++i) {
        print_row(order[i]);
    }
    if (shorten) {
        std::cout << "  ...\n";
        for (Index i = names.size() - 3; i < names.size(); ++i) {
            print_row(order[i]);
        }
    }
}

void print_eigenvalues(const std::vector<std::string>& names, const EigenDecomposition& eigen,
                       Index shown) {
    const double total = std::accumulate(eigen.values.begin(), eigen.values.end(), 0.0);
    std::cout << std::format("Eigenvalues of the correlation matrix (the spread along each "
                             "direction; they add up to {}):\n",
                             names.size());
    std::cout << std::format("  {:>3}{:>12}{:>8}{:>12}   {}\n", "", "eigenvalue", "share",
                             "cumulative", "direction (largest parts)");
    double cumulative = 0;
    const bool shorten = names.size() > shown + 2;
    for (Index k = 0; k < eigen.values.size(); ++k) {
        cumulative += eigen.values[k];
        if (shorten && k >= shown && k + 2 < eigen.values.size()) {
            if (k == shown) {
                std::cout << "  ...\n";
            }
            continue;
        }
        std::vector<Index> parts(names.size());
        std::iota(parts.begin(), parts.end(), Index{0});
        std::ranges::stable_sort(parts, [&](Index a, Index b) {
            return std::abs(eigen.vectors[k][a]) > std::abs(eigen.vectors[k][b]);
        });
        std::string direction;
        for (Index i = 0; i < std::min<Index>(3, parts.size()); ++i) {
            direction += std::format("{}{:+.2f} {}", i == 0 ? "" : ", ", eigen.vectors[k][parts[i]],
                                     names[parts[i]]);
        }
        std::cout << std::format("  {:>3}{:>12.5f}{:>8}{:>12}   {}\n", k + 1, eigen.values[k],
                                 std::format("{:.1f}%", 100.0 * eigen.values[k] / total),
                                 std::format("{:.1f}%", 100.0 * cumulative / total), direction);
    }
    Index needed = 0;
    for (double sum = 0; needed < eigen.values.size() && sum < 0.95 * total; ++needed) {
        sum += eigen.values[needed];
    }
    std::cout << std::format("  {} of {} directions hold 95% of the spread; largest / smallest "
                             "eigenvalue {:.4g}\n",
                             needed, names.size(), eigen.values.front() / eigen.values.back());
}

void print_feature_dependence(const std::string& title, const std::vector<std::string>& names,
                              const Tensor& inputs, const CorrelationOptions& options) {
    std::cout << std::format("{}: {} samples, {} features\n", title, inputs.dim(0), names.size());
    const Tensor pearson = data::correlation_matrix(inputs);
    const Tensor spearman = data::rank_correlation_matrix(inputs);
    if (names.size() <= 6) {
        print_matrix(names, pearson, spearman);
    } else {
        print_strongest_pairs(names, pearson, spearman, options.shown);
    }
    const EigenDecomposition eigen = symmetric_eigen_decomposition(pearson);
    print_r_squared(names, data::r_squared_from_others(eigen), options.shown);
    print_eigenvalues(names, eigen, options.shown);
}

} // namespace

void register_correlations_command(CLI::App& app) {
    auto* correlations =
        app.add_subcommand("correlations", "How the features of a dataset depend on each other");
    correlations->require_subcommand(1);

    struct IrisOptions {
        std::string data{iris_data_file};
        std::string species;
        CorrelationOptions correlation{};
    };
    auto iris_options = std::make_shared<IrisOptions>();
    auto* iris = correlations->add_subcommand("iris", "The four measurements of the flowers");
    iris->add_option("--data", iris_options->data, "iris.data")->capture_default_str();
    iris->add_option("--species", iris_options->species,
                     "Only the flowers of one species (setosa, versicolor, virginica)")
        ->check(CLI::IsMember({"setosa", "versicolor", "virginica"}));
    iris->callback([iris_options] {
        const data::Iris flowers = data::load_iris(find_data_file(iris_options->data));
        std::vector<std::string> names;
        for (const std::string_view feature : data::iris_features) {
            names.emplace_back(feature);
        }
        std::vector<bool> keep(flowers.species.size(), true);
        std::string title = "Iris, all species";
        if (!iris_options->species.empty()) {
            for (Index row = 0; row < keep.size(); ++row) {
                keep[row] = data::iris_species_names[static_cast<Index>(flowers.species[row])] ==
                            iris_options->species;
            }
            title = std::format("Iris, {} only", iris_options->species);
        }
        print_feature_dependence(title, names, keep_rows(flowers.measurements, keep),
                                 iris_options->correlation);
    });

    struct BreastCancerOptions {
        std::string data{breast_cancer_data_file};
        std::string diagnosis;
        CorrelationOptions correlation{};
    };
    auto cancer_options = std::make_shared<BreastCancerOptions>();
    auto* cancer = correlations->add_subcommand("breast-cancer", "The 30 features of the tumors");
    cancer->add_option("--data", cancer_options->data, "wdbc.data")->capture_default_str();
    cancer
        ->add_option("--diagnosis", cancer_options->diagnosis,
                     "Only the malignant or only the benign tumors")
        ->check(CLI::IsMember({"malignant", "benign"}));
    cancer
        ->add_option("--shown", cancer_options->correlation.shown,
                     "How many pairs, features and eigenvalues to list")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    cancer->callback([cancer_options] {
        const data::Dataset tumors = data::load_breast_cancer(find_data_file(cancer_options->data));
        std::vector<std::string> names;
        for (Index feature = 0; feature < data::breast_cancer_feature_count; ++feature) {
            names.push_back(data::breast_cancer_feature_name(feature));
        }
        std::vector<bool> keep(tumors.size(), true);
        std::string title = "Breast cancer, all tumors";
        if (!cancer_options->diagnosis.empty()) {
            const bool malignant = cancer_options->diagnosis == "malignant";
            for (Index row = 0; row < keep.size(); ++row) {
                keep[row] = (tumors.targets[row] >= Scalar{0.5F}) == malignant;
            }
            title = std::format("Breast cancer, {} only", cancer_options->diagnosis);
        }
        print_feature_dependence(title, names, keep_rows(tumors.inputs, keep),
                                 cancer_options->correlation);
    });
}

} // namespace dl::cli
