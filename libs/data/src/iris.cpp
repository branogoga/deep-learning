#include "dl/data/iris.hpp"

#include <format>
#include <stdexcept>
#include <string>

namespace dl::data {

namespace {

IrisSpecies parse_species(const std::string& text, Index row) {
    for (Index species = 0; species < iris_species_names.size(); ++species) {
        if (text == std::format("Iris-{}", iris_species_names[species])) {
            return static_cast<IrisSpecies>(species);
        }
    }
    throw std::invalid_argument(std::format("iris row {}: unknown species '{}'", row, text));
}

bool is_positive(IrisTask task, IrisSpecies species) {
    switch (task) {
    case IrisTask::setosa:
        return species == IrisSpecies::setosa;
    case IrisTask::virginica:
        return species == IrisSpecies::virginica;
    case IrisTask::versicolor:
        return species == IrisSpecies::versicolor;
    }
    return false;
}

} // namespace

Iris iris_from_rows(const CsvRows& rows) {
    Iris iris{.measurements = Tensor({rows.size(), iris_features.size()}), .species = {}};
    for (Index row = 0; row < rows.size(); ++row) {
        if (rows[row].size() != iris_features.size() + 1) {
            throw std::invalid_argument(std::format("iris row {}: {} fields, expected {}", row + 1,
                                                    rows[row].size(), iris_features.size() + 1));
        }
        for (Index feature = 0; feature < iris_features.size(); ++feature) {
            iris.measurements(row, feature) = parse_csv_number(rows[row][feature], row + 1);
        }
        iris.species.push_back(parse_species(rows[row].back(), row + 1));
    }
    return iris;
}

Iris load_iris(const std::filesystem::path& path) {
    return iris_from_rows(read_csv(path));
}

std::string_view iris_task_name(IrisTask task) {
    switch (task) {
    case IrisTask::setosa:
        return "setosa";
    case IrisTask::virginica:
        return "virginica";
    case IrisTask::versicolor:
        return "versicolor";
    }
    return "unknown";
}

IrisTask parse_iris_task(std::string_view name) {
    for (const IrisTask task : {IrisTask::setosa, IrisTask::virginica, IrisTask::versicolor}) {
        if (name == iris_task_name(task)) {
            return task;
        }
    }
    throw std::invalid_argument(std::format(
        "unknown iris task '{}' (expected setosa, virginica or versicolor)", std::string{name}));
}

Dataset iris_task_dataset(const Iris& iris, IrisTask task, std::vector<Index>* rows) {
    std::vector<Index> kept;
    for (Index row = 0; row < iris.species.size(); ++row) {
        if (task != IrisTask::virginica || iris.species[row] != IrisSpecies::setosa) {
            kept.push_back(row);
        }
    }
    const Index features = iris_features.size();
    Dataset dataset{.inputs = Tensor({kept.size(), features}), .targets = Tensor({kept.size(), 1})};
    for (Index sample = 0; sample < kept.size(); ++sample) {
        for (Index feature = 0; feature < features; ++feature) {
            dataset.inputs(sample, feature) = iris.measurements(kept[sample], feature);
        }
        dataset.targets(sample, 0) = is_positive(task, iris.species[kept[sample]]) ? 1.0F : 0.0F;
    }
    if (rows != nullptr) {
        *rows = std::move(kept);
    }
    return dataset;
}

} // namespace dl::data
