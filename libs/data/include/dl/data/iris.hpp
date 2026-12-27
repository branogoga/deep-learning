#pragma once

#include <array>
#include <filesystem>
#include <string_view>
#include <vector>

#include "dl/data/csv.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

/// Fisher's iris flowers (1936; measured by Edgar Anderson): 50 flowers of each of three species,
/// four measurements each, in centimeters. iris.data from the UCI repository has one flower per
/// line: sepal length, sepal width, petal length, petal width, species ("Iris-setosa", ...).
enum class IrisSpecies { setosa, versicolor, virginica };

inline constexpr std::array<std::string_view, 3> iris_species_names{"setosa", "versicolor",
                                                                    "virginica"};
inline constexpr std::array<std::string_view, 4> iris_features{"sepal length", "sepal width",
                                                               "petal length", "petal width"};

struct Iris {
    Tensor measurements; ///< [flowers, 4], in cm, in the order of iris_features
    std::vector<IrisSpecies> species;
};

/// Throws std::invalid_argument for a row without 5 fields, a measurement that isn't a number or
/// an unknown species.
[[nodiscard]] Iris iris_from_rows(const CsvRows& rows);
/// Reads iris.data (in the repository: datasets/iris/iris.data).
[[nodiscard]] Iris load_iris(const std::filesystem::path& path);

/// The yes/no questions the chapter asks about the flowers.
enum class IrisTask {
    setosa,     ///< setosa (1) or one of the other two (0)? All flowers.
    virginica,  ///< virginica (1) or versicolor (0)? The 100 flowers of those two species.
    versicolor, ///< versicolor (1) or one of the other two (0)? All flowers.
};

[[nodiscard]] std::string_view iris_task_name(IrisTask task);
/// The inverse of iris_task_name(). Throws std::invalid_argument for any other name.
[[nodiscard]] IrisTask parse_iris_task(std::string_view name);

/// The flowers the task uses, with target 1 for its species. `rows` receives the index into
/// `iris` of every sample (setosa is left out of the virginica task).
[[nodiscard]] Dataset iris_task_dataset(const Iris& iris, IrisTask task,
                                        std::vector<Index>* rows = nullptr);

} // namespace dl::data
