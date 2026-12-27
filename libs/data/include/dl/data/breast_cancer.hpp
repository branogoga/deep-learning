#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>

#include "dl/data/csv.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

/// Breast Cancer Wisconsin (Diagnostic), Wolberg, Street and Mangasarian (1995): 569 tumors, each
/// described by 30 numbers computed from a digitized image of a fine needle aspirate of a breast
/// mass. wdbc.data from the UCI repository has one tumor per line: an ID, the diagnosis
/// ("M" malignant, "B" benign), then the 30 features.
///
/// The features are 10 measurements of the cell nuclei in the image, each given three times: the
/// mean over the nuclei, its standard error, and the "worst" value (the mean of the three largest).
inline constexpr std::array<std::string_view, 10> breast_cancer_measurements{
    "radius",      "texture",   "perimeter",      "area",     "smoothness",
    "compactness", "concavity", "concave points", "symmetry", "fractal dimension"};
inline constexpr std::array<std::string_view, 3> breast_cancer_statistics{"mean", "standard error",
                                                                          "worst"};
inline constexpr Index breast_cancer_feature_count = 30;

/// "radius (mean)", ..., "fractal dimension (worst)": the name of feature i of the file, in order.
[[nodiscard]] std::string breast_cancer_feature_name(Index feature);

/// Inputs [tumors, 30] and targets [tumors, 1]: 1 for malignant, 0 for benign. Throws
/// std::invalid_argument for a row without 32 fields, an unknown diagnosis or a non-number.
[[nodiscard]] Dataset breast_cancer_from_rows(const CsvRows& rows);
/// Reads wdbc.data (in the repository: datasets/breast_cancer/wdbc.data).
[[nodiscard]] Dataset load_breast_cancer(const std::filesystem::path& path);

} // namespace dl::data
