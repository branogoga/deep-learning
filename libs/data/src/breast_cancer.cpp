#include "dl/data/breast_cancer.hpp"

#include <format>
#include <stdexcept>

namespace dl::data {

std::string breast_cancer_feature_name(Index feature) {
    if (feature >= breast_cancer_feature_count) {
        throw std::out_of_range(
            std::format("breast cancer feature {} of {}", feature, breast_cancer_feature_count));
    }
    // The file lists the 10 means, then the 10 standard errors, then the 10 worst values.
    return std::format("{} ({})", breast_cancer_measurements[feature % 10],
                       breast_cancer_statistics[feature / 10]);
}

Dataset breast_cancer_from_rows(const CsvRows& rows) {
    constexpr Index fields = breast_cancer_feature_count + 2;
    Dataset dataset{.inputs = Tensor({rows.size(), breast_cancer_feature_count}),
                    .targets = Tensor({rows.size(), 1})};
    for (Index row = 0; row < rows.size(); ++row) {
        if (rows[row].size() != fields) {
            throw std::invalid_argument(std::format("breast cancer row {}: {} fields, expected {}",
                                                    row + 1, rows[row].size(), fields));
        }
        const std::string& diagnosis = rows[row][1];
        if (diagnosis != "M" && diagnosis != "B") {
            throw std::invalid_argument(std::format(
                "breast cancer row {}: diagnosis '{}', expected M or B", row + 1, diagnosis));
        }
        dataset.targets(row, 0) = diagnosis == "M" ? 1.0F : 0.0F;
        for (Index feature = 0; feature < breast_cancer_feature_count; ++feature) {
            dataset.inputs(row, feature) = parse_csv_number(rows[row][feature + 2], row + 1);
        }
    }
    return dataset;
}

Dataset load_breast_cancer(const std::filesystem::path& path) {
    return breast_cancer_from_rows(read_csv(path));
}

} // namespace dl::data
