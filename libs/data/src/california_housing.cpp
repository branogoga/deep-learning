#include "dl/data/california_housing.hpp"

#include <format>
#include <stdexcept>

#include "dl/data/csv.hpp"

namespace dl::data {

namespace {

// Raw columns of cal_housing.data.
enum Column : Index {
    longitude,
    latitude,
    median_house_age,
    total_rooms,
    total_bedrooms,
    population,
    households,
    median_income,
    median_house_value,
    column_count,
};

} // namespace

Dataset california_housing_from_columns(const Tensor& columns) {
    if (columns.rank() != 2 || columns.dim(1) != column_count) {
        throw std::invalid_argument(
            std::format("California housing: expected [samples, {}] raw columns, got {}",
                        Index{column_count}, to_string(columns.shape())));
    }
    const Index samples = columns.dim(0);
    Dataset dataset{.inputs = Tensor({samples, california_housing_features.size()}),
                    .targets = Tensor({samples, 1})};
    for (Index i = 0; i < samples; ++i) {
        const double household_count = columns(i, Index{households});
        if (household_count <= 0) {
            throw std::invalid_argument(
                std::format("California housing: district {} has no households", i));
        }
        const auto per_household = [&](Column column) {
            return static_cast<Scalar>(columns(i, Index{column}) / household_count);
        };
        dataset.inputs(i, Index{0}) = columns(i, Index{median_income});
        dataset.inputs(i, Index{1}) = columns(i, Index{median_house_age});
        dataset.inputs(i, Index{2}) = per_household(total_rooms);
        dataset.inputs(i, Index{3}) = per_household(total_bedrooms);
        dataset.inputs(i, Index{4}) = columns(i, Index{population});
        dataset.inputs(i, Index{5}) = per_household(population);
        dataset.inputs(i, Index{6}) = columns(i, Index{latitude});
        dataset.inputs(i, Index{7}) = columns(i, Index{longitude});
        dataset.targets(i, Index{0}) = static_cast<Scalar>(columns(i, Index{median_house_value}) /
                                                           california_housing_target_unit);
    }
    return dataset;
}

Dataset load_california_housing(const std::filesystem::path& path) {
    return california_housing_from_columns(read_numeric_csv(path));
}

} // namespace dl::data
