#pragma once

#include <array>
#include <filesystem>
#include <string_view>

#include "dl/data/dataset.hpp"

namespace dl::data {

/// California housing (Pace and Barry, 1997): one sample per census block group (a "district",
/// typically 600 to 3,000 people) of the 1990 US census, 20,640 in all.
///
/// The raw file cal_housing.data has 9 columns: longitude, latitude, median house age, total
/// rooms, total bedrooms, population, households, median income, median house value. The loader
/// turns them into the 8 features below, the same ones scikit-learn's fetch_california_housing
/// returns: room, bedroom and occupant counts become averages per household, so that large and
/// small districts compare.
struct CaliforniaHousingFeature {
    std::string_view name;
    std::string_view unit; ///< what one unit of the raw feature is
};

inline constexpr std::array<CaliforniaHousingFeature, 8> california_housing_features{{
    {.name = "median income", .unit = "$10,000"},
    {.name = "house age", .unit = "year"},
    {.name = "rooms per household", .unit = "room"},
    {.name = "bedrooms per household", .unit = "bedroom"},
    {.name = "population", .unit = "person"},
    {.name = "occupants per household", .unit = "person"},
    {.name = "latitude", .unit = "degree"},
    {.name = "longitude", .unit = "degree"},
}};

/// Target: median house value of the district, in units of $100,000. The census capped it:
/// every value above $500,000 is stored as 500,001 (5.00001 here).
inline constexpr double california_housing_target_unit = 100'000.0;

/// Converts the [samples, 9] raw columns into inputs [samples, 8] (california_housing_features)
/// and targets [samples, 1]. Throws std::invalid_argument for a different number of columns or a
/// district without households.
[[nodiscard]] Dataset california_housing_from_columns(const Tensor& columns);

/// Reads cal_housing.data (see scripts/download_california_housing.sh).
[[nodiscard]] Dataset load_california_housing(const std::filesystem::path& path);

} // namespace dl::data
