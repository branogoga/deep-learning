#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace dl::plot {

/// Colors of the charts in the documentation: a white surface, text inks, and categorical
/// series colors in a fixed order (validated for color-vision deficiencies as adjacent lines).
namespace colors {
inline constexpr const char* surface = "#ffffff";
inline constexpr const char* text_primary = "#191919";
inline constexpr const char* text_secondary = "#666666";
inline constexpr const char* grid = "#e5e5e5";
inline constexpr std::array<const char*, 8> series{"#257de0", "#f47230", "#00b894", "#f2a600",
                                                   "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"};
} // namespace colors

enum class SeriesStyle {
    line,
    dashed_line,
    points,
};

/// One named set of (x, y) values. Non-finite values (and values <= 0 on a logarithmic axis)
/// break a line into separate pieces instead of being drawn.
struct Series {
    std::string label{};
    std::vector<double> x{};
    std::vector<double> y{};
    SeriesStyle style{SeriesStyle::line};
    std::string color{colors::series[0]};
};

struct Axis {
    std::string label{};
    std::optional<double> min{}; ///< default: from the data, rounded out to a tick
    std::optional<double> max{};
    bool logarithmic{false};
};

/// A grid of values drawn as colored cells under the series, filling the rectangle from
/// (x_min, y_min) to (x_max, y_max). Row 0 is at the bottom, column 0 at the left.
struct Heatmap {
    std::size_t columns{0};
    std::size_t rows{0};
    std::vector<double> values{}; ///< rows x columns, row by row
    double x_min{0};
    double x_max{1};
    double y_min{0};
    double y_max{1};
    /// false: one hue, light for the smallest value and dark for the largest. true: values
    /// around 0, blue for positive and orange for negative, light gray at 0, the same strength
    /// for the same size.
    bool diverging{false};
    /// The values drawn lightest and darkest (for diverging: the size drawn full color); by
    /// default the smallest and largest value. Fix them to compare figures, or to show
    /// probabilities on their whole 0 to 1 scale. Values beyond them get the end color.
    std::optional<double> value_min{};
    std::optional<double> value_max{};
};

/// A static line/scatter chart: title, a legend row (for two or more labeled series; series
/// with an empty label stay out of the legend), axes with a
/// recessive grid, and the series clipped to the plot area.
struct Figure {
    std::string title{};
    Axis x_axis{};
    Axis y_axis{};
    std::vector<Series> series{};
    std::optional<Heatmap> heatmap{};
    double width{560};
    double height{380};
};

/// Renders the figure as a standalone SVG document.
/// Throws std::invalid_argument if a series has x and y of different lengths, a heatmap's values
/// don't match its size, or an axis has no usable range.
[[nodiscard]] std::string render_svg(const Figure& figure);

/// Writes render_svg(figure) to a file. Throws std::runtime_error if the file can't be written.
void save_svg(const std::filesystem::path& path, const Figure& figure);

} // namespace dl::plot
