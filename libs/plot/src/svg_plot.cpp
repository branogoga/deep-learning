#include "dl/plot/svg_plot.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace dl::plot {

namespace {

constexpr double kTitleHeight = 24;
constexpr double kLegendRowHeight = 20;
constexpr double kMarginTop = 14;
constexpr double kMarginLeft = 66;
constexpr double kMarginRight = 20;
constexpr double kMarginBottom = 50;
constexpr double kCharacterWidth = 6.6; // rough width of a 12px sans-serif character
constexpr const char* kFontFamily =
    "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif";

std::string escape(std::string_view text) {
    std::string result;
    for (const char character : text) {
        switch (character) {
        case '&':
            result += "&amp;";
            break;
        case '<':
            result += "&lt;";
            break;
        case '>':
            result += "&gt;";
            break;
        case '"':
            result += "&quot;";
            break;
        default:
            result += character;
        }
    }
    return result;
}

bool usable(double value, bool logarithmic) {
    return std::isfinite(value) && (!logarithmic || value > 0);
}

/// 1, 2, 2.5 or 5 times a power of ten, so that the range holds about `target` steps.
double nice_step(double range, double target = 5) {
    const double raw = range / target;
    const double magnitude = std::pow(10.0, std::floor(std::log10(raw)));
    const double fraction = raw / magnitude;
    const double nice = fraction < 1.5    ? 1
                        : fraction < 2.25 ? 2
                        : fraction < 3.5  ? 2.5
                        : fraction < 7.5  ? 5
                                          : 10;
    return nice * magnitude;
}

std::string superscript(int exponent) {
    static constexpr std::array<const char*, 10> digits{"⁰", "¹", "²", "³", "⁴",
                                                        "⁵", "⁶", "⁷", "⁸", "⁹"};
    std::string result = exponent < 0 ? "⁻" : "";
    for (const char digit : std::to_string(std::abs(exponent))) {
        result += digits[static_cast<std::size_t>(digit - '0')];
    }
    return result;
}

struct Tick {
    double value;
    std::string label;
};

/// An axis resolved to a numeric range, its ticks, and a mapping to pixels.
struct ResolvedAxis {
    double min{0};
    double max{1};
    bool logarithmic{false};
    std::vector<Tick> ticks;

    [[nodiscard]] double fraction(double value) const {
        if (logarithmic) {
            return (std::log10(value) - std::log10(min)) / (std::log10(max) - std::log10(min));
        }
        return (value - min) / (max - min);
    }
};

ResolvedAxis resolve_linear(const Axis& axis, double data_min, double data_max) {
    double low = axis.min.value_or(data_min);
    double high = axis.max.value_or(data_max);
    if (!(low < high)) {
        const double padding = low == 0 ? 1 : std::abs(low) * 0.1;
        if (!axis.min) {
            low -= padding;
        }
        if (!axis.max || !(low < high)) {
            high = low + 2 * padding;
        }
    }
    const double step = nice_step(high - low);
    if (!axis.min) {
        low = std::floor(low / step + 1e-9) * step;
    }
    if (!axis.max) {
        high = std::ceil(high / step - 1e-9) * step;
    }

    int decimals = std::max(0, static_cast<int>(std::ceil(-std::log10(step) - 1e-9)));
    const double scaled = step * std::pow(10.0, decimals);
    if (std::abs(scaled - std::round(scaled)) > 1e-6) {
        ++decimals; // 2.5, 0.25, ...
    }

    ResolvedAxis resolved{.min = low, .max = high, .logarithmic = false, .ticks = {}};
    for (double value = std::ceil(low / step - 1e-9) * step; value <= high + step * 1e-9;
         value += step) {
        const double snapped = std::round(value / step) * step;
        std::string label = std::format("{:.{}f}", snapped, decimals);
        if (label.find_first_not_of("-0.") == std::string::npos) {
            label = "0";
        }
        resolved.ticks.push_back({snapped, label});
    }
    return resolved;
}

ResolvedAxis resolve_logarithmic(const Axis& axis, double data_min, double data_max) {
    double low = axis.min.value_or(std::pow(10.0, std::floor(std::log10(data_min))));
    double high = axis.max.value_or(std::pow(10.0, std::ceil(std::log10(data_max))));
    if (!(low > 0) || !(low < high)) {
        if (low > 0 && !axis.max) {
            high = low * 10;
        } else {
            throw std::invalid_argument("render_svg: logarithmic axis needs 0 < min < max");
        }
    }
    const int first = static_cast<int>(std::ceil(std::log10(low) - 1e-9));
    const int last = static_cast<int>(std::floor(std::log10(high) + 1e-9));
    const int every = std::max(1, (last - first) / 6 + 1);
    ResolvedAxis resolved{.min = low, .max = high, .logarithmic = true, .ticks = {}};
    for (int exponent = first; exponent <= last; exponent += every) {
        const std::string label = exponent == 0   ? "1"
                                  : exponent == 1 ? "10"
                                                  : "10" + superscript(exponent);
        resolved.ticks.push_back({std::pow(10.0, exponent), label});
    }
    return resolved;
}

ResolvedAxis resolve(const Axis& axis, const std::vector<Series>& series, bool is_x) {
    double data_min = std::numeric_limits<double>::infinity();
    double data_max = -std::numeric_limits<double>::infinity();
    for (const Series& one : series) {
        for (std::size_t i = 0; i < one.x.size(); ++i) {
            const double value = is_x ? one.x[i] : one.y[i];
            const double other = is_x ? one.y[i] : one.x[i];
            if (usable(value, axis.logarithmic) && std::isfinite(other)) {
                data_min = std::min(data_min, value);
                data_max = std::max(data_max, value);
            }
        }
    }
    if (!std::isfinite(data_min)) {
        if (!axis.min || !axis.max) {
            throw std::invalid_argument(
                std::format("render_svg: no data for axis '{}' and no range given", axis.label));
        }
        data_min = *axis.min;
        data_max = *axis.max;
    }
    return axis.logarithmic ? resolve_logarithmic(axis, data_min, data_max)
                            : resolve_linear(axis, data_min, data_max);
}

struct LegendItem {
    const Series* series;
    double x;
    double row;
};

} // namespace

std::string render_svg(const Figure& figure) {
    for (const Series& series : figure.series) {
        if (series.x.size() != series.y.size()) {
            throw std::invalid_argument(
                std::format("render_svg: series '{}' has {} x and {} y values", series.label,
                            series.x.size(), series.y.size()));
        }
    }
    const ResolvedAxis x_axis = resolve(figure.x_axis, figure.series, true);
    const ResolvedAxis y_axis = resolve(figure.y_axis, figure.series, false);

    // Legend: one row of swatch + label per series, wrapping when it runs out of width.
    std::vector<LegendItem> legend;
    double legend_rows = 0;
    const auto labeled = std::ranges::count_if(
        figure.series, [](const Series& series) { return !series.label.empty(); });
    if (labeled >= 2) {
        double cursor = kMarginLeft;
        legend_rows = 1;
        for (const Series& series : figure.series) {
            if (series.label.empty()) {
                continue;
            }
            const double item_width =
                26 + kCharacterWidth * static_cast<double>(series.label.size()) + 18;
            if (cursor + item_width > figure.width - kMarginRight && cursor > kMarginLeft) {
                cursor = kMarginLeft;
                legend_rows += 1;
            }
            legend.push_back({&series, cursor, legend_rows - 1});
            cursor += item_width;
        }
    }

    const double title_height = figure.title.empty() ? 0 : kTitleHeight;
    const double legend_top = kMarginTop + title_height;
    const double plot_left = kMarginLeft;
    const double plot_right = figure.width - kMarginRight;
    const double plot_top = legend_top + legend_rows * kLegendRowHeight + 8;
    const double plot_bottom = figure.height - kMarginBottom;
    const auto pixel_x = [&](double value) {
        return plot_left + x_axis.fraction(value) * (plot_right - plot_left);
    };
    const auto pixel_y = [&](double value) {
        return plot_bottom - y_axis.fraction(value) * (plot_bottom - plot_top);
    };

    std::string svg = std::format(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0:.0f}\" height=\"{1:.0f}\" "
        "viewBox=\"0 0 {0:.0f} {1:.0f}\" font-family=\"{2}\">\n"
        "<rect width=\"100%\" height=\"100%\" fill=\"{3}\"/>\n"
        "<defs><clipPath id=\"plot-area\"><rect x=\"{4:.1f}\" y=\"{5:.1f}\" width=\"{6:.1f}\" "
        "height=\"{7:.1f}\"/></clipPath></defs>\n",
        figure.width, figure.height, kFontFamily, colors::surface, plot_left, plot_top,
        plot_right - plot_left, plot_bottom - plot_top);

    if (!figure.title.empty()) {
        svg += std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" font-size=\"15\" font-weight=\"600\" "
                           "fill=\"{}\">{}</text>\n",
                           plot_left, kMarginTop + 14, colors::text_primary, escape(figure.title));
    }

    for (const LegendItem& item : legend) {
        const double middle = legend_top + item.row * kLegendRowHeight + 10;
        const Series& series = *item.series;
        if (series.style == SeriesStyle::points) {
            svg += std::format("<circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"4\" fill=\"{}\" "
                               "stroke=\"{}\" stroke-width=\"2\"/>\n",
                               item.x + 9, middle, series.color, colors::surface);
        } else {
            svg += std::format(
                "<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
                "stroke=\"{}\" stroke-width=\"2\"{}/>\n",
                item.x, middle, item.x + 18, middle, series.color,
                series.style == SeriesStyle::dashed_line ? " stroke-dasharray=\"5 3\"" : "");
        }
        svg += std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" font-size=\"12\" fill=\"{}\" "
                           "dominant-baseline=\"middle\">{}</text>\n",
                           item.x + 26, middle, colors::text_primary, escape(series.label));
    }

    // Grid and tick labels.
    for (const Tick& tick : y_axis.ticks) {
        const double y = pixel_y(tick.value);
        svg += std::format("<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
                           "stroke=\"{}\" stroke-width=\"1\"/>\n",
                           plot_left, y, plot_right, y, colors::grid);
        svg += std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" font-size=\"11\" fill=\"{}\" "
                           "text-anchor=\"end\" dominant-baseline=\"middle\">{}</text>\n",
                           plot_left - 8, y, colors::text_secondary, tick.label);
    }
    for (const Tick& tick : x_axis.ticks) {
        const double x = pixel_x(tick.value);
        svg += std::format("<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
                           "stroke=\"{}\" stroke-width=\"1\"/>\n",
                           x, plot_top, x, plot_bottom, colors::grid);
        svg += std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" font-size=\"11\" fill=\"{}\" "
                           "text-anchor=\"middle\">{}</text>\n",
                           x, plot_bottom + 18, colors::text_secondary, tick.label);
    }
    svg += std::format("<line x1=\"{0:.1f}\" y1=\"{1:.1f}\" x2=\"{2:.1f}\" y2=\"{1:.1f}\" "
                       "stroke=\"{3}\" stroke-width=\"1\"/>\n",
                       plot_left, plot_bottom, plot_right, colors::text_secondary);

    // Axis labels.
    svg += std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" font-size=\"12\" fill=\"{}\" "
                       "text-anchor=\"middle\">{}</text>\n",
                       (plot_left + plot_right) / 2, figure.height - 12, colors::text_primary,
                       escape(figure.x_axis.label));
    svg += std::format("<text transform=\"translate({:.1f} {:.1f}) rotate(-90)\" "
                       "font-size=\"12\" fill=\"{}\" text-anchor=\"middle\">{}</text>\n",
                       16.0, (plot_top + plot_bottom) / 2, colors::text_primary,
                       escape(figure.y_axis.label));

    // Series: lines first, clipped to the plot area, then points on top. Points are not clipped,
    // so a marker on the edge of the plot stays round; points outside the axis range are skipped.
    svg += "<g clip-path=\"url(#plot-area)\">\n";
    for (const Series& series : figure.series) {
        if (series.style == SeriesStyle::points) {
            continue;
        }
        std::string points;
        const auto flush = [&] {
            if (points.find(' ') != std::string::npos) {
                svg += std::format(
                    "<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" "
                    "stroke-width=\"2\" stroke-linejoin=\"round\" "
                    "stroke-linecap=\"round\"{}/>\n",
                    points, series.color,
                    series.style == SeriesStyle::dashed_line ? " stroke-dasharray=\"5 3\"" : "");
            }
            points.clear();
        };
        for (std::size_t i = 0; i < series.x.size(); ++i) {
            if (usable(series.x[i], x_axis.logarithmic) &&
                usable(series.y[i], y_axis.logarithmic)) {
                // Clamp far-away values so huge numbers stay valid SVG; the clip path
                // hides everything outside the plot area anyway.
                const double y = std::clamp(pixel_y(series.y[i]), -1e4, 1e4);
                points += std::format("{}{:.2f},{:.2f}", points.empty() ? "" : " ",
                                      pixel_x(series.x[i]), y);
            } else {
                flush();
            }
        }
        flush();
    }
    svg += "</g>\n";
    const auto inside = [](const ResolvedAxis& axis, double value) {
        const double tolerance = 1e-9 * (axis.max - axis.min);
        return value >= axis.min - tolerance && value <= axis.max + tolerance;
    };
    for (const Series& series : figure.series) {
        if (series.style != SeriesStyle::points) {
            continue;
        }
        for (std::size_t i = 0; i < series.x.size(); ++i) {
            if (usable(series.x[i], x_axis.logarithmic) &&
                usable(series.y[i], y_axis.logarithmic) && inside(x_axis, series.x[i]) &&
                inside(y_axis, series.y[i])) {
                svg += std::format("<circle cx=\"{:.2f}\" cy=\"{:.2f}\" r=\"4\" fill=\"{}\" "
                                   "stroke=\"{}\" stroke-width=\"2\"/>\n",
                                   pixel_x(series.x[i]), pixel_y(series.y[i]), series.color,
                                   colors::surface);
            }
        }
    }
    svg += "</svg>\n";
    return svg;
}

void save_svg(const std::filesystem::path& path, const Figure& figure) {
    const std::string svg = render_svg(figure);
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::format("save_svg: cannot write '{}'", path.string()));
    }
    file << svg;
    if (!file) {
        throw std::runtime_error(std::format("save_svg: writing '{}' failed", path.string()));
    }
}

} // namespace dl::plot
