#include "dl/plot/svg_plot.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace dl::plot {
namespace {

std::size_t count(const std::string& text, const std::string& pattern) {
    std::size_t found = 0;
    for (std::size_t position = text.find(pattern); position != std::string::npos;
         position = text.find(pattern, position + 1)) {
        ++found;
    }
    return found;
}

Figure two_series() {
    return Figure{.title = "Fit <degree 3>",
                  .x_axis = {.label = "x"},
                  .y_axis = {.label = "y"},
                  .series = {{.label = "training points",
                              .x = {0.0, 0.5, 1.0},
                              .y = {0.0, 1.0, 0.0},
                              .style = SeriesStyle::points},
                             {.label = "fit", .x = {0.0, 0.5, 1.0}, .y = {0.1, 0.9, 0.1}}}};
}

TEST(SvgPlot, RendersAStandaloneDocument) {
    const std::string svg = render_svg(two_series());
    EXPECT_TRUE(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    EXPECT_TRUE(svg.ends_with("</svg>\n"));
    EXPECT_EQ(count(svg, "<polyline"), 1U);
    EXPECT_EQ(count(svg, "<circle"), 3U + 1U); // three points plus the legend swatch
    EXPECT_NE(svg.find("Fit &lt;degree 3&gt;"), std::string::npos) << "title must be escaped";
    EXPECT_NE(svg.find(">training points<"), std::string::npos) << "legend for two series";
}

TEST(SvgPlot, OneSeriesHasNoLegend) {
    Figure figure = two_series();
    figure.series.pop_back();
    const std::string svg = render_svg(figure);
    EXPECT_EQ(svg.find(">training points<"), std::string::npos);
}

TEST(SvgPlot, LinearTicksAreRoundNumbers) {
    Figure figure = two_series();
    figure.y_axis.min = -1.5;
    figure.y_axis.max = 1.5;
    const std::string svg = render_svg(figure);
    for (const char* label : {">-1.5<", ">-1.0<", ">-0.5<", ">0<", ">0.5<", ">1.0<", ">1.5<"}) {
        EXPECT_NE(svg.find(label), std::string::npos) << label;
    }
}

TEST(SvgPlot, LogarithmicAxisSkipsNonPositiveValues) {
    Figure figure{.x_axis = {.label = "epoch"},
                  .y_axis = {.label = "loss", .logarithmic = true},
                  .series = {{.label = "loss", .x = {1, 2, 3, 4}, .y = {1.0, 0.01, 0.0, 0.0001}}}};
    const std::string svg = render_svg(figure);
    EXPECT_NE(svg.find(">10⁻⁴<"), std::string::npos);
    EXPECT_NE(svg.find(">1<"), std::string::npos);
    // The zero breaks the line into two pieces: [1, 0.01] and [0.0001] (too short to draw).
    EXPECT_EQ(count(svg, "<polyline"), 1U);
}

TEST(SvgPlot, NonFiniteValuesBreakTheLine) {
    Figure figure{.x_axis = {.label = "x"},
                  .y_axis = {.label = "y"},
                  .series = {{.label = "y",
                              .x = {0, 1, 2, 3, 4},
                              .y = {0, 1, std::numeric_limits<double>::quiet_NaN(), 3, 4}}}};
    EXPECT_EQ(count(render_svg(figure), "<polyline"), 2U);
}

TEST(SvgPlot, RejectsBadInput) {
    Figure mismatched = two_series();
    mismatched.series[0].y.pop_back();
    EXPECT_THROW((void)render_svg(mismatched), std::invalid_argument);

    const Figure empty{.x_axis = {.label = "x"}, .y_axis = {.label = "y"}};
    EXPECT_THROW((void)render_svg(empty), std::invalid_argument);
}

TEST(SvgPlot, HeatmapCellsAndColors) {
    // 2 rows x 3 columns, without any series: the axes come from the heatmap's rectangle.
    Figure figure;
    figure.title = "Cells";
    figure.heatmap = Heatmap{.columns = 3,
                             .rows = 2,
                             .values = {0, 1, 2, 3, 4, 5},
                             .x_min = 0,
                             .x_max = 3,
                             .y_min = 0,
                             .y_max = 2};
    std::string svg = render_svg(figure);
    EXPECT_EQ(count(svg, "<rect x="), 6U + 1) << "six cells and the clip rectangle";
    EXPECT_NE(svg.find("fill=\"#f4f8fd\""), std::string::npos) << "the smallest value is lightest";
    EXPECT_NE(svg.find("fill=\"#0b2e59\""), std::string::npos) << "the largest is darkest";

    // A fixed scale from 0 to 10: 5 is no longer the darkest.
    figure.heatmap->value_min = 0;
    figure.heatmap->value_max = 10;
    svg = render_svg(figure);
    EXPECT_EQ(svg.find("fill=\"#0b2e59\""), std::string::npos) << "nothing reaches 10";
    figure.heatmap->value_min.reset();
    figure.heatmap->value_max.reset();

    figure.heatmap->values = {-2, 0, 1, 2, 0, 0};
    figure.heatmap->diverging = true;
    svg = render_svg(figure);
    EXPECT_NE(svg.find("fill=\"#c4501b\""), std::string::npos) << "-2: full orange";
    EXPECT_NE(svg.find("fill=\"#1d5fb0\""), std::string::npos) << "+2: full blue";
    EXPECT_NE(svg.find("fill=\"#f2f2f2\""), std::string::npos) << "0: gray";

    figure.heatmap->values.pop_back();
    EXPECT_THROW((void)render_svg(figure), std::invalid_argument);
}

TEST(SvgPlot, SavesToFile) {
    const auto path = std::filesystem::path(::testing::TempDir()) / "dl_plot_test.svg";
    save_svg(path, two_series());
    std::ifstream file(path);
    const std::string content{std::istreambuf_iterator<char>(file), {}};
    EXPECT_EQ(content, render_svg(two_series()));
    std::filesystem::remove(path);
}

} // namespace
} // namespace dl::plot
