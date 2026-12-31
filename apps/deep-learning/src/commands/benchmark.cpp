#include "commands/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "dl/core/random_number_generator.hpp"
#include "dl/plot/svg_plot.hpp"
#include "dl/tensor/matmul_backend.hpp"
#include "dl/tensor/sparse_matrix.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::cli {

namespace {

/// Where the non-zeros of each row go: anywhere in the row, or side by side.
enum class Placement { random, side_by_side };

/// k distinct columns of 0..n-1, ascending.
std::vector<Index> random_columns(Index k, Index n, Placement placement,
                                  RandomNumberGenerator& random_number_generator) {
    std::vector<Index> columns;
    columns.reserve(k);
    if (k == 0) {
        return columns;
    }
    auto& engine = random_number_generator.engine();
    if (placement == Placement::side_by_side) {
        const Index start = std::uniform_int_distribution<Index>(0, n - k)(engine);
        for (Index j = 0; j < k; ++j) {
            columns.push_back(start + j);
        }
        return columns;
    }
    if (2 * k > n) {
        // Selection sampling (Knuth's algorithm S): visit every column once, keep it with the
        // probability that still gives exactly k.
        std::uniform_real_distribution<double> uniform(0, 1);
        for (Index j = 0; j < n && columns.size() < k; ++j) {
            const auto still_needed = static_cast<double>(k - columns.size());
            if (uniform(engine) * static_cast<double>(n - j) < still_needed) {
                columns.push_back(j);
            }
        }
        return columns;
    }
    std::uniform_int_distribution<Index> column(0, n - 1);
    while (columns.size() < k) {
        while (columns.size() < k) {
            columns.push_back(column(engine));
        }
        std::ranges::sort(columns);
        columns.erase(std::ranges::unique(columns).begin(), columns.end());
    }
    return columns;
}

/// A rows x columns matrix with a share `density` of non-zero values (uniform in [0.5, 1.5)),
/// spread as evenly as possible over the rows.
SparseMatrix random_sparse(Index rows, Index columns, double density, Placement placement,
                           RandomNumberGenerator& random_number_generator) {
    std::vector<Index> row_offsets{0};
    std::vector<Index> column_indices;
    std::vector<Scalar> values;
    const double per_row = density * static_cast<double>(columns);
    for (Index row = 0; row < rows; ++row) {
        const auto k = static_cast<Index>(std::llround(per_row * static_cast<double>(row + 1)) -
                                          std::llround(per_row * static_cast<double>(row)));
        for (const Index column :
             random_columns(std::min(k, columns), columns, placement, random_number_generator)) {
            column_indices.push_back(column);
            values.push_back(random_number_generator.uniform(0.5F, 1.5F));
        }
        row_offsets.push_back(column_indices.size());
    }
    return SparseMatrix::from_compressed_rows(rows, columns, std::move(row_offsets),
                                              std::move(column_indices), std::move(values));
}

Tensor random_dense(Index rows, Index columns, RandomNumberGenerator& random_number_generator) {
    Tensor result({rows, columns});
    for (Scalar& value : result.data()) {
        value = random_number_generator.uniform(0.5F, 1.5F);
    }
    return result;
}

/// The fastest of repeated calls, in seconds: repeated until they took `minimum_seconds` in
/// all (at least once). The fastest run is the one least disturbed by everything else the
/// computer was doing.
double fastest_seconds(const std::function<void()>& work, double minimum_seconds) {
    double fastest = 1e300;
    double total = 0;
    do {
        const auto start = std::chrono::steady_clock::now();
        work();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        fastest = std::min(fastest, seconds);
        total += seconds;
    } while (total < minimum_seconds);
    return fastest;
}

/// Bytes of the compressed-rows layout: a 4-byte value and an 8-byte column per non-zero, an
/// 8-byte offset per row (and one more).
double sparse_bytes(const SparseMatrix& matrix) {
    return 12.0 * static_cast<double>(matrix.non_zeros()) +
           8.0 * static_cast<double>(matrix.rows() + 1);
}

double dense_bytes(Index rows, Index columns) {
    return 4.0 * static_cast<double>(rows) * static_cast<double>(columns);
}

std::string bytes_text(double bytes) {
    if (bytes >= 1e9) {
        return std::format("{:.1f} GB", bytes / 1e9);
    }
    if (bytes >= 1e6) {
        return std::format("{:.1f} MB", bytes / 1e6);
    }
    return std::format("{:.0f} kB", bytes / 1e3);
}

std::string percent_text(double share) {
    return share >= 0.01 ? std::format("{:.0f}%", 100 * share)
                         : std::format("{:.2g}%", 100 * share);
}

struct BenchmarkOptions {
    Index size{2048};
    Index columns{64};
    Index longest_vector{Index{1} << 24};
    double minimum_seconds{0.5};
    std::uint64_t seed{1};
    std::string figures_directory;
    int threads{1};
    std::vector<std::string> backend_names;
    std::string backend_name{"reference"};
};

/// The backends named, in the order given; "all" stands for every one available here.
std::vector<MatmulBackend> chosen_backends(const std::vector<std::string>& names) {
    std::vector<MatmulBackend> backends;
    for (const std::string& name : names) {
        if (name == "none") {
            continue;
        }
        if (name == "all") {
            for (const MatmulBackend backend : matmul_backends()) {
                if (is_available(backend)) {
                    backends.push_back(backend);
                }
            }
            continue;
        }
        const MatmulBackend backend = resolve(parse_matmul_backend(name));
        if (!is_available(backend)) {
            throw std::invalid_argument(
                std::format("backend {} is not available: {}", name, describe(backend)));
        }
        backends.push_back(backend);
    }
    return backends;
}

/// Each backend keeps its color in every figure.
std::string_view backend_color(MatmulBackend backend) {
    const auto all = matmul_backends();
    const auto position = static_cast<std::size_t>(std::ranges::find(all, backend) - all.begin());
    return plot::colors::series[1 + position];
}

/// The density at which the sparse product gets as fast as a dense one that takes
/// `dense_time`: the sparse times, measured at falling densities, interpolated on the log-log
/// scale. 100 (or more) if the sparse product is faster everywhere, nothing if never.
std::optional<double> break_even_density(std::span<const double> densities,
                                         std::span<const double> sparse_times, double dense_time) {
    for (std::size_t i = 0; i < densities.size(); ++i) {
        if (sparse_times[i] > dense_time) {
            continue;
        }
        if (i == 0) {
            return densities[0];
        }
        const double fraction = std::log(sparse_times[i - 1] / dense_time) /
                                std::log(sparse_times[i - 1] / sparse_times[i]);
        return densities[i - 1] * std::pow(densities[i] / densities[i - 1], fraction);
    }
    return std::nullopt;
}

/// The density figure's lines: the sparse product, and either the reference dense product as
/// measured at each density or, with backends chosen, each backend's dense time.
std::vector<plot::Series> density_series(const std::vector<double>& densities,
                                         const std::vector<double>& dense_times,
                                         const std::vector<double>& sparse_times,
                                         const std::vector<MatmulBackend>& backends,
                                         const std::vector<double>& backend_times) {
    std::vector<plot::Series> series{{.label = "sparse matmul",
                                      .x = densities,
                                      .y = sparse_times,
                                      .color = std::string(plot::colors::series[0])}};
    if (backends.empty()) {
        series.push_back({.label = "dense matmul",
                          .x = densities,
                          .y = dense_times,
                          .color = std::string(backend_color(MatmulBackend::reference))});
        return series;
    }
    for (std::size_t i = 0; i < backends.size(); ++i) {
        series.push_back({.label = std::format("dense, {}", to_string(backends[i])),
                          .x = {densities.front(), densities.back()},
                          .y = {backend_times[i], backend_times[i]},
                          .color = std::string(backend_color(backends[i]))});
    }
    return series;
}

/// Sparse (size x size) times dense (size x columns), against the dense product, at falling
/// densities.
void benchmark_density(const BenchmarkOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    const Index n = options.size;
    const Tensor b = random_dense(n, options.columns, random_number_generator);
    std::cout << std::format("A ({0} x {0}, random non-zeros) times B ({0} x {1}, dense); the "
                             "fastest of repeated runs; dense: the reference loop\n",
                             n, options.columns);
    std::cout << std::format("{:>8} {:>11} {:>10} {:>10} {:>10} {:>10} {:>9} {:>11} {:>6}\n",
                             "density", "non-zeros", "dense", "sparse", "dense", "sparse",
                             "speed-up", "ns per", "equal");
    std::cout << std::format("{:>8} {:>11} {:>10} {:>10} {:>10} {:>10} {:>9} {:>11} {:>6}\n", "",
                             "", "memory", "memory", "time", "time", "", "multiply-add", "");
    std::vector<double> densities_shown;
    std::vector<double> dense_times;
    std::vector<double> sparse_times;
    for (const double density : {1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0001}) {
        const SparseMatrix a =
            random_sparse(n, n, density, Placement::random, random_number_generator);
        const Tensor a_dense = a.to_dense();
        Tensor dense_result;
        Tensor sparse_result;
        const double dense_time =
            fastest_seconds([&] { dense_result = matmul(a_dense, b, MatmulBackend::reference); },
                            options.minimum_seconds);
        const double sparse_time =
            fastest_seconds([&] { sparse_result = matmul(a, b); }, options.minimum_seconds);
        const double multiply_adds =
            static_cast<double>(a.non_zeros()) * static_cast<double>(options.columns);
        std::cout << std::format(
            "{:>8} {:>11} {:>10} {:>10} {:>8.2f}ms {:>8.3f}ms {:>8.1f}x {:>11.2f} {:>6}\n",
            percent_text(a.density()), a.non_zeros(), bytes_text(dense_bytes(n, n)),
            bytes_text(sparse_bytes(a)), 1e3 * dense_time, 1e3 * sparse_time,
            dense_time / sparse_time, multiply_adds > 0 ? 1e9 * sparse_time / multiply_adds : 0.0,
            dense_result == sparse_result ? "yes" : "NO");
        densities_shown.push_back(100 * a.density());
        dense_times.push_back(1e3 * dense_time);
        sparse_times.push_back(1e3 * sparse_time);
    }
    const double dense_multiply_adds =
        static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(options.columns);
    std::cout << std::format("The dense product does {:.2g} multiply-adds whatever the density "
                             "(n x n x columns); the sparse one does non-zeros x columns.\n",
                             dense_multiply_adds);

    // The dense product takes the same time at every density: measure each backend once.
    const std::vector<MatmulBackend> backends = chosen_backends(options.backend_names);
    std::vector<double> backend_times;
    if (!backends.empty()) {
        const Tensor a_dense = random_dense(n, n, random_number_generator);
        std::cout << std::format("\nThe dense product with each backend ({} thread{}), and the "
                                 "density below which the sparse one is faster:\n",
                                 options.threads == 0 ? std::string("each one's own number of")
                                                      : std::to_string(options.threads),
                                 options.threads == 1 ? "" : "s");
        std::cout << std::format("{:<13} {:>10} {:>13} {:>11}  {}\n", "backend", "time",
                                 "multiply-adds", "sparse pays", "what it is");
        std::cout << std::format("{:<13} {:>10} {:>13} {:>11}\n", "", "", "per ns", "off below");
        for (const MatmulBackend backend : backends) {
            Tensor result;
            const double seconds = fastest_seconds([&] { result = matmul(a_dense, b, backend); },
                                                   options.minimum_seconds);
            backend_times.push_back(1e3 * seconds);
            const auto density = break_even_density(densities_shown, sparse_times, 1e3 * seconds);
            const std::string density_text = !density ? std::string("never")
                                             : *density >= densities_shown.front()
                                                 ? std::string("always")
                                                 : percent_text(*density / 100);
            std::cout << std::format("{:<13} {:>8.2f}ms {:>13.1f} {:>11}  {}\n", to_string(backend),
                                     1e3 * seconds, dense_multiply_adds / seconds / 1e9,
                                     density_text, describe(backend));
        }
    }
    if (!options.figures_directory.empty()) {
        const auto path = std::filesystem::path(options.figures_directory) / "sparse_density.svg";
        plot::save_svg(
            path, plot::Figure{
                      .title = std::format("Sparse ({0} x {0}) times dense ({0} x {1}): time per "
                                           "product",
                                           n, options.columns),
                      .x_axis = {.label = "density of the sparse matrix (%)", .logarithmic = true},
                      .y_axis = {.label = "time (ms)", .logarithmic = true},
                      .series = density_series(densities_shown, dense_times, sparse_times, backends,
                                               backend_times)});
        std::cout << std::format("Wrote {}\n", path.string());
    }
}

/// How the time per multiply-add depends on what fits in the caches.
void benchmark_cache(const BenchmarkOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    // Dense n x n times n x n: the inner loop walks a row of B and of the result, and every
    // row of A walks all of B again.
    const MatmulBackend backend = chosen_backends({options.backend_name}).front();
    std::cout << std::format("Dense n x n times n x n ({}):\n",
                             backend == MatmulBackend::reference ? std::string("i-p-j loops")
                                                                 : std::string(to_string(backend)));
    std::cout << std::format("{:>6} {:>12} {:>12} {:>12} {:>14}\n", "n", "B", "time",
                             "multiply-adds", "ns per");
    std::cout << std::format("{:>6} {:>12} {:>12} {:>12} {:>14}\n", "", "(bytes)", "", "per ns",
                             "multiply-add");
    for (Index n = 32; n <= options.size; n *= 2) {
        const Tensor a = random_dense(n, n, random_number_generator);
        const Tensor b = random_dense(n, n, random_number_generator);
        Tensor result;
        const double seconds =
            fastest_seconds([&] { result = matmul(a, b, backend); }, options.minimum_seconds);
        const double multiply_adds = std::pow(static_cast<double>(n), 3);
        std::cout << std::format("{:>6} {:>12} {:>10.3f}ms {:>12.2f} {:>14.3f}\n", n,
                                 bytes_text(dense_bytes(n, n)), 1e3 * seconds,
                                 multiply_adds / seconds / 1e9, 1e9 * seconds / multiply_adds);
    }

    // Sparse matrix times a vector x: each non-zero reads one element of x. With random columns
    // those reads jump around x; side by side, they walk it in order.
    const Index per_row = 16;
    const Index total_non_zeros = Index{1} << 22;
    std::cout << std::format("\nSparse matrix ({} non-zeros, {} per row) times a vector x of "
                             "length n:\n",
                             total_non_zeros, per_row);
    std::cout << std::format("{:>10} {:>10} {:>14} {:>14}\n", "n", "x", "random columns",
                             "side by side");
    std::cout << std::format("{:>10} {:>10} {:>14} {:>14}\n", "", "(bytes)", "ns per non-zero",
                             "ns per non-zero");
    std::vector<double> lengths;
    std::vector<double> random_times;
    std::vector<double> side_by_side_times;
    const Index rows = total_non_zeros / per_row;
    for (Index n = Index{1} << 10; n <= options.longest_vector; n *= 4) {
        const Tensor x = random_dense(n, 1, random_number_generator);
        const double density = static_cast<double>(per_row) / static_cast<double>(n);
        double nanoseconds[2]{};
        for (const Placement placement : {Placement::random, Placement::side_by_side}) {
            const SparseMatrix a =
                random_sparse(rows, n, density, placement, random_number_generator);
            Tensor y;
            const double seconds =
                fastest_seconds([&] { y = matmul(a, x); }, options.minimum_seconds);
            nanoseconds[placement == Placement::random ? 0 : 1] =
                1e9 * seconds / static_cast<double>(a.non_zeros());
        }
        std::cout << std::format("{:>10} {:>10} {:>14.2f} {:>14.2f}\n", n,
                                 bytes_text(4.0 * static_cast<double>(n)), nanoseconds[0],
                                 nanoseconds[1]);
        lengths.push_back(4.0 * static_cast<double>(n) / 1e3);
        random_times.push_back(nanoseconds[0]);
        side_by_side_times.push_back(nanoseconds[1]);
    }
    if (!options.figures_directory.empty()) {
        const auto path = std::filesystem::path(options.figures_directory) / "sparse_cache.svg";
        plot::save_svg(path, plot::Figure{.title = "Sparse matrix times vector: time per non-zero",
                                          .x_axis = {.label = "size of the vector x (kB)",
                                                     .logarithmic = true},
                                          .y_axis = {.label = "ns per non-zero", .min = 0},
                                          .series = {{.label = "random columns",
                                                      .x = lengths,
                                                      .y = random_times,
                                                      .color = plot::colors::series[0]},
                                                     {.label = "side by side",
                                                      .x = lengths,
                                                      .y = side_by_side_times,
                                                      .color = plot::colors::series[1]}}});
        std::cout << std::format("Wrote {}\n", path.string());
    }
}

/// Dense n x n times n x n with each backend, at growing n.
void benchmark_dense(const BenchmarkOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    const std::vector<MatmulBackend> backends = chosen_backends(options.backend_names);
    std::cout << std::format("Dense n x n times n x n, multiply-adds per nanosecond ({} thread{}); "
                             "the fastest of repeated runs\n",
                             options.threads == 0 ? std::string("each one's own number of")
                                                  : std::to_string(options.threads),
                             options.threads == 1 ? "" : "s");
    std::cout << std::format("{:>6} {:>9}", "n", "B");
    for (const MatmulBackend backend : backends) {
        std::cout << std::format(" {:>13}", to_string(backend));
    }
    std::cout << '\n';
    std::vector<double> sizes;
    std::vector<std::vector<double>> rates(backends.size());
    std::vector<double> largest_difference(backends.size());
    for (Index n = 16; n <= options.size; n *= 2) {
        const Tensor a = random_dense(n, n, random_number_generator);
        const Tensor b = random_dense(n, n, random_number_generator);
        const Tensor expected = matmul(a, b, MatmulBackend::reference);
        std::cout << std::format("{:>6} {:>9}", n, bytes_text(dense_bytes(n, n)));
        const double multiply_adds = std::pow(static_cast<double>(n), 3);
        for (std::size_t i = 0; i < backends.size(); ++i) {
            Tensor result;
            const double seconds = fastest_seconds([&] { result = matmul(a, b, backends[i]); },
                                                   options.minimum_seconds);
            rates[i].push_back(multiply_adds / seconds / 1e9);
            std::cout << std::format(" {:>13.2f}", multiply_adds / seconds / 1e9);
            for (Index j = 0; j < result.size(); ++j) {
                largest_difference[i] =
                    std::max(largest_difference[i],
                             static_cast<double>(std::abs(result[j] - expected[j]) / expected[j]));
            }
        }
        std::cout << '\n';
        sizes.push_back(static_cast<double>(n));
    }
    std::cout << "\nLargest difference from the reference loop, relative (all values are "
                 "positive):\n";
    for (std::size_t i = 0; i < backends.size(); ++i) {
        std::cout << std::format("{:<13} {:>9.2g}  {}\n", to_string(backends[i]),
                                 largest_difference[i], describe(backends[i]));
    }
    std::cout << std::format("matmul(a, b) uses {} here (choose with --matmul or $DL_MATMUL)\n",
                             to_string(matmul_backend()));
    std::cout << std::format("Physical cores this process may use: {}\n", physical_cores());
    if (!options.figures_directory.empty()) {
        std::vector<plot::Series> series;
        for (std::size_t i = 0; i < backends.size(); ++i) {
            series.push_back({.label = std::string(to_string(backends[i])),
                              .x = sizes,
                              .y = rates[i],
                              .color = std::string(backend_color(backends[i]))});
        }
        // matmul_backends.svg on one thread, matmul_backends_6_threads.svg on six, ...
        const auto path =
            std::filesystem::path(options.figures_directory) /
            (options.threads == 1 ? std::string("matmul_backends.svg")
                                  : std::format("matmul_backends_{}_threads.svg", options.threads));
        plot::save_svg(
            path,
            plot::Figure{.title = std::format("Dense n x n times n x n: multiply-adds per "
                                              "nanosecond ({} thread{})",
                                              options.threads, options.threads == 1 ? "" : "s"),
                         .x_axis = {.label = "n", .logarithmic = true},
                         .y_axis = {.label = "multiply-adds per ns", .logarithmic = true},
                         .series = std::move(series)});
        std::cout << std::format("Wrote {}\n", path.string());
    }
}

/// Sparse times sparse against sparse times dense, and how dense the product gets.
void benchmark_sparse_sparse(const BenchmarkOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    const Index n = options.size;
    std::cout << std::format("A and B: {0} x {0}, random non-zeros of the same density; the "
                             "fastest of repeated runs\n",
                             n);
    std::cout << std::format("{:>8} {:>11} {:>12} {:>10} {:>10} {:>12} {:>12} {:>12} {:>6}\n",
                             "density", "non-zeros", "non-zeros", "density", "expected", "sparse x",
                             "sparse x", "product", "equal");
    std::cout << std::format("{:>8} {:>11} {:>12} {:>10} {:>10} {:>12} {:>12} {:>12} {:>6}\n", "",
                             "of A", "of A B", "of A B", "density", "sparse", "dense", "memory",
                             "");
    for (const double density : {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}) {
        const SparseMatrix a =
            random_sparse(n, n, density, Placement::random, random_number_generator);
        const SparseMatrix b =
            random_sparse(n, n, density, Placement::random, random_number_generator);
        const Tensor b_dense = b.to_dense();
        SparseMatrix sparse_result;
        Tensor dense_result;
        const double sparse_time =
            fastest_seconds([&] { sparse_result = matmul(a, b); }, options.minimum_seconds);
        const double dense_time =
            fastest_seconds([&] { dense_result = matmul(a, b_dense); }, options.minimum_seconds);
        // Entry (i, j) is 0 unless some p has both a(i, p) and b(p, j): with independent
        // positions that happens with probability 1 - (1 - d^2)^n.
        const double expected = 1 - std::pow(1 - a.density() * b.density(), static_cast<double>(n));
        std::cout << std::format(
            "{:>8} {:>11} {:>12} {:>10} {:>10} {:>10.3f}ms {:>10.3f}ms {:>12} {:>6}\n",
            percent_text(a.density()), a.non_zeros(), sparse_result.non_zeros(),
            percent_text(sparse_result.density()), percent_text(expected), 1e3 * sparse_time,
            1e3 * dense_time, bytes_text(sparse_bytes(sparse_result)),
            sparse_result.to_dense() == dense_result ? "yes" : "NO");
    }
    std::cout << std::format("A dense {0} x {0} product takes {1}.\n", n,
                             bytes_text(dense_bytes(n, n)));
}

} // namespace

void register_benchmark_command(CLI::App& app) {
    auto* benchmark = app.add_subcommand(
        "benchmark", "Measure how fast sparse and dense matrix products are on this computer");
    benchmark->require_subcommand(1);
    // Each command has its own options, with its own default size.
    const auto add_command = [&](const char* name, const char* description, Index default_size,
                                 void (*run)(const BenchmarkOptions&)) {
        auto options = std::make_shared<BenchmarkOptions>();
        options->size = default_size;
        auto* command = benchmark->add_subcommand(name, description);
        command->add_option("--size", options->size, "Matrix size n")
            ->check(CLI::PositiveNumber)
            ->capture_default_str();
        command
            ->add_option("--minimum-seconds", options->minimum_seconds,
                         "Repeat each measurement until it took this long in all")
            ->check(CLI::NonNegativeNumber)
            ->capture_default_str();
        command->add_option("--seed", options->seed, "Seed of the random matrices")
            ->capture_default_str();
        command->add_option("--figures-directory", options->figures_directory,
                            "Also write the figure here as SVG");
        command
            ->add_option("--threads", options->threads,
                         "Threads the products may use (0: each one's own choice, the physical "
                         "cores for our blocked loops and the sparse products); the reference "
                         "loop uses one")
            ->check(CLI::NonNegativeNumber)
            ->capture_default_str();
        command->callback([options, run] {
            set_matmul_threads(options->threads);
            run(*options);
        });
        return std::pair{command, options};
    };

    const auto [density, density_options] =
        add_command("density", "Sparse times dense against dense times dense, at falling densities",
                    2048, benchmark_density);
    density->add_option("--columns", density_options->columns, "Columns of the dense matrix B")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    density_options->backend_names = {"all"};
    density
        ->add_option("--backends", density_options->backend_names,
                     "Dense backends to compare (comma-separated, all: every one available here; "
                     "none: only the reference loop, at every density)")
        ->delimiter(',')
        ->capture_default_str();

    const auto [cache, cache_options] = add_command(
        "cache", "Time per multiply-add as the data outgrow the caches (dense and sparse)", 2048,
        benchmark_cache);
    cache
        ->add_option("--longest-vector", cache_options->longest_vector,
                     "Longest vector of the sparse part (lengths 1024, 4096, ... up to this)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    cache
        ->add_option("--backend", cache_options->backend_name,
                     "Dense backend: reference, blocked, blocked-avx2, openblas, mkl or auto")
        ->capture_default_str();

    const auto [dense, dense_options] = add_command(
        "dense", "Dense products with every backend, at growing sizes", 2048, benchmark_dense);
    dense_options->backend_names = {"all"};
    dense
        ->add_option("--backends", dense_options->backend_names,
                     "Backends to compare (comma-separated; all: every one available here)")
        ->delimiter(',')
        ->capture_default_str();

    (void)add_command("sparse-sparse",
                      "Sparse times sparse against sparse times dense, and the product's density",
                      4096, benchmark_sparse_sparse);
}

} // namespace dl::cli
