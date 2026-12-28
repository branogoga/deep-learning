#include "dl/data/correlation.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace dl::data {

namespace {

using Columns = std::vector<std::vector<double>>;

Columns columns_of(const Tensor& inputs, const char* caller) {
    if (inputs.rank() != 2 || inputs.dim(0) < 2) {
        throw std::invalid_argument(
            std::format("{}: need a [samples, features] matrix with at least two samples, got {}",
                        caller, to_string(inputs.shape())));
    }
    Columns columns(inputs.dim(1), std::vector<double>(inputs.dim(0)));
    for (Index sample = 0; sample < inputs.dim(0); ++sample) {
        for (Index feature = 0; feature < inputs.dim(1); ++feature) {
            columns[feature][sample] = inputs(sample, feature);
        }
    }
    return columns;
}

Tensor pearson(Columns columns, const char* caller) {
    // Center and scale every column to mean 0 and length 1; r is then a dot product.
    for (Index feature = 0; feature < columns.size(); ++feature) {
        std::vector<double>& column = columns[feature];
        const double mean =
            std::accumulate(column.begin(), column.end(), 0.0) / static_cast<double>(column.size());
        double squares = 0;
        for (double& value : column) {
            value -= mean;
            squares += value * value;
        }
        if (squares == 0) {
            throw std::invalid_argument(
                std::format("{}: feature {} has the same value in every sample", caller, feature));
        }
        const double length = std::sqrt(squares);
        for (double& value : column) {
            value /= length;
        }
    }
    const Index features = columns.size();
    Tensor correlation({features, features});
    for (Index a = 0; a < features; ++a) {
        for (Index b = a; b < features; ++b) {
            const double r = a == b ? 1.0
                                    : std::inner_product(columns[a].begin(), columns[a].end(),
                                                         columns[b].begin(), 0.0);
            correlation(a, b) = static_cast<Scalar>(r);
            correlation(b, a) = static_cast<Scalar>(r);
        }
    }
    return correlation;
}

/// Ranks 0, 1, 2, ... by size; tied values get the average of the ranks they share.
std::vector<double> ranks(const std::vector<double>& values) {
    std::vector<Index> order(values.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::stable_sort(
        order, [&](Index first, Index second) { return values[first] < values[second]; });
    std::vector<double> result(values.size());
    for (Index start = 0; start < order.size();) {
        Index end = start;
        while (end < order.size() && values[order[end]] == values[order[start]]) {
            ++end;
        }
        const double average = 0.5 * static_cast<double>(start + end - 1);
        for (Index i = start; i < end; ++i) {
            result[order[i]] = average;
        }
        start = end;
    }
    return result;
}

} // namespace

Tensor correlation_matrix(const Tensor& inputs) {
    return pearson(columns_of(inputs, "correlation_matrix"), "correlation_matrix");
}

Tensor rank_correlation_matrix(const Tensor& inputs) {
    Columns columns = columns_of(inputs, "rank_correlation_matrix");
    for (std::vector<double>& column : columns) {
        column = ranks(column);
    }
    return pearson(std::move(columns), "rank_correlation_matrix");
}

std::vector<double> r_squared_from_others(const Tensor& correlation) {
    return r_squared_from_others(symmetric_eigen_decomposition(correlation));
}

std::vector<double> r_squared_from_others(const EigenDecomposition& correlation) {
    const Index features = correlation.values.size();
    const double largest = features == 0 ? 0.0 : correlation.values.front();
    std::vector<double> r_squared(features);
    for (Index feature = 0; feature < features; ++feature) {
        // (R^-1)_jj = sum_k v_kj^2 / lambda_k. An eigenvalue that is 0 (up to rounding) in a
        // direction the feature takes part in means the feature is an exact combination.
        double inflation = 0;
        bool exact = false;
        for (Index k = 0; k < features; ++k) {
            const double part = correlation.vectors[k][feature] * correlation.vectors[k][feature];
            if (correlation.values[k] <= 1e-12 * largest) {
                exact = exact || part > 1e-12;
                continue;
            }
            inflation += part / correlation.values[k];
        }
        r_squared[feature] = exact ? 1.0 : std::max(0.0, 1.0 - 1.0 / inflation);
    }
    return r_squared;
}

} // namespace dl::data
