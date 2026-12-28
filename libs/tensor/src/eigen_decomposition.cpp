#include "dl/tensor/eigen_decomposition.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace dl {

EigenDecomposition symmetric_eigen_decomposition(const Tensor& matrix) {
    if (matrix.rank() != 2 || matrix.dim(0) != matrix.dim(1)) {
        throw std::invalid_argument(
            std::format("symmetric_eigen_decomposition: need a square matrix, got {}",
                        to_string(matrix.shape())));
    }
    const Index n = matrix.dim(0);
    std::vector<std::vector<double>> a(n, std::vector<double>(n));
    double largest = 0;
    for (Index row = 0; row < n; ++row) {
        for (Index column = 0; column < n; ++column) {
            a[row][column] = matrix(row, column);
            largest = std::max(largest, std::abs(a[row][column]));
        }
    }
    for (Index row = 0; row < n; ++row) {
        for (Index column = row + 1; column < n; ++column) {
            if (std::abs(a[row][column] - a[column][row]) > 1e-5 * std::max(largest, 1.0)) {
                throw std::invalid_argument(std::format(
                    "symmetric_eigen_decomposition: element ({}, {}) is {} but ({}, {}) is {}", row,
                    column, a[row][column], column, row, a[column][row]));
            }
        }
    }

    // v starts as the identity and collects the rotations: its columns become the eigenvectors.
    std::vector<std::vector<double>> v(n, std::vector<double>(n, 0.0));
    for (Index i = 0; i < n; ++i) {
        v[i][i] = 1.0;
    }
    const auto off_diagonal = [&] {
        double sum = 0;
        for (Index row = 0; row < n; ++row) {
            for (Index column = row + 1; column < n; ++column) {
                sum += a[row][column] * a[row][column];
            }
        }
        return sum;
    };
    const double tolerance = 1e-26 * std::max(largest * largest, 1e-300);
    for (int sweep = 0; sweep < 100 && off_diagonal() > tolerance; ++sweep) {
        for (Index p = 0; p < n; ++p) {
            for (Index q = p + 1; q < n; ++q) {
                if (a[p][q] == 0.0) {
                    continue;
                }
                // The rotation by theta in the (p, q) plane that makes a[p][q] zero:
                // tan(2 theta) = 2 a_pq / (a_qq - a_pp).
                const double theta = 0.5 * std::atan2(2 * a[p][q], a[q][q] - a[p][p]);
                const double c = std::cos(theta);
                const double s = std::sin(theta);
                // A <- J^T A J, where J is the identity except J_pp = J_qq = c, J_pq = s,
                // J_qp = -s: first the columns p and q, then the rows.
                for (Index k = 0; k < n; ++k) {
                    const double column_p = a[k][p];
                    const double column_q = a[k][q];
                    a[k][p] = c * column_p - s * column_q;
                    a[k][q] = s * column_p + c * column_q;
                }
                for (Index k = 0; k < n; ++k) {
                    const double row_p = a[p][k];
                    const double row_q = a[q][k];
                    a[p][k] = c * row_p - s * row_q;
                    a[q][k] = s * row_p + c * row_q;
                }
                for (Index k = 0; k < n; ++k) {
                    const double column_p = v[k][p];
                    const double column_q = v[k][q];
                    v[k][p] = c * column_p - s * column_q;
                    v[k][q] = s * column_p + c * column_q;
                }
            }
        }
    }

    std::vector<Index> order(n);
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::stable_sort(
        order, [&](Index first, Index second) { return a[first][first] > a[second][second]; });
    EigenDecomposition result;
    for (const Index k : order) {
        result.values.push_back(a[k][k]);
        std::vector<double> vector(n);
        Index largest_component = 0;
        for (Index i = 0; i < n; ++i) {
            vector[i] = v[i][k];
            if (std::abs(vector[i]) > std::abs(vector[largest_component])) {
                largest_component = i;
            }
        }
        // An eigenvector's sign is arbitrary; fix it so results are reproducible.
        if (n > 0 && vector[largest_component] < 0) {
            for (double& component : vector) {
                component = -component;
            }
        }
        result.vectors.push_back(std::move(vector));
    }
    return result;
}

} // namespace dl
