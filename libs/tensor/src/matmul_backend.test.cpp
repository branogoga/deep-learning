#include "dl/tensor/matmul_backend.hpp"

#include <cmath>
#include <stdexcept>
#include <tuple>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"

namespace dl {
namespace {

Tensor random_matrix(Index rows, Index columns, RandomNumberGenerator& random_number_generator) {
    Tensor result({rows, columns});
    for (Scalar& value : result.data()) {
        value = random_number_generator.uniform(-1, 1);
    }
    return result;
}

/// Shapes (m, k, n) that cross every edge of the blocked loops: tiles of 6 rows and 8 or 16
/// columns, blocks of 96 rows, 256 deep and 1024 or 2048 columns.
const std::tuple<Index, Index, Index> kShapes[] = {
    {1, 1, 1}, {6, 8, 16}, {7, 9, 17}, {97, 257, 33}, {200, 600, 50}, {13, 5, 2100}, {3, 300, 1},
};

TEST(MatmulBackend, NamesRoundTrip) {
    EXPECT_EQ(matmul_backends().size(), 5U);
    for (const MatmulBackend backend : matmul_backends()) {
        EXPECT_EQ(parse_matmul_backend(to_string(backend)), backend);
    }
    EXPECT_EQ(parse_matmul_backend("auto"), MatmulBackend::automatic);
    EXPECT_THROW((void)parse_matmul_backend("cuda"), std::invalid_argument);
}

TEST(MatmulBackend, AutomaticPicksAnAvailableBackend) {
    const MatmulBackend fastest = resolve(MatmulBackend::automatic);
    EXPECT_NE(fastest, MatmulBackend::automatic);
    EXPECT_NE(fastest, MatmulBackend::reference);
    EXPECT_TRUE(is_available(fastest));
    EXPECT_TRUE(is_available(MatmulBackend::reference));
    EXPECT_TRUE(is_available(MatmulBackend::blocked));
}

TEST(MatmulBackend, EveryBackendComputesTheWorkedExample) {
    const Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
    for (const MatmulBackend backend : matmul_backends()) {
        if (is_available(backend)) {
            // Small integers: every order of the additions gives them exactly.
            EXPECT_EQ(matmul(a, b, backend), Tensor({2, 2}, {58, 64, 139, 154}))
                << to_string(backend);
        }
    }
}

TEST(MatmulBackend, BlockedEqualsTheReferenceBitForBit) {
    RandomNumberGenerator random_number_generator{3};
    for (const auto& [m, k, n] : kShapes) {
        const Tensor a = random_matrix(m, k, random_number_generator);
        const Tensor b = random_matrix(k, n, random_number_generator);
        EXPECT_EQ(matmul(a, b, MatmulBackend::blocked), matmul(a, b, MatmulBackend::reference))
            << m << " x " << k << " x " << n;
    }
}

TEST(MatmulBackend, TheOthersAgreeUpToRounding) {
    RandomNumberGenerator random_number_generator{4};
    for (const auto& [m, k, n] : kShapes) {
        const Tensor a = random_matrix(m, k, random_number_generator);
        const Tensor b = random_matrix(k, n, random_number_generator);
        const Tensor expected = matmul(a, b, MatmulBackend::reference);
        for (const MatmulBackend backend : matmul_backends()) {
            if (!is_available(backend)) {
                continue;
            }
            const Tensor product = matmul(a, b, backend);
            ASSERT_EQ(product.shape(), expected.shape());
            // Each sum rounds k times: at most k float epsilons of the sum of |a(i,p) b(p,j)|,
            // which is at most k here (all values in [-1, 1]).
            const double bound = static_cast<double>(k) * static_cast<double>(k) * 1.2e-7;
            for (Index i = 0; i < product.size(); ++i) {
                ASSERT_NEAR(product[i], expected[i], bound)
                    << to_string(backend) << ", " << m << " x " << k << " x " << n;
            }
        }
    }
}

TEST(MatmulBackend, TheNumberOfThreadsDoesNotChangeTheResult) {
    RandomNumberGenerator random_number_generator{5};
    // Large enough to be split between threads; uneven in every direction.
    const std::tuple<Index, Index, Index> shapes[] = {
        {200, 300, 250}, {97, 600, 1100}, {7, 300, 1100}};
    for (const auto& [m, k, n] : shapes) {
        const Tensor a = random_matrix(m, k, random_number_generator);
        const Tensor b = random_matrix(k, n, random_number_generator);
        const Tensor reference = matmul(a, b, MatmulBackend::reference);
        for (const MatmulBackend backend : {MatmulBackend::blocked, MatmulBackend::blocked_avx2}) {
            if (!is_available(backend)) {
                continue;
            }
            set_matmul_threads(1);
            const Tensor one_thread = matmul(a, b, backend);
            for (const int threads : {2, 3, 6, 7}) {
                set_matmul_threads(threads);
                EXPECT_EQ(matmul(a, b, backend), one_thread)
                    << to_string(backend) << " on " << threads << " threads, " << m << " x " << k
                    << " x " << n;
            }
            if (backend == MatmulBackend::blocked) {
                EXPECT_EQ(one_thread, reference); // still the reference loop's floats
            }
        }
    }
    set_matmul_threads(0);
}

TEST(MatmulBackend, CountsThreadsAndCores) {
    EXPECT_GE(physical_cores(), 1);
    set_matmul_threads(3);
    EXPECT_EQ(matmul_threads(), 3);
    set_matmul_threads(0);
    EXPECT_GE(matmul_threads(), 1);
}

TEST(MatmulBackend, EmptyProductsAreZeros) {
    for (const MatmulBackend backend : matmul_backends()) {
        if (!is_available(backend)) {
            continue;
        }
        EXPECT_EQ(matmul(Tensor({0, 3}), Tensor({3, 2}), backend), Tensor({0, 2}));
        EXPECT_EQ(matmul(Tensor({2, 0}), Tensor({0, 3}), backend), Tensor({2, 3}));
    }
}

TEST(MatmulBackend, ChoosingOneChangesWhatMatmulUses) {
    const MatmulBackend before = matmul_backend();
    EXPECT_NE(before, MatmulBackend::automatic);
    set_matmul_backend(MatmulBackend::reference);
    EXPECT_EQ(matmul_backend(), MatmulBackend::reference);
    set_matmul_backend(MatmulBackend::automatic);
    EXPECT_EQ(matmul_backend(), resolve(MatmulBackend::automatic));
    set_matmul_backend(before);
    EXPECT_THROW(set_matmul_threads(-1), std::invalid_argument);
    EXPECT_THROW((void)matmul(Tensor({2, 3}), Tensor({2, 3}), MatmulBackend::blocked),
                 std::invalid_argument);
}

} // namespace
} // namespace dl
