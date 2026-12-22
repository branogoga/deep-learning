#include "dl/models/polynomial_regression.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/synthetic.hpp"

namespace dl::models {
namespace {

using data::PolynomialBasis;
using data::PolynomialFeatures;

// Bishop's setting: 10 evenly spaced noisy samples of sin(2 pi x) on [0, 1], judged on 100 fresh
// random samples from the same distribution.
struct SineProblem {
    data::Dataset training;
    data::Dataset test;
};

SineProblem make_problem(Index training_samples = 10, std::uint64_t seed = 42) {
    RandomNumberGenerator random_number_generator{seed};
    SineProblem problem{.training = data::make_sine(training_samples, {.evenly_spaced = true},
                                                    random_number_generator),
                        .test = {}};
    problem.test = data::make_sine(100, {}, random_number_generator);
    return problem;
}

PolynomialFeatures features(Index degree, PolynomialBasis basis = PolynomialBasis::legendre) {
    return {.basis = basis, .degree = degree, .input_min = 0, .input_max = 1};
}

TEST(PolynomialRegression, DegreeNineInterpolatesTenPointsButGeneralizesWorseThanDegreeThree) {
    const SineProblem problem = make_problem();
    const PolynomialModel cubic =
        fit_polynomial(problem.training, features(3), Solver::normal_equation);
    const PolynomialModel ninth =
        fit_polynomial(problem.training, features(9), Solver::normal_equation);

    EXPECT_LT(root_mean_squared_error(ninth, problem.training), 1e-3F) << "passes every point";
    EXPECT_GT(root_mean_squared_error(ninth, problem.test),
              root_mean_squared_error(cubic, problem.test))
        << "overfitting: perfect on the training set, worse on new data";
}

TEST(PolynomialRegression, TrainingErrorNeverGrowsWithTheDegree) {
    const SineProblem problem = make_problem();
    Scalar previous = 1e9F;
    for (Index degree = 0; degree <= 9; ++degree) {
        const Scalar error = root_mean_squared_error(
            fit_polynomial(problem.training, features(degree), Solver::normal_equation),
            problem.training);
        EXPECT_LE(error, previous + 1e-4F) << "degree " << degree;
        previous = error;
    }
}

TEST(PolynomialRegression, UnderfittingConstantAndLineMissTheSine) {
    const SineProblem problem = make_problem();
    for (const Index degree : {Index{0}, Index{1}}) {
        const PolynomialModel model =
            fit_polynomial(problem.training, features(degree), Solver::normal_equation);
        EXPECT_GT(root_mean_squared_error(model, problem.training), 0.3F)
            << "degree " << degree << " cannot follow the sine even on its own training data";
    }
}

// The basis changes the coordinates, not the space of polynomials: the exact fit is the same.
TEST(PolynomialRegression, AllBasesGiveTheSameExactFit) {
    const SineProblem problem = make_problem();
    const Tensor grid({5, 1}, {0.0F, 0.25F, 0.5F, 0.75F, 1.0F});
    const Tensor reference =
        fit_polynomial(problem.training, features(5, PolynomialBasis::legendre),
                       Solver::normal_equation)
            .predict(grid);
    for (const PolynomialBasis basis : {PolynomialBasis::power, PolynomialBasis::chebyshev}) {
        const Tensor prediction =
            fit_polynomial(problem.training, features(5, basis), Solver::normal_equation)
                .predict(grid);
        for (Index i = 0; i < grid.size(); ++i) {
            EXPECT_NEAR(prediction[i], reference[i], 1e-3) << data::basis_name(basis);
        }
    }
}

TEST(PolynomialRegression, RegularizationTamesDegreeNine) {
    const SineProblem problem = make_problem();
    const PolynomialModel plain =
        fit_polynomial(problem.training, features(9), Solver::normal_equation);
    const PolynomialModel regularized = fit_polynomial(
        problem.training, features(9), Solver::normal_equation, {.l2_regularization = 1e-3F});

    EXPECT_GT(root_mean_squared_error(regularized, problem.training),
              root_mean_squared_error(plain, problem.training))
        << "no longer passes every point";
    EXPECT_LT(root_mean_squared_error(regularized, problem.test),
              root_mean_squared_error(plain, problem.test));
}

TEST(PolynomialRegression, MoreDataTamesDegreeNine) {
    const SineProblem small = make_problem(10);
    const SineProblem large = make_problem(100);
    const Scalar small_error = root_mean_squared_error(
        fit_polynomial(small.training, features(9), Solver::normal_equation), small.test);
    const Scalar large_error = root_mean_squared_error(
        fit_polynomial(large.training, features(9), Solver::normal_equation), large.test);
    EXPECT_LT(large_error, small_error);
    EXPECT_LT(large_error, 0.35F) << "close to the noise level 0.3";
}

// Same problem, same learning rate and epochs: the orthogonal bases are well conditioned, so
// gradient descent gets much closer to the exact minimum than with the powers x, x^2, ...
TEST(PolynomialRegression, OrthogonalBasesConvergeFasterWithGradientDescent) {
    const SineProblem problem = make_problem(100);
    const TrainingConfiguration training{.epochs = 2000, .learning_rate = 0.2F};
    const Scalar exact = root_mean_squared_error(
        fit_polynomial(problem.training, features(5), Solver::normal_equation), problem.training);

    auto excess = [&](PolynomialBasis basis) {
        const PolynomialModel model = fit_polynomial(problem.training, features(5, basis),
                                                     Solver::gradient_descent, training);
        return root_mean_squared_error(model, problem.training) - exact;
    };
    const Scalar power = excess(PolynomialBasis::power);
    EXPECT_LT(excess(PolynomialBasis::legendre), power / 4);
    EXPECT_LT(excess(PolynomialBasis::chebyshev), power / 4);
}

TEST(PolynomialRegression, ParsesSolverNames) {
    EXPECT_EQ(parse_solver("normal"), Solver::normal_equation);
    EXPECT_EQ(parse_solver("gradient"), Solver::gradient_descent);
    EXPECT_EQ(solver_name(Solver::gradient_descent), "gradient");
    EXPECT_THROW((void)parse_solver("newton"), std::invalid_argument);
}

} // namespace
} // namespace dl::models
