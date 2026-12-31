#include "dl/models/logistic_regression.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <onnxruntime_cxx_api.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/clusters.hpp"
#include "dl/data/logic_gates.hpp"
#include "dl/models/dense_io.hpp"
#include "dl/tensor/eigen_decomposition.hpp"
#include "dl/tensor/matmul_backend.hpp"
#include "dl/testing/gradient_check.hpp"

namespace dl::models {
namespace {

std::filesystem::path temp_path(const char* name) {
    return std::filesystem::path(::testing::TempDir()) / name;
}

neural_network::Dense trained_gate(data::LogicGate gate, ClassificationLoss loss,
                                   Index epochs = 2000) {
    const data::Dataset dataset = data::make_logic_gate(gate);
    neural_network::Dense layer(dataset.features(), 1);
    train_logistic_regression(layer, dataset, {.epochs = epochs, .learning_rate = 1.0F}, loss);
    return layer;
}

TEST(LogisticRegression, LearnsTheLinearlySeparableGates) {
    for (const data::LogicGate gate :
         {data::LogicGate::not_gate, data::LogicGate::and_gate, data::LogicGate::or_gate,
          data::LogicGate::nand_gate, data::LogicGate::nor_gate}) {
        const data::Dataset dataset = data::make_logic_gate(gate);
        const neural_network::Dense layer = trained_gate(gate, ClassificationLoss::cross_entropy);
        const Tensor probabilities = predict_probabilities(layer, dataset.inputs);
        EXPECT_EQ(classification_accuracy(probabilities, dataset.targets), 1.0F)
            << data::logic_gate_name(gate);
        EXPECT_LT(evaluate_logistic_regression(layer, dataset), 0.05F)
            << data::logic_gate_name(gate);
    }
}

// AND from zero weights: the boundary x1 + x2 = 1.5 is where the sigmoid crosses 0.5, so the
// learned weights are equal and the bias is about -1.5 times one weight.
TEST(LogisticRegression, AndLearnsASymmetricBoundary) {
    const neural_network::Dense layer =
        trained_gate(data::LogicGate::and_gate, ClassificationLoss::cross_entropy);
    const Scalar first = layer.weight().value(0, 0);
    const Scalar second = layer.weight().value(0, 1);
    EXPECT_NEAR(first, second, 1e-4);
    EXPECT_GT(first, 3.0F);
    EXPECT_NEAR(-layer.bias().value[0] / first, 1.5F, 0.1F);
}

// No line separates XOR, so the best a single neuron can do from zero weights is p = 0.5
// everywhere: loss ln 2.
TEST(LogisticRegression, CannotLearnXor) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::xor_gate);
    const neural_network::Dense layer =
        trained_gate(data::LogicGate::xor_gate, ClassificationLoss::cross_entropy);
    EXPECT_NEAR(evaluate_logistic_regression(layer, dataset), std::numbers::ln2, 1e-4);
    EXPECT_LE(
        classification_accuracy(predict_probabilities(layer, dataset.inputs), dataset.targets),
        0.75F);
}

// One step with learning rate 1 moves every parameter by exactly minus its gradient, which must
// match a finite difference of the loss (for both losses, and with L2 regularization).
TEST(LogisticRegression, StepFollowsTheNumericalGradient) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::or_gate);
    for (const ClassificationLoss loss :
         {ClassificationLoss::cross_entropy, ClassificationLoss::squared_error}) {
        for (const Scalar l2 : {0.0F, 0.1F}) {
            neural_network::Dense layer(Tensor({1, 2}, {0.7F, -1.2F}), Tensor({1}, {0.3F}));
            neural_network::Dense before = layer;
            train_logistic_regression(layer, dataset,
                                      {.epochs = 1, .learning_rate = 1.0F, .l2_regularization = l2},
                                      loss);
            const auto objective = [&] {
                Scalar penalty = 0;
                for (const Scalar weight : before.weight().value.data()) {
                    penalty += l2 * weight * weight;
                }
                return evaluate_logistic_regression(before, dataset, loss) + penalty;
            };
            for (Index i = 0; i < 2; ++i) {
                const Scalar step = before.weight().value[i] - layer.weight().value[i];
                EXPECT_NEAR(step,
                            testing::numerical_gradient(objective, before.weight().value[i], 1e-3F),
                            2e-4)
                    << classification_loss_name(loss) << " l2 " << l2 << " weight " << i;
            }
            const Scalar bias_step = before.bias().value[0] - layer.bias().value[0];
            EXPECT_NEAR(bias_step,
                        testing::numerical_gradient(objective, before.bias().value[0], 1e-3F), 2e-4)
                << classification_loss_name(loss) << " l2 " << l2 << " bias";
        }
    }
}

// Start confidently wrong (AND predicted as NAND). Cross-entropy recovers quickly; squared error
// barely moves, because the sigmoid's slope p (1 - p) is almost zero at every sample.
TEST(LogisticRegression, SquaredErrorStallsWhenTheSigmoidSaturates) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::and_gate);
    const auto accuracy_after = [&](ClassificationLoss loss) {
        neural_network::Dense layer(Tensor({1, 2}, {-6.0F, -6.0F}), Tensor({1}, {9.0F}));
        train_logistic_regression(layer, dataset, {.epochs = 100, .learning_rate = 1.0F}, loss);
        return classification_accuracy(predict_probabilities(layer, dataset.inputs),
                                       dataset.targets);
    };
    EXPECT_EQ(accuracy_after(ClassificationLoss::cross_entropy), 1.0F);
    EXPECT_LT(accuracy_after(ClassificationLoss::squared_error), 1.0F);
}

TEST(LogisticRegression, ReportsLossAndAccuracyEveryEpoch) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::or_gate);
    neural_network::Dense layer(2, 1);
    std::vector<EpochReport> reports;
    train_logistic_regression(layer, dataset, {.epochs = 3, .learning_rate = 1.0F},
                              ClassificationLoss::cross_entropy,
                              [&](const EpochReport& report) { reports.push_back(report); });
    ASSERT_EQ(reports.size(), 3U);
    // Zero weights: p = 0.5 for every sample, loss ln 2; "p >= 0.5" calls all four 1 (3 right).
    EXPECT_NEAR(reports[0].loss, std::numbers::ln2, 1e-6);
    ASSERT_TRUE(reports[0].accuracy.has_value());
    EXPECT_EQ(*reports[0].accuracy, 0.75F);
    EXPECT_LT(reports[2].loss, reports[0].loss);
}

// The worked example of the chapter: OR from zero weights, one step with learning rate 1.
// Every p is 0.5, so G = (p - t) / 4 = (0.125, -0.125, -0.125, -0.125), and the gradients are
// dL/dw1 = dL/dw2 = -0.25 (two rows each) and dL/db = -0.25 (all four rows).
TEST(LogisticRegression, OrWorkedExample) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::or_gate);
    neural_network::Dense layer(2, 1);
    std::vector<Scalar> losses;
    train_logistic_regression(layer, dataset, {.epochs = 1, .learning_rate = 1.0F},
                              ClassificationLoss::cross_entropy,
                              [&](const EpochReport& report) { losses.push_back(report.loss); });
    ASSERT_EQ(losses.size(), 1U);
    EXPECT_NEAR(losses[0], std::numbers::ln2, 1e-6);
    EXPECT_FLOAT_EQ(layer.weight().value(0, 0), 0.25F);
    EXPECT_FLOAT_EQ(layer.weight().value(0, 1), 0.25F);
    EXPECT_FLOAT_EQ(layer.bias().value[0], 0.25F);

    const Tensor probabilities = predict_probabilities(layer, dataset.inputs);
    EXPECT_NEAR(probabilities[0], 0.5622F, 1e-4); // sigmoid(0.25)
    EXPECT_NEAR(probabilities[1], 0.6225F, 1e-4); // sigmoid(0.5)
    EXPECT_NEAR(probabilities[3], 0.6792F, 1e-4); // sigmoid(0.75)
    EXPECT_NEAR(evaluate_logistic_regression(layer, dataset), 0.540241F, 1e-6);
}

// The step of backpropagation worked by hand in the chapter: AND from z = 2 x1 + x2 - 2.
// G = (p - t) / 4 = (0.0298, 0.0672, 0.1250, -0.0672), so dL/dw1 = 0.1250 - 0.0672 = 0.0578,
// dL/dw2 = 0.0672 - 0.0672 = 0 and dL/db = 0.1548.
TEST(LogisticRegression, AndMidTrainingWorkedExample) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::and_gate);
    neural_network::Dense layer(Tensor({1, 2}, {2.0F, 1.0F}), Tensor({1}, {-2.0F}));

    const Tensor before = predict_probabilities(layer, dataset.inputs);
    EXPECT_NEAR(before[0], 0.1192F, 1e-4);
    EXPECT_NEAR(before[1], 0.2689F, 1e-4);
    EXPECT_NEAR(before[2], 0.5000F, 1e-4);
    EXPECT_NEAR(before[3], 0.7311F, 1e-4);
    EXPECT_NEAR(evaluate_logistic_regression(layer, dataset), 0.361650F, 1e-6);

    train_logistic_regression(layer, dataset, {.epochs = 1, .learning_rate = 1.0F});
    EXPECT_NEAR(layer.weight().value(0, 0), 1.9422F, 1e-4);
    EXPECT_NEAR(layer.weight().value(0, 1), 1.0F, 1e-6); // rows 2 and 4 cancel exactly
    EXPECT_NEAR(layer.bias().value[0], -2.1548F, 1e-4);

    const Tensor after = predict_probabilities(layer, dataset.inputs);
    EXPECT_NEAR(after[0], 0.1039F, 1e-4);
    EXPECT_NEAR(after[1], 0.2396F, 1e-4);
    EXPECT_NEAR(after[2], 0.4471F, 1e-4);
    EXPECT_NEAR(after[3], 0.6873F, 1e-4); // row 4 got worse while the mean loss fell
    EXPECT_NEAR(evaluate_logistic_regression(layer, dataset), 0.337782F, 1e-6);
}

// XOR's gradient at zero weights is exactly zero: the rows cancel in pairs. Cross-entropy is
// convex, so this stationary point is the global minimum.
TEST(LogisticRegression, XorGradientVanishesAtZero) {
    const data::Dataset dataset = data::make_logic_gate(data::LogicGate::xor_gate);
    neural_network::Dense layer(2, 1);
    train_logistic_regression(layer, dataset, {.epochs = 1, .learning_rate = 1.0F});
    EXPECT_EQ(layer.weight().value, Tensor({1, 2}));
    EXPECT_EQ(layer.bias().value, Tensor({1}));
}

TEST(LogisticRegression, AccuracyCountsThresholdedAgreements) {
    const Tensor probabilities({4, 1}, {0.1F, 0.5F, 0.8F, 0.3F});
    const Tensor targets({4, 1}, {0.0F, 1.0F, 0.0F, 0.0F});
    EXPECT_EQ(classification_accuracy(probabilities, targets), 0.75F);
    EXPECT_EQ(classification_accuracy(probabilities, targets, 0.9F), 0.75F);
    EXPECT_THROW((void)classification_accuracy(Tensor({2, 1}), Tensor({1, 2})),
                 std::invalid_argument);
}

TEST(LogisticRegression, CalibrationBinsCompareProbabilityWithOutcome) {
    const Tensor probabilities({6, 1}, {0.1F, 0.3F, 0.05F, 0.7F, 0.9F, 1.0F});
    const Tensor targets({6, 1}, {0.0F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F});
    const std::vector<CalibrationBin> bins = calibration_bins(probabilities, targets, 2);
    ASSERT_EQ(bins.size(), 2U);
    EXPECT_FLOAT_EQ(bins[0].upper, 0.5F);
    EXPECT_EQ(bins[0].count, 3U); // 0.1, 0.3, 0.05
    EXPECT_NEAR(bins[0].mean_probability, 0.15F, 1e-6);
    EXPECT_NEAR(bins[0].fraction_positive, 1.0F / 3.0F, 1e-6);
    EXPECT_EQ(bins[1].count, 3U); // 0.7, 0.9 and 1.0 (the last band includes 1)
    EXPECT_NEAR(bins[1].fraction_positive, 2.0F / 3.0F, 1e-6);
    EXPECT_EQ(calibration_bins(probabilities, targets, 10)[4].count, 0U); // [0.4, 0.5) is empty
    EXPECT_THROW((void)calibration_bins(probabilities, targets, 0), std::invalid_argument);
}

// On two Gaussian clouds the logistic model is exactly right, so with enough data training finds
// the Bayes weights: w = (m1 - m0) / spread^2 and, for 10% positives, b = -ln 9.
TEST(LogisticRegression, RecoversTheBayesBoundaryOfGaussianClusters) {
    RandomNumberGenerator random_number_generator{5};
    for (const Scalar positive_fraction : {0.5F, 0.1F}) {
        const data::ClusterSpecification specification{
            .distance = 2, .spread = 1, .positive_fraction = positive_fraction};
        const data::Dataset dataset =
            data::make_gaussian_clusters(20000, specification, random_number_generator);
        neural_network::Dense layer(2, 1);
        train_logistic_regression(layer, dataset, {.epochs = 500, .learning_rate = 2.0F});
        const data::LogisticBoundary best = data::bayes_boundary(specification);
        // Sampling noise: with 2,000 positives (the 10% case) the weights scatter by a few
        // hundredths.
        EXPECT_NEAR(layer.weight().value(0, 0), best.weight[0], 0.1) << positive_fraction;
        EXPECT_NEAR(layer.weight().value(0, 1), best.weight[1], 0.1) << positive_fraction;
        EXPECT_NEAR(layer.bias().value[0], best.bias, 0.1) << positive_fraction;
    }
}

TEST(LogisticRegression, RejectsTargetsOutsideZeroToOne) {
    data::Dataset dataset = data::make_logic_gate(data::LogicGate::and_gate);
    dataset.targets[3] = 2.0F;
    neural_network::Dense layer(2, 1);
    EXPECT_THROW(train_logistic_regression(layer, dataset, {}), std::invalid_argument);
}

TEST(LogisticRegression, LossNamesRoundTrip) {
    for (const ClassificationLoss loss :
         {ClassificationLoss::cross_entropy, ClassificationLoss::squared_error}) {
        EXPECT_EQ(parse_classification_loss(classification_loss_name(loss)), loss);
    }
    EXPECT_THROW((void)parse_classification_loss("hinge"), std::invalid_argument);
}

TEST(LogisticRegression, CheckpointRoundTripAndIsNotADenseModel) {
    const neural_network::Dense layer(Tensor({1, 2}, {5.5F, 5.5F}), Tensor({1}, {-8.25F}));
    const auto path = temp_path("dl_logistic_test.safetensors");
    save_logistic(path, layer);
    const neural_network::Dense loaded = load_logistic(path);
    EXPECT_EQ(loaded.weight().value, layer.weight().value);
    EXPECT_EQ(loaded.bias().value, layer.bias().value);
    EXPECT_THROW((void)load_dense(path), std::runtime_error);
    std::filesystem::remove(path);
}

// ONNX Runtime must compute the same probabilities as predict_probabilities().
TEST(LogisticRegression, OnnxRuntimeMatchesPrediction) {
    const neural_network::Dense layer(Tensor({1, 2}, {5.5F, 5.5F}), Tensor({1}, {-8.25F}));
    const auto path = temp_path("dl_logistic_test.onnx");
    export_logistic_onnx(path, layer);

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dl-test"};
    Ort::SessionOptions options;
    Ort::Session session{env, path.c_str(), options};

    Tensor inputs = data::make_logic_gate(data::LogicGate::and_gate).inputs;
    const std::array<std::int64_t, 2> shape{4, 2};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(memory, inputs.data().data(), inputs.size(),
                                                       shape.data(), shape.size());
    const std::array<const char*, 1> input_names{"x"};
    const std::array<const char*, 1> output_names{"probability"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1,
                               output_names.data(), 1);

    ASSERT_EQ(outputs.size(), 1U);
    const float* probability = outputs[0].GetTensorData<float>();
    const Tensor expected = predict_probabilities(layer, inputs);
    for (Index i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(probability[i], expected[i], 1e-6) << "sample " << i;
    }
    std::filesystem::remove(path);
}

TEST(LogisticRegression, SparseInputsTrainExactlyLikeDenseOnes) {
    // 300 samples with 40 inputs, about 10% of them not 0 (like word counts). The label is 1
    // when the first ten inputs add up to more than the next ten.
    // Exactly: the sparse products add in the reference loop's order; the libraries' don't.
    const ScopedMatmulBackend reference{MatmulBackend::reference};
    RandomNumberGenerator random_number_generator{17};
    data::Dataset dense{.inputs = Tensor({300, 40}), .targets = Tensor({300, 1})};
    for (Index sample = 0; sample < 300; ++sample) {
        Scalar balance = 0;
        for (Index input = 0; input < 40; ++input) {
            if (random_number_generator.uniform(0, 1) < 0.1F) {
                const Scalar count = std::floor(random_number_generator.uniform(1, 4));
                dense.inputs(sample, input) = count;
                balance += input < 10 ? count : input < 20 ? -count : Scalar{0};
            }
        }
        dense.targets[sample] = balance > 0 ? Scalar{1} : Scalar{0};
    }
    const data::SparseDataset sparse{.inputs = SparseMatrix::from_dense(dense.inputs),
                                     .targets = dense.targets};
    ASSERT_LT(sparse.inputs.density(), 0.15);

    const TrainingConfiguration configuration{
        .epochs = 200, .learning_rate = 0.5F, .l2_regularization = 0.001F};
    std::vector<EpochReport> dense_reports;
    std::vector<EpochReport> sparse_reports;
    neural_network::Dense dense_layer(40, 1);
    neural_network::Dense sparse_layer(40, 1);
    (void)train_logistic_regression(
        dense_layer, dense, configuration, ClassificationLoss::cross_entropy,
        [&](const EpochReport& report) { dense_reports.push_back(report); });
    (void)train_logistic_regression(
        sparse_layer, sparse, configuration, ClassificationLoss::cross_entropy,
        [&](const EpochReport& report) { sparse_reports.push_back(report); });

    // Bit for bit, every epoch: same products, same order, only the zeros skipped.
    ASSERT_EQ(sparse_reports.size(), dense_reports.size());
    for (Index epoch = 0; epoch < dense_reports.size(); ++epoch) {
        EXPECT_EQ(sparse_reports[epoch].loss, dense_reports[epoch].loss) << "epoch " << epoch + 1;
        EXPECT_EQ(sparse_reports[epoch].accuracy, dense_reports[epoch].accuracy);
    }
    EXPECT_EQ(sparse_layer.weight().value, dense_layer.weight().value);
    EXPECT_EQ(sparse_layer.bias().value, dense_layer.bias().value);
    EXPECT_EQ(predict_probabilities(sparse_layer, sparse.inputs),
              predict_probabilities(dense_layer, dense.inputs));
    EXPECT_EQ(evaluate_logistic_regression(sparse_layer, sparse),
              evaluate_logistic_regression(dense_layer, dense));
    // And it learned the rule: the first ten weights positive, the next ten negative.
    EXPECT_GT(
        classification_accuracy(predict_probabilities(sparse_layer, sparse.inputs), sparse.targets),
        0.9F);
    EXPECT_GT(sparse_layer.weight().value(0, 0), 0);
    EXPECT_LT(sparse_layer.weight().value(0, 10), 0);
}

TEST(LogisticRegression, LargestInputEigenvalueByPowerIteration) {
    // Compare with the eigen decomposition of [X 1]^T [X 1] / N, written out.
    RandomNumberGenerator random_number_generator{23};
    Tensor inputs({50, 4});
    for (Scalar& value : inputs.data()) {
        value = random_number_generator.uniform(0, 1) < 0.3F ? random_number_generator.uniform(0, 3)
                                                             : Scalar{0};
    }
    Tensor with_ones({50, 5}, 1.0F);
    for (Index row = 0; row < 50; ++row) {
        for (Index column = 0; column < 4; ++column) {
            with_ones(row, column) = inputs(row, column);
        }
    }
    const Tensor gram = Scalar{1.0F / 50} * matmul(transpose(with_ones), with_ones);
    const double expected = symmetric_eigen_decomposition(gram).values.front();
    EXPECT_NEAR(largest_input_eigenvalue(inputs), expected, 1e-4 * expected);
    EXPECT_NEAR(largest_input_eigenvalue(SparseMatrix::from_dense(inputs)), expected,
                1e-4 * expected);
}

} // namespace
} // namespace dl::models
