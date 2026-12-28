#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "dl/data/dataset.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/dense.hpp"
#include "dl/onnx/model_builder.hpp"

namespace dl::models {

/// Logistic regression: one Dense layer followed by a sigmoid, so every output is a probability
///     p = sigmoid(z),   z = W * x + b    (z is called the logit)
/// trained on targets in [0, 1] (usually the class labels 0 and 1).

/// The loss logistic regression minimizes.
enum class ClassificationLoss {
    /// Binary cross-entropy. dL/dz = (p - t) / N: the gradient never vanishes while p is wrong.
    cross_entropy,
    /// Mean squared error of the probabilities. dL/dz = 2 (p - t) p (1 - p) / N: almost zero when
    /// the sigmoid saturates, even if the prediction is completely wrong. Here for comparison.
    squared_error,
};

/// "cross-entropy" or "squared-error".
[[nodiscard]] std::string_view classification_loss_name(ClassificationLoss loss);
/// The inverse of classification_loss_name(). Throws std::invalid_argument otherwise.
[[nodiscard]] ClassificationLoss parse_classification_loss(std::string_view name);

/// Full-batch gradient descent. Each epoch:
///     Z = X * W^T + b  ->  P = sigmoid(Z)  ->  L(P, T)  ->  G = dL/dZ  ->  Dense::backward
///     ->  one gradient descent step (with configuration.l2_regularization on the weights)
/// Every EpochReport carries the loss and the accuracy of that epoch's forward pass.
/// Throws std::invalid_argument if the dataset doesn't match the layer or a target is outside
/// [0, 1].
///
/// The inputs may be any InputBatch: with sparse ones (SparseDataset) the training is exactly
/// the same, step for step and bit for bit, while each epoch costs time in proportion to the
/// non-zero inputs. The functions taking a batch are compiled for Dataset and SparseDataset
/// (see the end of logistic_regression.cpp).
template <InputBatch Batch>
TrainResult train_logistic_regression(neural_network::Dense& layer,
                                      const data::BasicDataset<Batch>& data,
                                      const TrainingConfiguration& configuration,
                                      ClassificationLoss loss = ClassificationLoss::cross_entropy,
                                      const EpochCallback& on_epoch = {});

/// sigmoid(layer.forward(inputs)): [samples, inputs] -> probabilities [samples, outputs].
template <InputBatch Batch>
[[nodiscard]] Tensor predict_probabilities(const neural_network::Dense& layer, const Batch& inputs);

/// The loss of the layer's predictions on the dataset.
template <InputBatch Batch>
[[nodiscard]] Scalar
evaluate_logistic_regression(const neural_network::Dense& layer,
                             const data::BasicDataset<Batch>& data,
                             ClassificationLoss loss = ClassificationLoss::cross_entropy);

/// The largest eigenvalue of [X 1]^T [X 1] / N, the inputs with a column of ones for the bias,
/// by power iteration: multiply a vector by the matrix again and again, and it turns toward the
/// top eigenvector while its growth per step approaches the eigenvalue. The matrix itself is
/// never formed: each step is one product with X and one with X^T, so it works for sparse
/// inputs with tens of thousands of features. It stops after `iterations` steps or sooner, once
/// a step turns the vector by less than 1e-5.
///
/// At the start of training (every p = 0.5) the curvature of the cross-entropy is a quarter of
/// this matrix, so gradient descent can't overshoot with a learning rate below 8 / eigenvalue.
template <InputBatch Batch>
[[nodiscard]] double largest_input_eigenvalue(const Batch& inputs, Index iterations = 200);

/// Fraction of elements where (probability >= threshold) agrees with (target >= 0.5).
/// Throws std::invalid_argument if the shapes differ or are empty.
[[nodiscard]] Scalar classification_accuracy(const Tensor& probabilities, const Tensor& targets,
                                             Scalar threshold = Scalar{0.5F});

/// One band of predicted probabilities, [lower, upper), and what happened in it.
struct CalibrationBin {
    Scalar lower;
    Scalar upper;
    Index count;              ///< samples whose probability falls into the band
    Scalar mean_probability;  ///< their average predicted probability (0 if count is 0)
    Scalar fraction_positive; ///< the share of them whose target is 1 (0 if count is 0)
};

/// Splits [0, 1] into `bins` equal bands (the last one includes 1) and compares, in each band,
/// the average predicted probability with the share of targets that are 1. A calibrated model
/// has the two close: of the samples it gives p = 0.7, about 70% are 1.
/// Throws std::invalid_argument if the shapes differ or are empty, or bins is 0.
[[nodiscard]] std::vector<CalibrationBin> calibration_bins(const Tensor& probabilities,
                                                           const Tensor& targets, Index bins);

// Checkpoints use the dense layer's tensors ("weight" [outputs, inputs], "bias" [outputs]) with
// metadata {"model": "logistic", "format_version": "1"}, so a logistic model is never loaded as
// a plain dense layer by mistake.
void save_logistic(const std::filesystem::path& path, const neural_network::Dense& layer);
/// Throws std::runtime_error if the file is not a logistic regression checkpoint.
[[nodiscard]] neural_network::Dense load_logistic(const std::filesystem::path& path);

/// ONNX graph: "x" [batch, inputs] -> Gemm (transB = 1) -> "logit" -> Sigmoid -> "probability"
/// [batch, outputs].
[[nodiscard]] onnx::ModelBuilder logistic_to_onnx(const neural_network::Dense& layer);
void export_logistic_onnx(const std::filesystem::path& path, const neural_network::Dense& layer);

} // namespace dl::models
