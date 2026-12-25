#pragma once

#include <vector>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::models {

/// The four counts of a yes/no classifier on labeled data, "positive" meaning class 1:
///
///                       predicted 1        predicted 0
///     actually 1     true positives     false negatives (missed)
///     actually 0     false positives    true negatives
///                    (false alarms)
struct ConfusionMatrix {
    Index true_positives{0};
    Index false_positives{0};
    Index true_negatives{0};
    Index false_negatives{0};

    [[nodiscard]] Index total() const noexcept {
        return true_positives + false_positives + true_negatives + false_negatives;
    }
    /// Share of all samples classified correctly.
    [[nodiscard]] double accuracy() const;
    /// Of the samples called 1, the share that are 1. NaN if none was called 1.
    [[nodiscard]] double precision() const;
    /// Of the samples that are 1, the share called 1 (sensitivity, true positive rate). NaN if
    /// there are none.
    [[nodiscard]] double recall() const;
    /// Of the samples that are 0, the share called 0 (true negative rate). NaN if there are none.
    [[nodiscard]] double specificity() const;
    /// Harmonic mean of precision and recall. NaN if either is.
    [[nodiscard]] double f1() const;
};

/// Calls a sample 1 when its probability is >= threshold and counts against the targets
/// (target >= 0.5 is class 1). Throws std::invalid_argument if the shapes differ or are empty.
[[nodiscard]] ConfusionMatrix confusion_matrix(const Tensor& probabilities, const Tensor& targets,
                                               Scalar threshold = Scalar{0.5F});

/// One point of the receiver operating characteristic: calling 1 at probability >= threshold
/// flags this share of the negatives (false positive rate) and of the positives (true positive
/// rate).
struct RocPoint {
    double threshold;
    double false_positive_rate;
    double true_positive_rate;
};

/// Every distinct threshold from strict to lenient: starts at (0, 0) (threshold above every
/// probability) and ends at (1, 1). Equal probabilities form one step. Throws
/// std::invalid_argument if the shapes differ, are empty, or one class is missing.
[[nodiscard]] std::vector<RocPoint> roc_curve(const Tensor& probabilities, const Tensor& targets);

/// Area under the ROC curve: the probability that a random positive gets a higher probability
/// than a random negative (ties count half). 1 is perfect ranking, 0.5 is guessing. Computed by
/// counting pairs, so it doesn't depend on any threshold. Same exceptions as roc_curve().
[[nodiscard]] double area_under_roc(const Tensor& probabilities, const Tensor& targets);

} // namespace dl::models
