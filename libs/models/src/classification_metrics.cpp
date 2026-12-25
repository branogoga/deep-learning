#include "dl/models/classification_metrics.hpp"

#include <algorithm>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace dl::models {

namespace {

constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();

double ratio(Index numerator, Index denominator) {
    return denominator == 0 ? kNotANumber
                            : static_cast<double>(numerator) / static_cast<double>(denominator);
}

void require_same_shape(const Tensor& probabilities, const Tensor& targets, const char* caller) {
    if (probabilities.size() == 0 || probabilities.shape() != targets.shape()) {
        throw std::invalid_argument(
            std::format("{}: need equal, non-empty shapes (probabilities={}, targets={})", caller,
                        to_string(probabilities.shape()), to_string(targets.shape())));
    }
}

bool is_positive(Scalar target) {
    return target >= Scalar{0.5F};
}

/// (probability, is positive) pairs sorted by probability, highest first, and the class counts.
struct Ranking {
    std::vector<std::pair<double, bool>> samples;
    Index positives{0};
    Index negatives{0};
};

Ranking rank(const Tensor& probabilities, const Tensor& targets, const char* caller) {
    require_same_shape(probabilities, targets, caller);
    Ranking ranking;
    for (Index i = 0; i < probabilities.size(); ++i) {
        const bool positive = is_positive(targets[i]);
        ranking.samples.emplace_back(probabilities[i], positive);
        ++(positive ? ranking.positives : ranking.negatives);
    }
    if (ranking.positives == 0 || ranking.negatives == 0) {
        throw std::invalid_argument(std::format("{}: needs samples of both classes", caller));
    }
    std::ranges::sort(ranking.samples, [](const auto& first, const auto& second) {
        return first.first > second.first;
    });
    return ranking;
}

} // namespace

double ConfusionMatrix::accuracy() const {
    return ratio(true_positives + true_negatives, total());
}
double ConfusionMatrix::precision() const {
    return ratio(true_positives, true_positives + false_positives);
}
double ConfusionMatrix::recall() const {
    return ratio(true_positives, true_positives + false_negatives);
}
double ConfusionMatrix::specificity() const {
    return ratio(true_negatives, true_negatives + false_positives);
}
double ConfusionMatrix::f1() const {
    const double p = precision();
    const double r = recall();
    return p + r == 0.0 ? 0.0 : 2.0 * p * r / (p + r); // NaN propagates
}

ConfusionMatrix confusion_matrix(const Tensor& probabilities, const Tensor& targets,
                                 Scalar threshold) {
    require_same_shape(probabilities, targets, "confusion_matrix");
    ConfusionMatrix matrix;
    for (Index i = 0; i < probabilities.size(); ++i) {
        const bool predicted = probabilities[i] >= threshold;
        const bool actual = is_positive(targets[i]);
        if (predicted) {
            ++(actual ? matrix.true_positives : matrix.false_positives);
        } else {
            ++(actual ? matrix.false_negatives : matrix.true_negatives);
        }
    }
    return matrix;
}

std::vector<RocPoint> roc_curve(const Tensor& probabilities, const Tensor& targets) {
    const Ranking ranking = rank(probabilities, targets, "roc_curve");
    std::vector<RocPoint> curve{{.threshold = std::numeric_limits<double>::infinity(),
                                 .false_positive_rate = 0.0,
                                 .true_positive_rate = 0.0}};
    Index true_positives = 0;
    Index false_positives = 0;
    for (Index i = 0; i < ranking.samples.size(); ++i) {
        ++(ranking.samples[i].second ? true_positives : false_positives);
        // Samples with equal probabilities are called 1 together: one point after the last.
        const bool last_of_tie = i + 1 == ranking.samples.size() ||
                                 ranking.samples[i + 1].first != ranking.samples[i].first;
        if (last_of_tie) {
            curve.push_back({.threshold = ranking.samples[i].first,
                             .false_positive_rate = ratio(false_positives, ranking.negatives),
                             .true_positive_rate = ratio(true_positives, ranking.positives)});
        }
    }
    return curve;
}

double area_under_roc(const Tensor& probabilities, const Tensor& targets) {
    const Ranking ranking = rank(probabilities, targets, "area_under_roc");
    // Walk from the highest probability down. Every positive outranks the negatives still to
    // come; within a group of equal probabilities, positive-negative pairs count half.
    double wins = 0.0;
    Index negatives_seen = 0;
    for (Index first = 0; first < ranking.samples.size();) {
        Index last = first;
        Index positives_in_group = 0;
        Index negatives_in_group = 0;
        while (last < ranking.samples.size() &&
               ranking.samples[last].first == ranking.samples[first].first) {
            ++(ranking.samples[last].second ? positives_in_group : negatives_in_group);
            ++last;
        }
        const Index negatives_below = ranking.negatives - negatives_seen - negatives_in_group;
        wins +=
            static_cast<double>(positives_in_group) *
            (static_cast<double>(negatives_below) + 0.5 * static_cast<double>(negatives_in_group));
        negatives_seen += negatives_in_group;
        first = last;
    }
    return wins / (static_cast<double>(ranking.positives) * static_cast<double>(ranking.negatives));
}

} // namespace dl::models
