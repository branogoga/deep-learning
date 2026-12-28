#include "commands/sentiment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "dl/data/movie_reviews.hpp"
#include "dl/models/classification_metrics.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/models/sentiment.hpp"
#include "dl/text/tokenizer.hpp"

namespace dl::cli {

namespace {

struct SentimentOptions {
    std::string data_directory{"data/imdb"};
    Index training_reviews{0}; ///< 0: all 25,000
    Index test_reviews{0};
    Index minimum_documents{5};
    Index maximum_vocabulary{0};
    std::string weighting{"presence"};
    bool word_pairs{false};
    std::string learning_rate{"auto"};
    Index epochs{1000};
    Scalar l2{0};
    Index log_every{100};
    Index shown_words{15};
    Index shown_mistakes{4};
    std::string output;
};

std::string with_thousands(Index value) {
    std::string digits = std::to_string(value);
    for (auto position = static_cast<std::ptrdiff_t>(digits.size()) - 3; position > 0;
         position -= 3) {
        digits.insert(static_cast<std::size_t>(position), ",");
    }
    return digits;
}

std::string megabytes(double bytes) {
    return bytes >= 1e9 ? std::format("{:.1f} GB", bytes / 1e9)
                        : std::format("{:.0f} MB", bytes / 1e6);
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string shortened(const std::string& text, std::size_t length) {
    std::string flat;
    for (std::size_t i = 0; i < text.size() && flat.size() < length; ++i) {
        if (text.compare(i, 6, "<br />") == 0) {
            flat += ' ';
            i += 5;
        } else {
            flat += text[i];
        }
    }
    return flat.size() < text.size() ? flat + "..." : flat;
}

void print_words(const models::SentimentModel& model, Index shown) {
    const Tensor& weight = model.layer.weight().value;
    std::vector<Index> order(model.vocabulary.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::stable_sort(order, [&](Index a, Index b) { return weight(0, a) > weight(0, b); });
    shown = std::min(shown, order.size() / 2);
    std::cout << std::format("Words that push toward positive and toward negative (weight; in how "
                             "many training reviews):\n");
    for (Index i = 0; i < shown; ++i) {
        const Index positive = order[i];
        const Index negative = order[order.size() - 1 - i];
        std::cout << std::format("  {:<22}{:>+8.3f}{:>7}      {:<22}{:>+8.3f}{:>7}\n",
                                 model.vocabulary.word(positive), weight(0, positive),
                                 model.vocabulary.document_count(positive),
                                 model.vocabulary.word(negative), weight(0, negative),
                                 model.vocabulary.document_count(negative));
    }
}

void train_sentiment(const SentimentOptions& options) {
    const auto start = std::chrono::steady_clock::now();
    const std::string directory = options.data_directory;
    const data::MovieReviews training = data::every_nth_review(
        data::read_movie_reviews(directory + "/train.tsv"), options.training_reviews);
    const data::MovieReviews test = data::every_nth_review(
        data::read_movie_reviews(directory + "/test.tsv"), options.test_reviews);
    const models::TextFeatures features{.weighting = options.weighting == "counts"
                                                         ? text::WordWeighting::counts
                                                         : text::WordWeighting::presence,
                                        .word_pairs = options.word_pairs};

    // Words, vocabulary (from the training reviews only) and bags of words.
    std::vector<text::Document> documents;
    documents.reserve(training.size());
    Index word_count = 0;
    for (const std::string& review : training.texts) {
        documents.push_back(models::text_document(review, features));
        word_count += documents.back().size();
    }
    text::Vocabulary vocabulary =
        text::Vocabulary::build(documents, {.minimum_documents = options.minimum_documents,
                                            .maximum_size = options.maximum_vocabulary});
    models::SentimentModel model{.vocabulary = std::move(vocabulary),
                                 .features = features,
                                 .layer = neural_network::Dense(0, 1)};
    model.layer = neural_network::Dense(model.vocabulary.size(), 1);
    const data::SparseDataset training_data{
        .inputs = text::bag_of_words(documents, model.vocabulary, features.weighting),
        .targets = training.targets};
    documents.clear();
    const data::SparseDataset test_data{.inputs = model.inputs(test.texts),
                                        .targets = test.targets};

    const SparseMatrix& inputs = training_data.inputs;
    const double dense_bytes =
        4.0 * static_cast<double>(inputs.rows()) * static_cast<double>(inputs.columns());
    // Values, column indices and row offsets.
    const double sparse_bytes = 4.0 * static_cast<double>(inputs.non_zeros()) +
                                8.0 * static_cast<double>(inputs.non_zeros()) +
                                8.0 * static_cast<double>(inputs.rows() + 1);
    std::cout << std::format("IMDB movie reviews: {} for training, {} for test ({})\n",
                             with_thousands(training.size()), with_thousands(test.size()),
                             directory);
    std::cout << std::format("  {} {} in the training reviews, {} distinct\n",
                             with_thousands(word_count),
                             features.word_pairs ? "words and word pairs" : "words",
                             with_thousands(model.vocabulary.distinct_words_seen()));
    std::cout << std::format("  vocabulary: {} used by at least {} training reviews{}\n",
                             with_thousands(model.vocabulary.size()), options.minimum_documents,
                             options.maximum_vocabulary > 0
                                 ? std::format(" (at most {})", options.maximum_vocabulary)
                                 : std::string{});
    std::cout << std::format("  inputs: {} of each word, a {} x {} sparse matrix with {} "
                             "non-zeros ({:.2f}%): {} instead of {} dense\n",
                             features.weighting == text::WordWeighting::counts ? "count"
                                                                               : "presence",
                             with_thousands(inputs.rows()), with_thousands(inputs.columns()),
                             with_thousands(inputs.non_zeros()), 100 * inputs.density(),
                             megabytes(sparse_bytes), megabytes(dense_bytes));

    const double eigenvalue = models::largest_input_eigenvalue(inputs);
    const Scalar learning_rate = options.learning_rate == "auto"
                                     ? static_cast<Scalar>(4.0 / eigenvalue)
                                     : std::stof(options.learning_rate);
    std::cout << std::format("  largest eigenvalue of X^T X / N: {:.2f}, so learning rates up "
                             "to {:.4f} are safe\n",
                             eigenvalue, 8.0 / eigenvalue);
    std::cout << std::format(
        "  loss cross-entropy, learning rate {:.4g}{}, {} epochs{}\n", learning_rate,
        options.learning_rate == "auto" ? " (auto: 4 / eigenvalue)" : "", options.epochs,
        options.l2 > 0 ? std::format(", L2 {}", options.l2) : std::string{});
    std::cout << std::format("  preparing took {:.1f} s\n", seconds_since(start));

    const auto training_start = std::chrono::steady_clock::now();
    (void)models::train_logistic_regression(
        model.layer, training_data,
        {.epochs = options.epochs, .learning_rate = learning_rate, .l2_regularization = options.l2},
        models::ClassificationLoss::cross_entropy, [&](const models::EpochReport& report) {
            if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
                report.epoch == options.epochs) {
                const Tensor p = models::predict_probabilities(model.layer, test_data.inputs);
                std::cout << std::format(
                    "  epoch {:>5}  loss {:.6f}  training accuracy {:>5.1f}%  test accuracy "
                    "{:>5.1f}%\n",
                    report.epoch, report.loss, 100 * report.accuracy.value_or(0),
                    100 * models::classification_accuracy(p, test_data.targets));
            }
        });
    std::cout << std::format("  training took {:.1f} s\n", seconds_since(training_start));

    print_words(model, options.shown_words);

    const Tensor probabilities = models::predict_probabilities(model.layer, test_data.inputs);
    const models::ConfusionMatrix matrix =
        models::confusion_matrix(probabilities, test_data.targets);
    std::cout << std::format("Test set ({} reviews):\n", with_thousands(test.size()));
    std::cout << std::format(
        "  cross-entropy {:.4f}, accuracy {:.2f}% (always answering positive: {:.1f}%)\n",
        models::evaluate_logistic_regression(model.layer, test_data), 100 * matrix.accuracy(),
        100.0 * static_cast<double>(matrix.true_positives + matrix.false_negatives) /
            static_cast<double>(matrix.total()));
    std::cout << std::format("  precision {:.1f}%, recall {:.1f}%, specificity {:.1f}%, area "
                             "under the ROC curve {:.4f}\n",
                             100 * matrix.precision(), 100 * matrix.recall(),
                             100 * matrix.specificity(),
                             models::area_under_roc(probabilities, test_data.targets));

    std::vector<Index> mistakes;
    for (Index i = 0; i < test.size(); ++i) {
        if ((probabilities[i] >= Scalar{0.5F}) != (test_data.targets[i] >= Scalar{0.5F})) {
            mistakes.push_back(i);
        }
    }
    std::ranges::sort(mistakes, [&](Index a, Index b) {
        return std::abs(probabilities[a] - 0.5F) > std::abs(probabilities[b] - 0.5F);
    });
    std::cout << std::format("Most confident mistakes ({} of {}):\n",
                             std::min(options.shown_mistakes, mistakes.size()),
                             with_thousands(mistakes.size()));
    for (Index m = 0; m < std::min(options.shown_mistakes, mistakes.size()); ++m) {
        const Index i = mistakes[m];
        std::cout << std::format("  {}/10, p = {:.3f}: \"{}\"\n", test.ratings[i], probabilities[i],
                                 shortened(test.texts[i], 150));
    }
    if (!options.output.empty()) {
        models::save_sentiment(options.output, model);
        std::cout << std::format("Saved model to {} (use predict sentiment)\n", options.output);
    }
}

} // namespace

void register_sentiment_commands(CLI::App& train, CLI::App& predict) {
    auto options = std::make_shared<SentimentOptions>();
    auto* command = train.add_subcommand(
        "sentiment", "Tell positive from negative movie reviews with logistic regression");
    command
        ->add_option("--data", options->data_directory,
                     "Folder with train.tsv and test.tsv (bash scripts/download_imdb.sh)")
        ->check(CLI::ExistingDirectory)
        ->capture_default_str();
    command
        ->add_option("--training-reviews", options->training_reviews,
                     "Use this many training reviews, spread over the file (0: all 25,000)")
        ->capture_default_str();
    command
        ->add_option("--test-reviews", options->test_reviews,
                     "Use this many test reviews (0: all 25,000)")
        ->capture_default_str();
    command
        ->add_option("--minimum-documents", options->minimum_documents,
                     "Keep words used by at least this many training reviews")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--vocabulary-size", options->maximum_vocabulary,
                     "Keep at most this many words, the most widely used (0: no limit)")
        ->capture_default_str();
    command
        ->add_option("--weighting", options->weighting,
                     "presence (1 if the word is there) or counts (how often)")
        ->check(CLI::IsMember({"presence", "counts"}))
        ->capture_default_str();
    command->add_flag("--word-pairs", options->word_pairs,
                      "Also count neighboring word pairs (\"not good\")");
    command
        ->add_option("--learning-rate,--lr", options->learning_rate,
                     "Learning rate, or auto: 4 / the largest eigenvalue of the inputs")
        ->capture_default_str();
    command->add_option("--epochs", options->epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--l2", options->l2, "L2 regularization strength")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    command->add_option("--log-every", options->log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--words-shown", options->shown_words, "How many words to list")
        ->capture_default_str();
    command->add_option("-o,--output", options->output, "Save the trained model");
    command->callback([options] {
        if (options->learning_rate != "auto") {
            try {
                if (!(std::stof(options->learning_rate) > 0)) {
                    throw std::invalid_argument("");
                }
            } catch (const std::exception&) {
                throw std::invalid_argument(
                    std::format("--learning-rate must be a positive number or auto, got '{}'",
                                options->learning_rate));
            }
        }
        train_sentiment(*options);
    });

    struct PredictOptions {
        std::string model;
        std::vector<std::string> texts;
        Index shown_words{5};
    };
    auto predict_options = std::make_shared<PredictOptions>();
    auto* predictor =
        predict.add_subcommand("sentiment", "Score reviews with a trained sentiment model");
    predictor->add_option("-m,--model", predict_options->model, "Model from train sentiment -o")
        ->required()
        ->check(CLI::ExistingFile);
    predictor->add_option("texts", predict_options->texts, "Reviews, one per argument")->required();
    predictor->callback([predict_options] {
        const models::SentimentModel model = models::load_sentiment(predict_options->model);
        const Tensor probabilities = model.probabilities(predict_options->texts);
        const SparseMatrix inputs = model.inputs(predict_options->texts);
        const Tensor& weight = model.layer.weight().value;
        for (Index i = 0; i < predict_options->texts.size(); ++i) {
            std::cout << std::format("p = {:.4f} {}: \"{}\"\n", probabilities[i],
                                     probabilities[i] >= 0.5F ? "positive" : "negative",
                                     shortened(predict_options->texts[i], 100));
            // The words that moved it most: weight times input.
            const auto columns = inputs.row_columns(i);
            const auto values = inputs.row_values(i);
            std::vector<Index> order(columns.size());
            std::iota(order.begin(), order.end(), Index{0});
            std::ranges::stable_sort(order, [&](Index a, Index b) {
                return std::abs(weight(0, columns[a]) * values[a]) >
                       std::abs(weight(0, columns[b]) * values[b]);
            });
            std::string words;
            for (Index k = 0; k < std::min(predict_options->shown_words, order.size()); ++k) {
                words += std::format("{}{} {:+.2f}", k == 0 ? "" : ", ",
                                     model.vocabulary.word(columns[order[k]]),
                                     weight(0, columns[order[k]]) * values[order[k]]);
            }
            std::cout << std::format("  {}{}bias {:+.2f}\n", words, words.empty() ? "" : ", ",
                                     model.layer.bias().value[0]);
        }
    });
}

} // namespace dl::cli
