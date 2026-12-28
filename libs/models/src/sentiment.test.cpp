#include "dl/models/sentiment.hpp"

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "dl/models/logistic_regression.hpp"

namespace dl::models {
namespace {

std::filesystem::path temp_path(const char* name) {
    return std::filesystem::path(::testing::TempDir()) / name;
}

/// "great" and "fun" push toward positive, "boring" toward negative.
SentimentModel hand_made_model(TextFeatures features = {}) {
    text::Vocabulary vocabulary{{"great", "boring", "fun", "not great"}};
    neural_network::Dense layer{Tensor({1, 4}, {2, -3, 1, -4}), Tensor({1}, {0.5F})};
    return SentimentModel{
        .vocabulary = std::move(vocabulary), .features = features, .layer = std::move(layer)};
}

TEST(Sentiment, AddsTheWeightsOfTheWordsInTheReview) {
    const SentimentModel model = hand_made_model();
    // "Great fun, GREAT!" has great and fun (presence: great counts once): z = 2 + 1 + 0.5.
    // "Boring." has z = -3 + 0.5. Unknown words add nothing: z = 0.5.
    const Tensor p = model.probabilities({"Great fun, GREAT!", "Boring.", "An okay film"});
    EXPECT_FLOAT_EQ(p[0], 1 / (1 + std::exp(-3.5F)));
    EXPECT_FLOAT_EQ(p[1], 1 / (1 + std::exp(2.5F)));
    EXPECT_FLOAT_EQ(p[2], 1 / (1 + std::exp(-0.5F)));

    SentimentModel counting = hand_made_model({.weighting = text::WordWeighting::counts});
    EXPECT_FLOAT_EQ(counting.probabilities({"Great fun, GREAT!"})[0], 1 / (1 + std::exp(-5.5F)));
}

TEST(Sentiment, WordPairsSeeNegation) {
    // With pairs, "not great" is a word of its own with weight -4: z = 2 - 4 + 0.5 = -1.5.
    const SentimentModel pairs = hand_made_model({.word_pairs = true});
    EXPECT_LT(pairs.probabilities({"Not great."})[0], 0.5F);
    const SentimentModel words = hand_made_model();
    EXPECT_GT(words.probabilities({"Not great."})[0], 0.5F) << "a bag of words misses the not";
}

TEST(Sentiment, CheckpointKeepsVocabularyAndFeatures) {
    const auto path = temp_path("sentiment.safetensors");
    const SentimentModel model =
        hand_made_model({.weighting = text::WordWeighting::counts, .word_pairs = true});
    save_sentiment(path, model);
    const SentimentModel loaded = load_sentiment(path);
    EXPECT_EQ(loaded.vocabulary.words(), model.vocabulary.words());
    EXPECT_EQ(loaded.features.weighting, text::WordWeighting::counts);
    EXPECT_TRUE(loaded.features.word_pairs);
    EXPECT_EQ(loaded.layer.weight().value, model.layer.weight().value);
    EXPECT_EQ(loaded.layer.bias().value, model.layer.bias().value);

    // A logistic checkpoint is not a sentiment one.
    save_logistic(path, model.layer);
    EXPECT_THROW((void)load_sentiment(path), std::runtime_error);
    std::filesystem::remove(path);
}

TEST(Sentiment, LearnsFromAFewReviews) {
    const std::vector<std::string> texts{"great fun",    "great movie",     "fun and great",
                                         "boring movie", "boring and dull", "dull"};
    const Tensor targets({6, 1}, {1, 1, 1, 0, 0, 0});
    std::vector<text::Document> documents;
    for (const std::string& review : texts) {
        documents.push_back(text_document(review, {}));
    }
    text::Vocabulary vocabulary = text::Vocabulary::build(documents, {.minimum_documents = 1});
    SentimentModel model{
        .vocabulary = std::move(vocabulary), .features = {}, .layer = neural_network::Dense(0, 1)};
    model.layer = neural_network::Dense(model.vocabulary.size(), 1);
    const data::SparseDataset dataset{.inputs = model.inputs(texts), .targets = targets};
    (void)train_logistic_regression(model.layer, dataset, {.epochs = 300, .learning_rate = 1});
    const Index great = *model.vocabulary.find("great");
    const Index boring = *model.vocabulary.find("boring");
    EXPECT_GT(model.layer.weight().value(0, great), 0);
    EXPECT_LT(model.layer.weight().value(0, boring), 0);
    EXPECT_GT(model.probabilities({"a great film"})[0], 0.5F);
    EXPECT_LT(model.probabilities({"so dull"})[0], 0.5F);
}

} // namespace
} // namespace dl::models
