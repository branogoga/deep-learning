#include "commands/spoken_word.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands/figures.hpp"
#include "dl/audio/spectrogram.hpp"
#include "dl/audio/speech_commands.hpp"
#include "dl/data/dataset.hpp"
#include "dl/models/classification_metrics.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/models/spoken_word.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

constexpr Index kHop = 160; // samples between spectrogram frames: 10 ms

struct SpokenWordOptions {
    std::string data_directory{"data/speech_commands"};
    std::string word{"yes"};
    std::string against{"no"};
    std::string features{"spectrogram"};
    Index mel_bands{40};
    std::string learning_rate{"auto"};
    Index epochs{1000};
    Scalar l2{0};
    Index log_every{100};
    std::string output;
    std::string figures_directory;
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

/// The clip, later by `milliseconds`: silence in front, the end cut off.
audio::Sound shifted(const audio::Sound& sound, Index milliseconds) {
    const Index samples = sound.samples.size();
    const Index shift =
        std::min(samples, milliseconds * static_cast<Index>(sound.sample_rate) / 1000);
    audio::Sound result{.sample_rate = sound.sample_rate,
                        .samples = std::vector<float>(samples, 0.0F)};
    std::copy(sound.samples.begin(), sound.samples.end() - static_cast<std::ptrdiff_t>(shift),
              result.samples.begin() + static_cast<std::ptrdiff_t>(shift));
    return result;
}

Tensor raw_features(const std::vector<audio::Sound>& sounds, models::SoundFeatures features,
                    Index mel_bands) {
    Tensor raw;
    for (Index clip = 0; clip < sounds.size(); ++clip) {
        const Tensor one = models::sound_features(sounds[clip], features, mel_bands);
        if (clip == 0) {
            raw = Tensor({sounds.size(), one.dim(1)});
        }
        std::ranges::copy(one.data(),
                          raw.data().begin() + static_cast<std::ptrdiff_t>(clip * one.dim(1)));
    }
    return raw;
}

/// A log-mel spectrogram [frames, bands] as a heatmap: time to the right, pitch upward.
plot::Figure spectrogram_figure(const Tensor& log_mel, std::string title, bool diverging) {
    const Index frames = log_mel.dim(0);
    const Index bands = log_mel.dim(1);
    plot::Heatmap heatmap{.columns = frames,
                          .rows = bands,
                          .values = std::vector<double>(frames * bands),
                          .x_min = 0,
                          .x_max =
                              static_cast<double>(frames * kHop) / models::kSpokenWordSampleRate,
                          .y_min = 0,
                          .y_max = static_cast<double>(bands),
                          .diverging = diverging};
    for (Index band = 0; band < bands; ++band) {
        for (Index frame = 0; frame < frames; ++frame) {
            heatmap.values[band * frames + frame] = log_mel(frame, band);
        }
    }
    plot::Figure figure;
    figure.title = std::move(title);
    figure.x_axis = {.label = "time (s)"};
    figure.y_axis = {.label = "mel band (low to high pitch)"};
    figure.heatmap = std::move(heatmap);
    return figure;
}

std::string percent(double share) {
    return std::format("{:.1f}%", 100 * share);
}

void train_spoken_word(const SpokenWordOptions& options) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::string> others;
    if (options.against == "all") {
        for (const std::string& word : audio::speech_command_words(options.data_directory)) {
            if (word != options.word) {
                others.push_back(word);
            }
        }
    } else {
        others.push_back(options.against);
    }
    std::vector<std::string> words{options.word};
    words.insert(words.end(), others.begin(), others.end());
    const std::vector<audio::SpokenWord> clips =
        audio::load_speech_commands(options.data_directory, words);

    std::vector<audio::Sound> training_sounds;
    std::vector<audio::Sound> test_sounds;
    std::vector<Scalar> training_targets;
    std::vector<Scalar> test_targets;
    std::set<std::string> training_speakers;
    std::set<std::string> test_speakers;
    for (const audio::SpokenWord& clip : clips) {
        const bool test = audio::speaker_in_test(clip.speaker);
        (test ? test_sounds : training_sounds).push_back(clip.sound);
        (test ? test_targets : training_targets).push_back(clip.word == options.word ? 1 : 0);
        (test ? test_speakers : training_speakers).insert(clip.speaker);
    }
    const auto count_of = [](const std::vector<Scalar>& targets) {
        return static_cast<Index>(std::ranges::count(targets, Scalar{1}));
    };
    const models::SoundFeatures features = options.features == "average"
                                               ? models::SoundFeatures::average
                                               : models::SoundFeatures::spectrogram;
    const Tensor training_raw = raw_features(training_sounds, features, options.mel_bands);
    models::SpokenWordModel model{.word = options.word,
                                  .against =
                                      options.against == "all" ? "any other word" : options.against,
                                  .features = features,
                                  .mel_bands = options.mel_bands,
                                  .standardization = data::fit_standardization(training_raw),
                                  .layer = neural_network::Dense(training_raw.dim(1), 1)};
    const data::Dataset training{.inputs = data::standardize(training_raw, model.standardization),
                                 .targets = Tensor({training_sounds.size(), 1}, training_targets)};
    const data::Dataset test{.inputs = model.inputs(test_sounds),
                             .targets = Tensor({test_sounds.size(), 1}, test_targets)};

    std::cout << std::format("Speech Commands: \"{}\" against {} ({} clips, one second each at "
                             "16 kHz)\n",
                             options.word,
                             options.against == "all"
                                 ? std::format("the {} other words", others.size())
                                 : std::format("\"{}\"", options.against),
                             clips.size());
    std::cout << std::format("  training: {} clips ({} \"{}\") from {} speakers\n",
                             training_sounds.size(), count_of(training_targets), options.word,
                             training_speakers.size());
    std::cout << std::format("  test:     {} clips ({} \"{}\") from {} other speakers\n",
                             test_sounds.size(), count_of(test_targets), options.word,
                             test_speakers.size());
    const Index frames = 1 + (models::kSpokenWordSampleRate - 400) / kHop;
    std::cout << std::format(
        "  inputs: {}, standardized\n",
        features == models::SoundFeatures::spectrogram
            ? std::format("the log-mel spectrogram, {} frames x {} bands = {} numbers", frames,
                          options.mel_bands, training_raw.dim(1))
            : std::format("the log-mel spectrogram averaged over time, {} numbers",
                          training_raw.dim(1)));
    const double eigenvalue = models::largest_input_eigenvalue(training.inputs);
    const Scalar learning_rate = options.learning_rate == "auto"
                                     ? static_cast<Scalar>(4.0 / eigenvalue)
                                     : std::stof(options.learning_rate);
    std::cout << std::format(
        "  largest eigenvalue of X^T X / N: {:.2f}, learning rate {:.4g}{}, "
        "{} epochs{}\n",
        eigenvalue, learning_rate, options.learning_rate == "auto" ? " (auto: 4 / eigenvalue)" : "",
        options.epochs, options.l2 > 0 ? std::format(", L2 {}", options.l2) : std::string{});
    std::cout << std::format("  preparing took {:.1f} s\n", seconds_since(start));

    const auto training_start = std::chrono::steady_clock::now();
    (void)models::train_logistic_regression(
        model.layer, training,
        {.epochs = options.epochs, .learning_rate = learning_rate, .l2_regularization = options.l2},
        models::ClassificationLoss::cross_entropy, [&](const models::EpochReport& report) {
            if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
                report.epoch == options.epochs) {
                const Tensor p = models::predict_probabilities(model.layer, test.inputs);
                std::cout << std::format("  epoch {:>5}  loss {:.6f}  training accuracy {:>6}  "
                                         "test accuracy {:>6}\n",
                                         report.epoch, report.loss,
                                         percent(report.accuracy.value_or(0)),
                                         percent(models::classification_accuracy(p, test.targets)));
            }
        });
    std::cout << std::format("  training took {:.1f} s\n", seconds_since(training_start));

    const Tensor probabilities = models::predict_probabilities(model.layer, test.inputs);
    const models::ConfusionMatrix matrix = models::confusion_matrix(probabilities, test.targets);
    const double positives = static_cast<double>(matrix.true_positives + matrix.false_negatives) /
                             static_cast<double>(matrix.total());
    std::cout << std::format("Test set ({} clips of new speakers):\n", test_sounds.size());
    std::cout << std::format("  cross-entropy {:.4f}, accuracy {} (always answering the more "
                             "common word: {})\n",
                             models::evaluate_logistic_regression(model.layer, test),
                             percent(matrix.accuracy()),
                             percent(std::max(positives, 1 - positives)));
    std::cout << std::format("  precision {}, recall {}, specificity {}, area under the ROC curve "
                             "{:.4f}\n",
                             percent(matrix.precision()), percent(matrix.recall()),
                             percent(matrix.specificity()),
                             models::area_under_roc(probabilities, test.targets));

    // The same test clips, with every word starting a little later.
    std::cout << "The same test clips, every word moved later in time:\n";
    for (const Index milliseconds : {Index{0}, Index{50}, Index{100}, Index{200}}) {
        std::vector<audio::Sound> moved;
        moved.reserve(test_sounds.size());
        for (const audio::Sound& sound : test_sounds) {
            moved.push_back(shifted(sound, milliseconds));
        }
        const Tensor p = model.probabilities(moved);
        std::cout << std::format("  {:>4} ms later: accuracy {}\n", milliseconds,
                                 percent(models::classification_accuracy(p, test.targets)));
    }

    if (!options.figures_directory.empty() && features == models::SoundFeatures::spectrogram) {
        Tensor weights({frames, options.mel_bands});
        std::ranges::copy(model.layer.weight().value.data(), weights.data().begin());
        save_figure(options.figures_directory, "spoken_word_weights.svg",
                    spectrogram_figure(weights,
                                       std::format("Weights: blue for \"{}\", orange for \"{}\"",
                                                   options.word, model.against),
                                       true));
    }
    if (!options.output.empty()) {
        models::save_spoken_word(options.output, model);
        std::cout << std::format("Saved model to {} (use predict spoken-word)\n", options.output);
    }
}

} // namespace

void register_spoken_word_commands(CLI::App& app, CLI::App& train, CLI::App& predict) {
    auto options = std::make_shared<SpokenWordOptions>();
    auto* command = train.add_subcommand(
        "spoken-word", "Tell a spoken word from another (\"yes\" from \"no\") with one neuron");
    command
        ->add_option("--data", options->data_directory,
                     "Speech Commands folder (bash scripts/download_speech_commands.sh)")
        ->check(CLI::ExistingDirectory)
        ->capture_default_str();
    command->add_option("--word", options->word, "The word to recognize")->capture_default_str();
    command
        ->add_option("--against", options->against,
                     "The word to tell it from, or all (every other word)")
        ->capture_default_str();
    command
        ->add_option("--features", options->features,
                     "spectrogram (every frame) or average (over time)")
        ->check(CLI::IsMember({"spectrogram", "average"}))
        ->capture_default_str();
    command->add_option("--mel-bands", options->mel_bands, "Mel bands of the spectrogram")
        ->check(CLI::Range(Index{1}, Index{128}))
        ->capture_default_str();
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
    command->add_option("--figures-directory", options->figures_directory,
                        "Also draw the weights as a figure here");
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
        train_spoken_word(*options);
    });

    struct PredictOptions {
        std::string model;
        std::vector<std::string> files;
    };
    auto predict_options = std::make_shared<PredictOptions>();
    auto* predictor = predict.add_subcommand(
        "spoken-word", "Is each recording the word? (16 kHz, 16-bit WAV files)");
    predictor->add_option("-m,--model", predict_options->model, "Model from train spoken-word -o")
        ->required()
        ->check(CLI::ExistingFile);
    predictor->add_option("files", predict_options->files, "WAV files")
        ->required()
        ->check(CLI::ExistingFile);
    predictor->callback([predict_options] {
        const models::SpokenWordModel model = models::load_spoken_word(predict_options->model);
        for (const std::string& file : predict_options->files) {
            const audio::Sound sound = audio::read_wav(file);
            const Tensor p = model.probabilities(std::vector<audio::Sound>{sound});
            std::cout << std::format("p = {:.4f} \"{}\": {} ({:.2f} s)\n", p[0],
                                     p[0] >= 0.5F ? model.word : model.against, file,
                                     sound.seconds());
        }
    });

    struct SpectrogramOptions {
        std::string file;
        std::string output{"spectrogram.svg"};
        Index mel_bands{40};
    };
    auto spectrogram_options = std::make_shared<SpectrogramOptions>();
    auto* drawer = app.add_subcommand(
        "spectrogram", "Draw the log-mel spectrogram of a WAV file (16-bit PCM) as SVG");
    drawer->add_option("file", spectrogram_options->file, "WAV file")
        ->required()
        ->check(CLI::ExistingFile);
    drawer->add_option("-o,--output", spectrogram_options->output, "SVG file to write")
        ->capture_default_str();
    drawer->add_option("--mel-bands", spectrogram_options->mel_bands, "Mel bands")
        ->check(CLI::Range(Index{1}, Index{128}))
        ->capture_default_str();
    drawer->callback([spectrogram_options] {
        const audio::Sound sound = audio::read_wav(spectrogram_options->file);
        const audio::SpectrogramOptions frames{
            .frame_length = static_cast<Index>(sound.sample_rate) / 40,
            .hop_length = static_cast<Index>(sound.sample_rate) / 100,
            .fft_size = 512};
        Index fft_size = 1;
        while (fft_size < frames.frame_length) {
            fft_size *= 2;
        }
        const audio::SpectrogramOptions sized{.frame_length = frames.frame_length,
                                              .hop_length = frames.hop_length,
                                              .fft_size = fft_size};
        const Tensor log_mel =
            audio::log_mel_spectrogram(sound, spectrogram_options->mel_bands, sized);
        float loudest = 0;
        for (const float sample : sound.samples) {
            loudest = std::max(loudest, std::abs(sample));
        }
        std::cout << std::format("{}: {:.2f} s at {} Hz, {} samples, loudest sample {:.3f}\n",
                                 spectrogram_options->file, sound.seconds(), sound.sample_rate,
                                 sound.samples.size(), loudest);
        std::cout << std::format("  {} frames of 25 ms every 10 ms, {}-point transforms, {} mel "
                                 "bands\n",
                                 log_mel.dim(0), fft_size, log_mel.dim(1));
        plot::Figure figure = spectrogram_figure(
            log_mel,
            std::format("Log-mel spectrogram of {}",
                        std::filesystem::path(spectrogram_options->file).filename().string()),
            false);
        figure.heatmap->x_max =
            static_cast<double>(log_mel.dim(0) * sized.hop_length) / sound.sample_rate;
        plot::save_svg(spectrogram_options->output, figure);
        std::cout << std::format("Wrote {}\n", spectrogram_options->output);
    });
}

void generate_sound_figures(const std::filesystem::path& directory,
                            const std::filesystem::path& speech_data) {
    // Spectral leakage: a loud tone between two frequency bins and a quiet one 100 times weaker,
    // in one 512-sample frame, with and without a Hann window.
    constexpr Index n = 512;
    constexpr double rate = 16000;
    std::vector<double> frame(n);
    for (Index t = 0; t < n; ++t) {
        const double time = static_cast<double>(t) / rate;
        frame[t] = std::sin(2 * std::numbers::pi * 1100 * time) +
                   0.01 * std::sin(2 * std::numbers::pi * 2500 * time);
    }
    const std::vector<double> window = audio::hann_window(n);
    std::vector<double> windowed(n);
    for (Index t = 0; t < n; ++t) {
        windowed[t] = frame[t] * window[t];
    }
    plot::Figure leakage;
    leakage.title = "A tone at 1100 Hz and one 100 times weaker at 2500 Hz";
    leakage.x_axis = {.label = "frequency (Hz)", .min = 0, .max = 4000};
    leakage.y_axis = {.label = "power (dB below the loudest bin)", .min = -120, .max = 0};
    const std::pair<const char*, const std::vector<double>*> versions[]{{"no window", &frame},
                                                                        {"Hann window", &windowed}};
    for (Index version = 0; version < 2; ++version) {
        const std::vector<double> power = audio::power_spectrum(*versions[version].second, n);
        const double loudest = *std::ranges::max_element(power);
        plot::Series series{.label = versions[version].first,
                            .color = plot::colors::series[version]};
        for (Index k = 0; k < power.size(); ++k) {
            series.x.push_back(static_cast<double>(k) * rate / n);
            series.y.push_back(10 * std::log10(power[k] / loudest + 1e-30));
        }
        leakage.series.push_back(std::move(series));
    }
    save_figure(directory, "fourier_leakage.svg", leakage);

    if (!std::filesystem::exists(speech_data / "yes") ||
        !std::filesystem::exists(speech_data / "no")) {
        std::cout << std::format("  skipped the spectrograms: {} not found (run bash "
                                 "scripts/download_speech_commands.sh)\n",
                                 speech_data.string());
        return;
    }
    // One speaker saying both words: the first speaker (by id) with a clip of each.
    const std::vector<audio::SpokenWord> clips =
        audio::load_speech_commands(speech_data, {"yes", "no"});
    std::set<std::string> said_yes;
    for (const audio::SpokenWord& clip : clips) {
        if (clip.word == "yes") {
            said_yes.insert(clip.speaker);
        }
    }
    for (const audio::SpokenWord& candidate : clips) {
        if (candidate.word != "no" || !said_yes.contains(candidate.speaker)) {
            continue;
        }
        for (const std::string word : {"yes", "no"}) {
            const auto clip = std::ranges::find_if(clips, [&](const audio::SpokenWord& one) {
                return one.word == word && one.speaker == candidate.speaker;
            });
            save_figure(directory, std::format("spectrogram_{}.svg", word),
                        spectrogram_figure(audio::log_mel_spectrogram(clip->sound, 40),
                                           std::format("\"{}\", log-mel spectrogram", word),
                                           false));
        }
        break;
    }
}

} // namespace dl::cli
