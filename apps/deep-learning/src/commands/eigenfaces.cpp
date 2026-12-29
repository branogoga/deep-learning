#include "commands/eigenfaces.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands/figures.hpp"
#include "dl/image/faces.hpp"
#include "dl/image/image.hpp"
#include "dl/models/classification_metrics.hpp"
#include "dl/models/eigenfaces.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

struct EigenfacesOptions {
    std::string data_directory{"data/faces"};
    Index components{50};
    Index training_photos{5};
    Index unseen_people{10};
    bool normalize_brightness{false};
    std::string output;
    std::string figures_directory;
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string percent(double share) {
    return std::format("{:.1f}%", 100 * share);
}

/// The same eigenfaces, keeping only the first `count`.
models::Eigenfaces first_faces(const models::Eigenfaces& all, Index count) {
    models::Eigenfaces result = all;
    const Index pixels = all.mean.dim(1);
    result.faces = Tensor({count, pixels});
    std::copy_n(all.faces.data().begin(), count * pixels, result.faces.data().begin());
    result.variances.resize(count);
    return result;
}

/// The first `count` columns of a [rows, columns] matrix.
Tensor first_columns(const Tensor& matrix, Index count) {
    Tensor result({matrix.dim(0), count});
    for (Index i = 0; i < matrix.dim(0); ++i) {
        for (Index c = 0; c < count; ++c) {
            result(i, c) = matrix(i, c);
        }
    }
    return result;
}

/// The share of probes whose nearest gallery photo shows the same person.
double nearest_neighbor_accuracy(const Tensor& gallery, const std::vector<Index>& gallery_people,
                                 const Tensor& probes, const std::vector<Index>& probe_people) {
    const Tensor distances = models::pairwise_distances(probes, gallery);
    Index correct = 0;
    for (Index i = 0; i < probes.dim(0); ++i) {
        Index nearest = 0;
        for (Index j = 1; j < gallery.dim(0); ++j) {
            if (distances(i, j) < distances(i, nearest)) {
                nearest = j;
            }
        }
        correct += gallery_people[nearest] == probe_people[i] ? 1U : 0U;
    }
    return static_cast<double>(correct) / static_cast<double>(probes.dim(0));
}

image::GrayImage brighter(const image::GrayImage& photo, float amount) {
    image::GrayImage result = photo;
    for (float& pixel : result.pixels) {
        pixel = std::min(1.0F, pixel + amount);
    }
    return result;
}

/// Moved `pixels` to the right; the columns that come in from the left are black.
image::GrayImage shifted(const image::GrayImage& photo, int pixels) {
    image::GrayImage result = photo;
    for (int y = 0; y < photo.height; ++y) {
        for (int x = 0; x < photo.width; ++x) {
            result.pixels[static_cast<std::size_t>(y * photo.width + x)] =
                x >= pixels ? photo.at(x - pixels, y) : 0.0F;
        }
    }
    return result;
}

image::GrayImage mirrored(const image::GrayImage& photo) {
    image::GrayImage result = photo;
    for (int y = 0; y < photo.height; ++y) {
        for (int x = 0; x < photo.width; ++x) {
            result.pixels[static_cast<std::size_t>(y * photo.width + x)] =
                photo.at(photo.width - 1 - x, y);
        }
    }
    return result;
}

struct Verification {
    std::vector<double> same;      ///< distances between two photos of one person
    std::vector<double> different; ///< distances between photos of two people
};

/// The share of `distances` at most `threshold`.
double share_within(const std::vector<double>& sorted, double threshold) {
    return static_cast<double>(std::ranges::upper_bound(sorted, threshold) - sorted.begin()) /
           static_cast<double>(sorted.size());
}

void train_eigenfaces(const EigenfacesOptions& options) {
    const auto start = std::chrono::steady_clock::now();
    const std::vector<image::FacePhoto> photos = image::load_face_photos(options.data_directory);
    std::map<std::string, Index> person_index;
    std::vector<std::string> people;
    std::vector<Index> person_of(photos.size());
    std::vector<Index> photo_number(photos.size()); // 0, 1, ... within each person
    for (Index i = 0; i < photos.size(); ++i) {
        const auto [found, added] = person_index.try_emplace(photos[i].person, people.size());
        if (added) {
            people.push_back(photos[i].person);
        }
        person_of[i] = found->second;
        photo_number[i] = i > 0 && person_of[i - 1] == person_of[i] ? photo_number[i - 1] + 1 : 0;
    }
    std::vector<Index> photos_per_person(people.size(), 0);
    for (const Index person : person_of) {
        ++photos_per_person[person];
    }
    if (std::ranges::min(photos_per_person) <= options.training_photos) {
        throw std::invalid_argument(std::format(
            "train eigenfaces: every person needs more than {} photos (--training-photos)",
            options.training_photos));
    }
    if (options.unseen_people + 2 > people.size()) {
        throw std::invalid_argument(
            std::format("train eigenfaces: {} people, too few to keep {} unseen", people.size(),
                        options.unseen_people));
    }
    const int width = photos.front().image.width;
    const int height = photos.front().image.height;
    std::vector<image::GrayImage> images;
    images.reserve(photos.size());
    for (const image::FacePhoto& photo : photos) {
        images.push_back(photo.image);
    }
    const Tensor all_rows = models::images_as_rows(images); // also checks that the sizes agree

    std::cout << std::format("Faces: {} photos of {} people, {} x {} = {} pixels\n", photos.size(),
                             people.size(), width, height, all_rows.dim(1));
    std::cout << std::format("  loading took {:.1f} s\n", seconds_since(start));
    // What the eigenfaces see: the photos, or the photos with their brightness normalized.
    const auto prepare = [&](const image::GrayImage& photo) {
        return options.normalize_brightness ? image::normalized_brightness(photo) : photo;
    };
    std::vector<image::GrayImage> prepared;
    prepared.reserve(images.size());
    for (const image::GrayImage& photo : images) {
        prepared.push_back(prepare(photo));
    }
    if (options.normalize_brightness) {
        std::cout
            << "  every photo's brightness normalized: average 0.5, standard deviation 0.15\n";
    }

    // Identification: the first photos of everyone to learn from, the rest to test.
    std::vector<image::GrayImage> gallery_images;
    std::vector<image::GrayImage> probe_images;
    std::vector<image::GrayImage> probe_originals; // before prepare(), to change them
    std::vector<Index> gallery_people;
    std::vector<Index> probe_people;
    for (Index i = 0; i < photos.size(); ++i) {
        const bool gallery = photo_number[i] < options.training_photos;
        (gallery ? gallery_images : probe_images).push_back(prepared[i]);
        (gallery ? gallery_people : probe_people).push_back(person_of[i]);
        if (!gallery) {
            probe_originals.push_back(images[i]);
        }
    }
    const Tensor gallery_rows = models::images_as_rows(gallery_images);
    const Tensor probe_rows = models::images_as_rows(probe_images);
    std::cout << std::format("Who is it? Photos 1-{} of each person to learn from ({} photos), "
                             "the other {} to test\n",
                             options.training_photos, gallery_images.size(), probe_images.size());
    const auto fit_start = std::chrono::steady_clock::now();
    const Index identification_components = gallery_images.size() - 1;
    const models::Eigenfaces identification =
        models::fit_eigenfaces(gallery_rows, identification_components, width, height);
    const Tensor gallery_scores = identification.scores(gallery_rows);
    const Tensor probe_scores = identification.scores(probe_rows);
    std::cout << std::format("  eigenfaces of {} photos ({} x {} matrix instead of {} x {}): "
                             "{:.1f} s\n",
                             gallery_images.size(), gallery_images.size(), gallery_images.size(),
                             all_rows.dim(1), all_rows.dim(1), seconds_since(fit_start));
    std::cout << "  components  variance explained  test accuracy (nearest photo)\n";
    std::vector<Index> counts;
    for (const Index count : {Index{1}, Index{2}, Index{5}, Index{10}, Index{20}, Index{50},
                              Index{100}, identification_components}) {
        if (count <= identification_components && (counts.empty() || count > counts.back())) {
            counts.push_back(count);
        }
    }
    double explained = 0;
    Index next = 0;
    for (const Index count : counts) {
        for (; next < count; ++next) {
            explained += identification.variances[next];
        }
        std::cout << std::format(
            "  {:>10}  {:>18}  {:>13}\n", count, percent(explained / identification.total_variance),
            percent(nearest_neighbor_accuracy(first_columns(gallery_scores, count), gallery_people,
                                              first_columns(probe_scores, count), probe_people)));
    }
    std::cout << std::format(
        "  {:>10}  {:>18}  {:>13}\n", "all pixels", "",
        percent(nearest_neighbor_accuracy(gallery_rows, gallery_people, probe_rows, probe_people)));

    // The same test photos, changed, with the chosen number of components.
    const Index chosen = std::min(options.components, identification_components);
    const models::Eigenfaces chosen_faces = first_faces(identification, chosen);
    const Tensor chosen_gallery = first_columns(gallery_scores, chosen);
    std::cout << std::format("The test photos changed ({} components):\n", chosen);
    const auto changed_accuracy = [&](const auto& change) {
        std::vector<image::GrayImage> changed;
        changed.reserve(probe_images.size());
        for (const image::GrayImage& photo : probe_originals) {
            changed.push_back(prepare(change(photo)));
        }
        return nearest_neighbor_accuracy(chosen_gallery, gallery_people,
                                         chosen_faces.scores(models::images_as_rows(changed)),
                                         probe_people);
    };
    std::cout << std::format("  as they are:              {}\n",
                             percent(changed_accuracy([](const auto& p) { return p; })));
    std::cout << std::format(
        "  brighter (+0.2):          {}\n",
        percent(changed_accuracy([](const auto& p) { return brighter(p, 0.2F); })));
    for (const int pixels : {3, 6, 10}) {
        std::cout << std::format(
            "  {:>2} pixels to the right:   {}\n", pixels,
            percent(changed_accuracy([pixels](const auto& p) { return shifted(p, pixels); })));
    }
    std::cout << std::format("  mirrored:                 {}\n",
                             percent(changed_accuracy([](const auto& p) { return mirrored(p); })));

    // Verification on people the eigenfaces have never seen.
    const Index known_people = people.size() - options.unseen_people;
    std::vector<image::GrayImage> known_images;
    std::vector<image::GrayImage> unseen_images;
    std::vector<Index> unseen_people;
    for (Index i = 0; i < photos.size(); ++i) {
        if (person_of[i] < known_people) {
            known_images.push_back(prepared[i]);
        } else {
            unseen_images.push_back(prepared[i]);
            unseen_people.push_back(person_of[i]);
        }
    }
    const Tensor known_rows = models::images_as_rows(known_images);
    const Tensor unseen_rows = models::images_as_rows(unseen_images);
    const models::Eigenfaces all_known =
        models::fit_eigenfaces(known_rows, known_images.size() - 1, width, height);
    models::Eigenfaces verifier =
        first_faces(all_known, std::min(options.components, all_known.components()));
    const Tensor unseen_scores = verifier.scores(unseen_rows);
    const Tensor distances = models::pairwise_distances(unseen_scores, unseen_scores);
    Verification pairs;
    std::vector<Scalar> closeness;
    std::vector<Scalar> same_person;
    for (Index i = 0; i < unseen_images.size(); ++i) {
        for (Index j = i + 1; j < unseen_images.size(); ++j) {
            const bool same = unseen_people[i] == unseen_people[j];
            (same ? pairs.same : pairs.different).push_back(distances(i, j));
            closeness.push_back(-distances(i, j));
            same_person.push_back(same ? 1 : 0);
        }
    }
    std::ranges::sort(pairs.same);
    std::ranges::sort(pairs.different);
    std::cout << std::format("Is it the same person? {} people the eigenfaces never saw "
                             "(eigenfaces of the other {}: {} photos, {} components)\n",
                             options.unseen_people, known_people, known_images.size(),
                             verifier.components());
    std::cout << std::format("  {} pairs of photos of the same person, {} of two different "
                             "people\n",
                             pairs.same.size(), pairs.different.size());
    const Tensor closeness_tensor({closeness.size(), 1}, closeness);
    const Tensor same_tensor({same_person.size(), 1}, same_person);
    std::cout << std::format("  area under the ROC curve {:.4f}\n",
                             models::area_under_roc(closeness_tensor, same_tensor));

    // The equal error rate: the threshold where false accepts and false rejects are as common.
    double equal_threshold = pairs.same.front();
    double smallest_gap = 2;
    std::vector<double> candidates = pairs.same;
    candidates.insert(candidates.end(), pairs.different.begin(), pairs.different.end());
    std::ranges::sort(candidates);
    for (const double threshold : candidates) {
        const double false_accepts = share_within(pairs.different, threshold);
        const double false_rejects = 1 - share_within(pairs.same, threshold);
        if (std::abs(false_accepts - false_rejects) < smallest_gap) {
            smallest_gap = std::abs(false_accepts - false_rejects);
            equal_threshold = threshold;
        }
    }
    verifier.threshold = equal_threshold;
    verifier.normalized_brightness = options.normalize_brightness;
    std::cout << "  same person if the distance is at most:  false accepts  false rejects\n";
    for (const double factor : {0.6, 0.8, 1.0, 1.2, 1.4}) {
        const double threshold = factor * equal_threshold;
        std::cout << std::format("  {:>10.2f}{:<28}  {:>13}  {:>13}\n", threshold,
                                 factor == 1.0 ? " (equal error rate)" : "",
                                 percent(share_within(pairs.different, threshold)),
                                 percent(1 - share_within(pairs.same, threshold)));
    }

    if (!options.figures_directory.empty()) {
        // The mean face and the first eigenfaces, stretched to show their pattern.
        std::vector<image::GrayImage> tiles{
            models::row_as_image(identification.mean, 0, width, height)};
        for (Index k = 0; k < 11; ++k) {
            tiles.push_back(image::stretched_to_full_range(
                models::row_as_image(identification.faces, k, width, height)));
        }
        std::filesystem::create_directories(options.figures_directory);
        const auto eigenfaces_path =
            std::filesystem::path(options.figures_directory) / "eigenfaces.png";
        image::write_png(eigenfaces_path, image::montage(tiles, 6));
        std::cout << std::format("  {}\n", eigenfaces_path.string());

        // Rebuilt from more and more eigenfaces: a test photo of someone whose other photos the
        // eigenfaces were computed from, then a photo of someone they never saw.
        std::vector<image::GrayImage> steps;
        const auto rebuild = [&](const models::Eigenfaces& eigenfaces,
                                 const image::GrayImage& photo) {
            const Tensor scores = eigenfaces.scores(models::images_as_rows(std::vector{photo}));
            for (const Index count :
                 {Index{1}, Index{5}, Index{20}, Index{50}, Index{100}, eigenfaces.components()}) {
                steps.push_back(models::row_as_image(
                    eigenfaces.reconstruct(first_columns(scores, count)), 0, width, height));
            }
            steps.push_back(photo);
        };
        rebuild(identification, probe_images.front());
        rebuild(all_known, unseen_images.front());
        const auto reconstruction_path =
            std::filesystem::path(options.figures_directory) / "face_reconstruction.png";
        image::write_png(reconstruction_path, image::montage(steps, 7));
        std::cout << std::format("  {}\n", reconstruction_path.string());

        plot::Figure errors;
        errors.title = "Same person or not: the threshold trades one error for the other";
        errors.x_axis = {.label = "threshold on the distance"};
        errors.y_axis = {.label = "share of pairs (%)", .min = 0, .max = 100};
        plot::Series accepts{.label = "false accepts (different people called the same)",
                             .color = plot::colors::series[0]};
        plot::Series rejects{.label = "false rejects (the same person called different)",
                             .color = plot::colors::series[1]};
        const double largest = pairs.different.back();
        for (Index step = 0; step <= 200; ++step) {
            const double threshold = largest * static_cast<double>(step) / 200;
            accepts.x.push_back(threshold);
            accepts.y.push_back(100 * share_within(pairs.different, threshold));
            rejects.x.push_back(threshold);
            rejects.y.push_back(100 * (1 - share_within(pairs.same, threshold)));
        }
        errors.series = {accepts, rejects};
        save_figure(options.figures_directory, "face_verification.svg", errors);
    }
    if (!options.output.empty()) {
        models::save_eigenfaces(options.output, verifier);
        std::cout << std::format("Saved model to {} (use predict eigenfaces)\n", options.output);
    }
    std::cout << std::format("Total {:.1f} s\n", seconds_since(start));
}

} // namespace

void register_eigenfaces_commands(CLI::App& train, CLI::App& predict) {
    auto options = std::make_shared<EigenfacesOptions>();
    auto* command = train.add_subcommand(
        "eigenfaces", "Recognize and verify faces by principal components of their pixels");
    command
        ->add_option("--data", options->data_directory,
                     "A folder per person of PGM photos (bash scripts/download_faces.sh)")
        ->check(CLI::ExistingDirectory)
        ->capture_default_str();
    command
        ->add_option("--components", options->components,
                     "Eigenfaces kept for the changed photos and for verification")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--training-photos", options->training_photos,
                     "Photos of each person to learn from in identification; the rest test it")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--unseen-people", options->unseen_people,
                     "People left out of the eigenfaces, to test verification on")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_flag("--normalize-brightness", options->normalize_brightness,
                      "Give every photo the same average brightness and contrast first");
    command->add_option("--figures-directory", options->figures_directory,
                        "Also draw the eigenfaces, a reconstruction and the error rates here");
    command->add_option("-o,--output", options->output,
                        "Save the verification model (eigenfaces and threshold)");
    command->callback([options] { train_eigenfaces(*options); });

    struct PredictOptions {
        std::string model;
        std::vector<std::string> files;
    };
    auto predict_options = std::make_shared<PredictOptions>();
    auto* predictor = predict.add_subcommand(
        "eigenfaces", "Is the person in each photo the one in the first? (PGM files)");
    predictor->add_option("-m,--model", predict_options->model, "Model from train eigenfaces -o")
        ->required()
        ->check(CLI::ExistingFile);
    predictor->add_option("files", predict_options->files, "PGM photos: the first, then others")
        ->required()
        ->expected(2, -1)
        ->check(CLI::ExistingFile);
    predictor->callback([predict_options] {
        const models::Eigenfaces model = models::load_eigenfaces(predict_options->model);
        std::vector<image::GrayImage> images;
        for (const std::string& file : predict_options->files) {
            image::GrayImage photo = image::read_pgm(file);
            if (photo.width != model.width || photo.height != model.height) {
                std::cout << std::format("{}: {} x {}, resized to {} x {}\n", file, photo.width,
                                         photo.height, model.width, model.height);
                photo = image::resize(photo, model.width, model.height);
            }
            if (model.normalized_brightness) {
                photo = image::normalized_brightness(photo);
            }
            images.push_back(std::move(photo));
        }
        const Tensor scores = model.scores(models::images_as_rows(images));
        const Tensor distances = models::pairwise_distances(scores, scores);
        for (Index i = 1; i < images.size(); ++i) {
            const bool same = distances(0, i) <= model.threshold;
            std::cout << std::format("distance {:.2f} {} {:.2f}: {}: {}\n", distances(0, i),
                                     same ? "<=" : ">", model.threshold,
                                     same ? "the same person" : "a different person",
                                     predict_options->files[i]);
        }
    });
}

} // namespace dl::cli
