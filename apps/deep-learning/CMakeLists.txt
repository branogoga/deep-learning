add_executable(deep-learning
    src/main.cpp
    src/commands/dense.cpp
    src/commands/formatting.cpp
    src/commands/logistic.cpp
    src/commands/clusters.cpp
    src/commands/classification_report.cpp
    src/commands/data_files.cpp
    src/commands/correlations.cpp
    src/commands/sentiment.cpp
    src/commands/spoken_word.cpp
    src/commands/eigenfaces.cpp
    src/commands/separability.cpp
    src/commands/optimizers.cpp
    src/commands/iris.cpp
    src/commands/benchmark.cpp
    src/commands/breast_cancer.cpp
    src/commands/polynomial.cpp
    src/commands/housing.cpp
    src/commands/figures.cpp
    src/commands/polynomial_figures.cpp
    src/commands/housing_figures.cpp
    src/commands/logistic_figures.cpp)

target_include_directories(deep-learning PRIVATE src)
# Lets the commands find datasets/ in the source tree when run from the build directory.
target_compile_definitions(deep-learning PRIVATE DL_SOURCE_DIRECTORY="${PROJECT_SOURCE_DIR}")
target_link_libraries(deep-learning PRIVATE
    dl::models
    dl::plot
    CLI11::CLI11
    dl::project_options)

# Short alias: `dl` is a symlink to `deep-learning` next to it in the build directory.
set(_dl_alias ${CMAKE_CURRENT_BINARY_DIR}/dl)
add_custom_command(TARGET deep-learning POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:deep-learning> ${_dl_alias}
    BYPRODUCTS ${_dl_alias}
    COMMENT "Linking alias dl -> deep-learning")

if(DL_BUILD_TESTS)
    # End-to-end smoke tests: fit a plane, save it, load it back, predict and export.
    set(_plane_model ${CMAKE_CURRENT_BINARY_DIR}/smoke_plane.safetensors)
    add_test(NAME cli.train
        COMMAND deep-learning train dense --weights 3,-2 --bias 1 --noise 0 --log-every 250
                --output ${_plane_model})
    add_test(NAME cli.predict
        COMMAND deep-learning predict dense --model ${_plane_model} -- 1,2 -1,0.5)
    add_test(NAME cli.export
        COMMAND deep-learning export dense --model ${_plane_model}
                --output ${CMAKE_CURRENT_BINARY_DIR}/smoke_plane.onnx)
    # The `dl` alias must behave exactly like `deep-learning`.
    add_test(NAME cli.alias_dl
        COMMAND ${_dl_alias} predict dense --model ${_plane_model} 1,2)

    set_tests_properties(cli.train PROPERTIES FIXTURES_SETUP plane_model)
    set_tests_properties(cli.export PROPERTIES FIXTURES_REQUIRED plane_model)
    # Trained on z = 3x - 2y + 1: (1, 2) -> 0 and (-1, 0.5) -> -3.
    set_tests_properties(cli.predict PROPERTIES
        FIXTURES_REQUIRED plane_model
        PASS_REGULAR_EXPRESSION "x = \\(1\\.0000, 2\\.0000\\) -> y = -?0\\.0000\nx = \\(-1\\.0000, 0\\.5000\\) -> y = -3\\.0000")
    set_tests_properties(cli.alias_dl PROPERTIES
        FIXTURES_REQUIRED plane_model
        PASS_REGULAR_EXPRESSION "x = \\(1\\.0000, 2\\.0000\\) -> y = -?0\\.0000")

    # Logistic regression: AND is learned exactly; the model is saved, loaded and exported.
    set(_and_model ${CMAKE_CURRENT_BINARY_DIR}/smoke_and.safetensors)
    add_test(NAME cli.train_logistic
        COMMAND deep-learning train logistic --gate and --log-every 1000 --output ${_and_model})
    add_test(NAME cli.predict_logistic
        COMMAND deep-learning predict logistic --model ${_and_model} 1,1 0.5,0.5)
    add_test(NAME cli.export_logistic
        COMMAND deep-learning export logistic --model ${_and_model}
                --output ${CMAKE_CURRENT_BINARY_DIR}/smoke_and.onnx)
    set_tests_properties(cli.train_logistic PROPERTIES
        FIXTURES_SETUP and_model
        PASS_REGULAR_EXPRESSION "accuracy 100%\\)\n.*\n.*\n   0   0       0       0\\.0000       0\n   0   1       0       0\\.0202       0\n   1   0       0       0\\.0202       0\n   1   1       1       0\\.9717       1")
    set_tests_properties(cli.predict_logistic PROPERTIES
        FIXTURES_REQUIRED and_model
        PASS_REGULAR_EXPRESSION "x = \\(1\\.0000, 1\\.0000\\) -> p = 0\\.9717 -> 1\nx = \\(0\\.5000, 0\\.5000\\) -> p = 0\\.0202 -> 0")
    set_tests_properties(cli.export_logistic PROPERTIES FIXTURES_REQUIRED and_model)
    # XOR is not linearly separable: the best one neuron can do is p = 0.5 everywhere (loss ln 2).
    add_test(NAME cli.logistic_xor
        COMMAND deep-learning train logistic --gate xor --log-every 1000)
    set_tests_properties(cli.logistic_xor PROPERTIES
        PASS_REGULAR_EXPRESSION "cross-entropy 0\\.693147")

    # XOR made separable: a product input, or a hidden layer of OR and NAND neurons. A disc in a
    # ring needs the squares of the inputs; with them one neuron gets every test point right.
    add_test(NAME cli.xor_product COMMAND deep-learning train xor --features product)
    set_tests_properties(cli.xor_product PROPERTIES
        PASS_REGULAR_EXPRESSION "cross-entropy 0\\.012988, accuracy 100\\.0%")
    add_test(NAME cli.xor_gates COMMAND deep-learning train xor --features gates)
    set_tests_properties(cli.xor_gates PROPERTIES
        PASS_REGULAR_EXPRESSION "cross-entropy 0\\.009223, accuracy 100\\.0%")
    add_test(NAME cli.shapes_ring COMMAND deep-learning train shapes --shape ring)
    set_tests_properties(cli.shapes_ring PROPERTIES
        PASS_REGULAR_EXPRESSION "test accuracy 35\\.4%")
    add_test(NAME cli.shapes_ring_quadratic
        COMMAND deep-learning train shapes --shape ring --features quadratic)
    set_tests_properties(cli.shapes_ring_quadratic PROPERTIES
        PASS_REGULAR_EXPRESSION "test accuracy 100\\.0%")

    # Optimizers: on the narrow valley Nesterov needs the fewest steps of the first-order methods
    # and Newton one; turning the valley costs AdaGrad its advantage (7 steps, then 186). On the
    # standardized tumors every method gets close; L-BFGS and Newton in a handful of iterations.
    add_test(NAME cli.optimizers_valley COMMAND deep-learning optimizers --problem valley)
    set_tests_properties(cli.optimizers_valley PROPERTIES
        PASS_REGULAR_EXPRESSION "Nesterov +0\\.0178 +92 .*AdaGrad +10 +7 .*Newton +- +1 ")
    add_test(NAME cli.optimizers_tilted_valley
        COMMAND deep-learning optimizers --problem tilted-valley)
    set_tests_properties(cli.optimizers_tilted_valley PROPERTIES
        PASS_REGULAR_EXPRESSION "AdaGrad +3\\.16 +186 ")
    add_test(NAME cli.optimizers_tumors
        COMMAND deep-learning optimizers --problem tumors --standardize --epochs 200
                --rates-per-decade 2)
    set_tests_properties(cli.optimizers_tumors PROPERTIES
        PASS_REGULAR_EXPRESSION "Nesterov +3\\.16 +76 .*L-BFGS +- +13 \\(14 evaluations\\).*Newton +- +6 ")

    # Two Gaussian clusters: logistic regression comes within half a point of the best possible
    # classifier; 20 far outliers tilt least squares by 12 degrees and leave logistic regression
    # unchanged.
    add_test(NAME cli.train_clusters COMMAND deep-learning train clusters --log-every 1000)
    set_tests_properties(cli.train_clusters PROPERTIES
        PASS_REGULAR_EXPRESSION "logistic regression +0\\.3382 +85\\.8% +84\\.4%")
    add_test(NAME cli.clusters_outliers
        COMMAND deep-learning train clusters --outliers 20 --log-every 1000)
    set_tests_properties(cli.clusters_outliers PROPERTIES
        PASS_REGULAR_EXPRESSION "logistic regression +0\\.3382 +86\\.3% +84\\.4% +0\\.8°\n.*\n  least squares +- +80\\.0% +79\\.6% +12\\.4°")

    # Bishop's polynomial fit: degree 9 passes all 10 training points (training RMS 0).
    add_test(NAME cli.train_polynomial
        COMMAND deep-learning train polynomial --basis legendre)
    set_tests_properties(cli.train_polynomial PROPERTIES
        PASS_REGULAR_EXPRESSION " 9 +0\\.0000 ")
    # The README figures can be regenerated (here into the build tree, not into docs/).
    add_test(NAME cli.figures
        COMMAND deep-learning figures --output-directory ${CMAKE_CURRENT_BINARY_DIR}/figures)
    set_tests_properties(cli.figures PROPERTIES
        PASS_REGULAR_EXPRESSION "polynomial_errors\\.svg")

    # House prices need the downloaded dataset (bash scripts/download_california_housing.sh), so
    # the test exists only if the file was there when CMake configured. The exact solver keeps it
    # fast in debug and sanitizer builds.
    set(_housing_data ${PROJECT_SOURCE_DIR}/data/california_housing/cal_housing.data)
    if(EXISTS ${_housing_data})
        add_test(NAME cli.train_housing
            COMMAND deep-learning train housing --solver normal --data ${_housing_data})
        set_tests_properties(cli.train_housing PROPERTIES
            PASS_REGULAR_EXPRESSION "linear model, test +\\$71,599 +\\$53,070 +0\\.611")
    endif()

    # Movie reviews need the downloaded data (bash scripts/download_imdb.sh). A fifth of the
    # reviews and 100 epochs keep it fast in debug and sanitizer builds.
    set(_imdb_directory ${PROJECT_SOURCE_DIR}/data/imdb)
    if(EXISTS ${_imdb_directory}/train.tsv AND EXISTS ${_imdb_directory}/test.tsv)
        add_test(NAME cli.train_sentiment
            COMMAND deep-learning train sentiment --data ${_imdb_directory}
                --training-reviews 5000 --test-reviews 5000 --epochs 100
                -o ${CMAKE_CURRENT_BINARY_DIR}/sentiment.safetensors)
        set_tests_properties(cli.train_sentiment PROPERTIES
            PASS_REGULAR_EXPRESSION "accuracy 83\\.58%.*area under the ROC curve 0\\.9139")
        add_test(NAME cli.predict_sentiment
            COMMAND deep-learning predict sentiment -m ${CMAKE_CURRENT_BINARY_DIR}/sentiment.safetensors
                -- "A wonderful, moving film." "Boring and a waste of time.")
        set_tests_properties(cli.predict_sentiment PROPERTIES
            DEPENDS cli.train_sentiment
            PASS_REGULAR_EXPRESSION "positive: \"A wonderful.*negative: \"Boring")
    endif()

    # Spoken words need the downloaded clips (bash scripts/download_speech_commands.sh). Few
    # epochs keep it fast in debug and sanitizer builds; the features are the slow part there.
    set(_speech_directory ${PROJECT_SOURCE_DIR}/data/speech_commands)
    if(EXISTS ${_speech_directory}/yes AND EXISTS ${_speech_directory}/no)
        add_test(NAME cli.train_spoken_word
            COMMAND deep-learning train spoken-word --data ${_speech_directory} --epochs 30
                -o ${CMAKE_CURRENT_BINARY_DIR}/spoken_word.safetensors)
        set_tests_properties(cli.train_spoken_word PROPERTIES
            PASS_REGULAR_EXPRESSION "accuracy 91\\.5%.*area under the ROC curve 0\\.9640")
        add_test(NAME cli.predict_spoken_word
            COMMAND deep-learning predict spoken-word
                -m ${CMAKE_CURRENT_BINARY_DIR}/spoken_word.safetensors
                ${_speech_directory}/yes/022cd682_nohash_0.wav)
        set_tests_properties(cli.predict_spoken_word PROPERTIES
            DEPENDS cli.train_spoken_word
            PASS_REGULAR_EXPRESSION "p = [0-9.]+ \"(yes|no)\"")
        add_test(NAME cli.spectrogram
            COMMAND deep-learning spectrogram ${_speech_directory}/yes/022cd682_nohash_0.wav
                -o ${CMAKE_CURRENT_BINARY_DIR}/spectrogram.svg)
        set_tests_properties(cli.spectrogram PROPERTIES
            PASS_REGULAR_EXPRESSION "1\\.00 s at 16000 Hz, 16000 samples.*98 frames")
    endif()

    # Faces need the downloaded photos (bash scripts/download_faces.sh).
    set(_faces_directory ${PROJECT_SOURCE_DIR}/data/faces)
    if(EXISTS ${_faces_directory}/s1 AND EXISTS ${_faces_directory}/s40)
        add_test(NAME cli.train_eigenfaces
            COMMAND deep-learning train eigenfaces --data ${_faces_directory}
                -o ${CMAKE_CURRENT_BINARY_DIR}/eigenfaces.safetensors)
        set_tests_properties(cli.train_eigenfaces PROPERTIES
            PASS_REGULAR_EXPRESSION "as they are: +88\\.5%.*area under the ROC curve 0\\.9512")
        add_test(NAME cli.predict_eigenfaces
            COMMAND deep-learning predict eigenfaces
                -m ${CMAKE_CURRENT_BINARY_DIR}/eigenfaces.safetensors
                ${_faces_directory}/s38/1.pgm ${_faces_directory}/s38/2.pgm
                ${_faces_directory}/s39/1.pgm)
        set_tests_properties(cli.predict_eigenfaces PROPERTIES
            DEPENDS cli.train_eigenfaces
            PASS_REGULAR_EXPRESSION "the same person: .*s38/2\\.pgm.*a different person: .*s39/1\\.pgm")
    endif()

    # Iris flowers and breast cancer are in datasets/. No --data: the tests run from the build
    # directory, so they also check that the commands find datasets/ in the source tree.
    add_test(NAME cli.train_iris COMMAND deep-learning train iris)
    set_tests_properties(cli.train_iris PROPERTIES
        PASS_REGULAR_EXPRESSION "logistic regression +0\\.1324 +100\\.0% +93\\.3%")
    add_test(NAME cli.iris_setosa COMMAND deep-learning train iris --task setosa)
    set_tests_properties(cli.iris_setosa PROPERTIES
        PASS_REGULAR_EXPRESSION "No mistakes on the test set")
    add_test(NAME cli.train_breast_cancer COMMAND deep-learning train breast-cancer)
    set_tests_properties(cli.train_breast_cancer PROPERTIES
        PASS_REGULAR_EXPRESSION "area under the ROC curve 0\\.9905")

    add_test(NAME cli.correlations_iris COMMAND deep-learning correlations iris)
    set_tests_properties(cli.correlations_iris PROPERTIES
        PASS_REGULAR_EXPRESSION "1 +2\\.91082 +72\\.8% +72\\.8%")
    add_test(NAME cli.correlations_breast_cancer COMMAND deep-learning correlations breast-cancer)
    set_tests_properties(cli.correlations_breast_cancer PROPERTIES
        PASS_REGULAR_EXPRESSION "radius \\(mean\\) +0\\.9997")

    # The benchmarks at tiny sizes, measured once: they must run, and every sparse product must
    # equal its dense counterpart ("NO" at the end of a line, in the equal column, fails the
    # test; OpenBLAS's own description has NO_AFFINITY in it).
    add_test(NAME cli.benchmark_density
        COMMAND deep-learning benchmark density --size 96 --minimum-seconds 0)
    add_test(NAME cli.benchmark_cache
        COMMAND deep-learning benchmark cache --size 64 --longest-vector 4096 --minimum-seconds 0)
    add_test(NAME cli.benchmark_sparse_sparse
        COMMAND deep-learning benchmark sparse-sparse --size 96 --minimum-seconds 0)
    set_tests_properties(cli.benchmark_density cli.benchmark_sparse_sparse PROPERTIES
        PASS_REGULAR_EXPRESSION " yes"
        FAIL_REGULAR_EXPRESSION " NO\n")
    set_tests_properties(cli.benchmark_cache PROPERTIES
        PASS_REGULAR_EXPRESSION "4096 +16 kB")
    # Every backend available here; the blocked one gives exactly the reference loop's floats.
    add_test(NAME cli.benchmark_dense
        COMMAND deep-learning benchmark dense --size 64 --minimum-seconds 0)
    set_tests_properties(cli.benchmark_dense PROPERTIES
        PASS_REGULAR_EXPRESSION "blocked +0  cache blocks")
    # The backend matmul uses: chosen on the command line, from the environment, or wrong.
    add_test(NAME cli.matmul_option
        COMMAND deep-learning --matmul reference benchmark dense --size 16 --minimum-seconds 0
                --backends blocked)
    set_tests_properties(cli.matmul_option PROPERTIES
        PASS_REGULAR_EXPRESSION "matmul\\(a, b\\) uses reference here")
    add_test(NAME cli.matmul_environment
        COMMAND deep-learning benchmark dense --size 16 --minimum-seconds 0 --backends blocked)
    set_tests_properties(cli.matmul_environment PROPERTIES
        ENVIRONMENT "DL_MATMUL=blocked"
        PASS_REGULAR_EXPRESSION "matmul\\(a, b\\) uses blocked here")
    add_test(NAME cli.matmul_unknown
        COMMAND deep-learning --matmul cuda benchmark dense --size 16 --minimum-seconds 0)
    set_tests_properties(cli.matmul_unknown PROPERTIES
        PASS_REGULAR_EXPRESSION "unknown matrix product backend 'cuda'")

    # The examples from the README must learn exactly the function they were trained on.
    function(dl_add_cli_example name expected_output)
        add_test(NAME cli.example_${name}
            COMMAND deep-learning train dense --noise 0 --log-every 100000 ${ARGN})
        set_tests_properties(cli.example_${name} PROPERTIES
            PASS_REGULAR_EXPRESSION "${expected_output}")
    endfunction()
    # One input
    dl_add_cli_example(constant "Learned: y = 0\\.0000\\*x \\+ 3\\.0000"
        --weights 0 --bias 3)
    dl_add_cli_example(negative_slope "Learned: y = -3\\.0000\\*x \\+ 0\\.5000"
        --weights -3 --bias 0.5)
    dl_add_cli_example(shifted_inputs "Learned: y = (1\\.99|2\\.00)[0-9]*\\*x \\+ (0\\.99|1\\.00)"
        --weights 2 --bias 1 --input-min 2 --input-max 4 --learning-rate 0.05 --epochs 6000)
    # Several inputs
    dl_add_cli_example(plane "Learned: y = 3\\.0000\\*x1 - 2\\.0000\\*x2 \\+ 1\\.0000"
        --weights 3,-2 --bias 1)
    dl_add_cli_example(grayscale
        "Learned: y = 0\\.2990\\*x1 \\+ 0\\.5870\\*x2 \\+ 0\\.1140\\*x3 \\+ 0\\.0000"
        --weights 0.299,0.587,0.114 --bias 0 --input-min 0 --input-max 1 --standardize)
    dl_add_cli_example(useless_input
        "Learned: y = 1\\.0000\\*x1 \\+ 0\\.0000\\*x2 - 2\\.0000\\*x3 \\+ 0\\.5000"
        --weights 1,0,-2 --bias 0.5)
    # Several outputs: JPEG's RGB -> YCbCr conversion (colors in [0, 1]), one weight row each.
    dl_add_cli_example(rgb_to_ycbcr
        "y1 = 0\\.2990\\*x1 \\+ 0\\.5870\\*x2 \\+ 0\\.1140\\*x3 \\+ 0\\.0000\n  y2 = -0\\.1687\\*x1 - 0\\.3313\\*x2 \\+ 0\\.5000\\*x3 \\+ 0\\.5000\n  y3 = 0\\.5000\\*x1 - 0\\.4187\\*x2 - 0\\.0813\\*x3 \\+ 0\\.5000"
        --weights 0.299,0.587,0.114 --weights -0.168736,-0.331264,0.5
        --weights 0.5,-0.418688,-0.081312 --bias 0,0.5,0.5 --input-min 0 --input-max 1
        --standardize)
endif()
