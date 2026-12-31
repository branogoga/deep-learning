# deep-learning

Neural networks from scratch in C++23, built up step by step: from a single neuron through MLPs and
CNNs to U-Net, with branches into sequence models, transformers, generative models,
reinforcement learning, audio and speech, identity recognition, and GPU acceleration.
Toolchain: Ubuntu 26.04 · GCC 15 · CMake 4 + Ninja · Conan 2 · GoogleTest, all inside a Docker dev container.

## Getting started

**VS Code (recommended):** open the folder and choose *Reopen in Container*. The first start
builds the image, installs the Conan packages and runs a debug build with tests.

> On Windows, clone the repo inside WSL2 (e.g. `~/src/deep-learning`) for much faster builds.
> Bind mounts from `C:\` into a Linux container are slow.

**Plain Docker:**

```sh
docker build -t dl-dev .devcontainer
docker run --rm -it -v "$PWD:/workspace" \
    -v dl-conan-cache:/home/ubuntu/.conan2 -v dl-ccache:/home/ubuntu/.cache/ccache \
    dl-dev bash
```

The image (about 1.5 GB) includes OpenBLAS and Intel MKL for the matrix product backends of
[chapter 2.5](docs/part-2-classification/2.5-sparse-and-dense.md). MKL is installed in a build
stage of its own, and only its 400 MB of run-time libraries are copied into the image, not the
2.6 GB of the whole oneAPI installation. Without either library the program still builds and
runs, with its own matrix products.

## Build and test

```sh
bash scripts/build.sh debug     # conan install + configure + build + ctest
bash scripts/build.sh release
bash scripts/build.sh asan      # Debug + AddressSanitizer/UBSan
```

After the first run you can use CMake directly: `cmake --build --preset debug`, then
`ctest --preset debug`. Rerun the script whenever `conanfile.py` changes.

## Chapters

The material reads like a textbook: every chapter starts from a problem, shows the command
that solves it with its real output and run time, explains the theory, points to the code and
the tests, lists the interesting edge cases, and ends with exercises.

**Part 1: Linear models** (roadmap stages 1 and 2)

| Chapter | Problem | Run it |
|---|---|---|
| [1.1 One input: fitting a line](docs/part-1-linear-models/1.1-one-input.md) | Learn the slope and intercept of a line; backpropagation by hand | `dl train dense --weights 2 --bias 1` |
| [1.2 Several inputs: planes](docs/part-1-linear-models/1.2-several-inputs.md) | A plane through 3D points; batches as matrices, the normal equation, feature scaling | `dl train dense --weights 3,-2 --bias 1` |
| [1.3 Several outputs: a layer](docs/part-1-linear-models/1.3-several-outputs.md) | RGB → YCbCr; where the weight matrix comes from | `dl train dense --weights 1,0 --weights 0,1` |
| [1.4 Curves from polynomial features](docs/part-1-linear-models/1.4-polynomial-features.md) | Bishop's sine; underfitting, overfitting, validation, bias and variance | `dl train polynomial` |
| [1.5 Regularization](docs/part-1-linear-models/1.5-regularization.md) | Taming degree 9; L2 and other regularizers | `dl train polynomial --degrees 9 --l2 1e-4` |
| [1.6 Orthogonal polynomials and conditioning](docs/part-1-linear-models/1.6-orthogonal-polynomials.md) | Legendre, Chebyshev, and why gradient descent cares about the basis | `dl train polynomial --solver gradient --basis legendre` |
| [1.7 Real data: house prices](docs/part-1-linear-models/1.7-house-prices.md) | California housing; splits, leakage, baselines, metrics, reading weights | `dl train housing` |

**Part 2: Classification** (roadmap stage 3)

| Chapter | Problem | Run it |
|---|---|---|
| [2.1 Logic gates: the sigmoid and cross-entropy](docs/part-2-classification/2.1-logic-gates.md) | AND, OR, NAND, NOT from truth tables; deriving the sigmoid's derivative; why XOR fails | `dl train logistic --gate and` |
| [2.2 Two groups of points: boundaries and probabilities](docs/part-2-classification/2.2-two-clusters.md) | Two overlapping Gaussian clouds; the best possible (Bayes) classifier, calibration, unbalanced classes, outliers | `dl train clusters` |
| [2.3 Real data: flowers and tumors](docs/part-2-classification/2.3-flowers-and-tumors.md) | Iris flowers and breast cancer biopsies; confusion matrix, precision and recall, thresholds, ROC curve, correlated weights, measuring feature dependence (correlations, VIF, eigenvalues), principal component analysis, a class in the middle | `dl train breast-cancer` |
| [2.4 Movie reviews: words as inputs](docs/part-2-classification/2.4-movie-reviews.md) | 50,000 IMDB reviews as a bag of words; tokenizing, vocabulary and Zipf's law, sparse inputs, weights as log-odds, the learning rate from the largest eigenvalue, why rare words learn slowly, negation and word pairs | `dl train sentiment` |
| [2.5 Sparse and dense matrices: memory, speed and the caches](docs/part-2-classification/2.5-sparse-and-dense.md) | When a sparse matrix saves memory and time; sparse × dense and sparse × sparse (fill-in), cache lines, L1/L2/L3, prefetching, a dependency chain; faster dense products (cache blocks, AVX2 chosen at run time, all cores, OpenBLAS, MKL) and where sparse pays off against each, measured with benchmarks | `dl benchmark density` |
| [2.6 Is this word "yes" or "no"? Sound as numbers](docs/part-2-classification/2.6-spoken-words.md) | Sampling and WAV files, the discrete Fourier transform and the FFT from scratch, windows and leakage, spectrograms and the mel scale; one neuron on the spectrogram (93% on new speakers) and why it fails when the word moves | `dl train spoken-word` |
| [2.7 Is this the same person? Eigenfaces](docs/part-2-classification/2.7-faces.md) | Photos as vectors and the nearest photo, principal components of 10,304 pixels by the Gram trick, eigenfaces and rebuilding a face; identification against verification, false accepts and false rejects; what brightness and shifts do | `dl train eigenfaces` |
| [2.8 Where one neuron fails: XOR](docs/part-2-classification/2.8-xor.md) | Why no line separates XOR, how few Boolean functions one neuron can compute; made-up features (a product, squares) and a hidden layer of gates; a disc inside a ring and two half-moons | `dl train xor --features gates` |
| [2.9 Optimizers: better ways down the hill](docs/part-2-classification/2.9-optimizers.md) | Gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam, L-BFGS and Newton's method on a narrow valley, Rosenbrock's function, the tumors and the movie reviews; the condition number, learning rates per weight, curvature measured or learned, mini-batches; the matching chapter of Numerical Recipes and when to choose which | `dl optimizers --problem valley` |

Later parts follow the [roadmap](#roadmap). The [docs](docs/README.md) folder has the same list.

## Run

```sh
build/release/apps/deep-learning/dl --help    # dl is a short alias of deep-learning
build/release/apps/deep-learning/dl train dense --weights 3,-2 --bias 1 --output plane.safetensors
build/release/apps/deep-learning/dl predict dense -m plane.safetensors -- 1,2 -1,0.5
build/release/apps/deep-learning/dl export dense -m plane.safetensors -o plane.onnx
build/release/apps/deep-learning/dl figures   # regenerates every figure in docs/images/
```

Commands are named after what they train (`train dense`, `train polynomial`, `train housing`),
and every chapter shows the ones it uses. The chapters assume `dl` is on your `PATH`, or that
you run from `build/release/apps/deep-learning/`. Small real data sets (iris flowers,
breast cancer) are in [datasets/](datasets/README.md); larger ones are downloaded by
`scripts/download_*.sh` into the git-ignored `data/` folder.

## Model files

| Format | Used for | Opens in |
|---|---|---|
| `.safetensors` | Checkpoints: named weight tensors + metadata | Hugging Face `safetensors` (Python/Rust), PyTorch |
| `.onnx` | Export: full computation graph + weights | [Netron](https://netron.app) (viewer), ONNX Runtime, OpenCV DNN, TensorRT, OpenVINO |

Weights use the dense-layer convention (`weight: [out, in]`, `bias: [out]`, as in PyTorch
`nn.Linear` and ONNX `Gemm` with `transB=1`). Every ONNX export is checked with the official
ONNX checker, and tests run it in ONNX Runtime to compare the results with our own `forward()`.

## Layout

| Path | Contents |
|---|---|
| `libs/core` | `Scalar`/`Index` types, seeded `RandomNumberGenerator` (header-only) |
| `libs/tensor` | Row-major N-d `Tensor`, elementwise ops, `matmul`, `transpose`, `symmetric_eigen_decomposition`; `SparseMatrix` (compressed sparse rows) for data that is mostly zeros, usable wherever a dense batch is, and sparse × sparse products, shared between the cores; dense `matmul` backends chosen at run time (the reference loop, our cache-blocked one for plain x86-64 or AVX2 and FMA on all physical cores, OpenBLAS, Intel MKL) |
| `libs/text` | Text to inputs: `tokenize`, `with_word_pairs`, a `Vocabulary` built from training documents, `bag_of_words` (a sparse matrix of presence or counts) |
| `libs/image` | Grayscale pictures: `read_pgm` / `write_pgm`, `write_png` (uncompressed, no library), `resize`, `montage`, `normalized_brightness`, `load_face_photos` (a folder per person) |
| `libs/audio` | Sound to inputs: `read_wav` / `write_wav` (16-bit PCM), `discrete_fourier_transform` and `fast_fourier_transform`, `hann_window`, `spectrogram`, `mel_filterbank`, `log_mel_spectrogram`, `load_speech_commands` with a speaker split |
| `libs/neural-network` | `Parameter` (a value tensor + its gradient), layers (`Dense`, the `Sigmoid` activation) with hand-written `backward()`; `Dense` also takes sparse inputs |
| `libs/loss-function` | Loss functions and their gradients (`mean_squared_error`, `binary_cross_entropy`) |
| `libs/optimizer` | The `Optimizer` interface: `StochasticGradientDescent`, `Momentum` (also Nesterov), `AdaGrad`, `RmsProp`, `Adam` (AdamW with weight decay), `make_optimizer`; `minimize_lbfgs` |
| `libs/data` | `Dataset` (inputs and targets as matrices; `SparseDataset` for sparse inputs), generators `make_linear`, `make_sine`, `make_logic_gate`, `make_gaussian_clusters` and `make_shape` (a disc in a ring, two moons), `quadratic_features`, feature `Standardization`, `PolynomialFeatures` (power, Legendre, Chebyshev), `read_numeric_csv` and `read_csv`, `correlation_matrix`, `r_squared_from_others` and `principal_components`, the real datasets `load_california_housing`, `load_iris`, `load_breast_cancer` and `read_movie_reviews`, `split_dataset` |
| `libs/serialization` | safetensors reader/writer |
| `libs/onnx` | `ModelBuilder`: builds, checks and saves ONNX graphs (wraps protobuf) |
| `libs/models` | Per model: training recipe, checkpoint save/load, ONNX export; the exact least-squares solver, polynomial regression, `fit_linear_regression` (standardize, fit, fold back), `regression_metrics` and `classification_metrics` (confusion matrix, ROC curve), `largest_input_eigenvalue` (power iteration), the `SentimentModel` (vocabulary + one neuron), the `SpokenWordModel` (log-mel features + one neuron), `fit_eigenfaces` (principal components of photos by the Gram trick) |
| `libs/plot` | SVG line and scatter charts and heatmaps, used by `dl figures` for the images in `docs/images/` |
| `apps/deep-learning` | CLI `deep-learning` (+ symlink alias `dl`): `train` / `predict` / `export <model>`, one file per model in `src/commands/`; `figures` |
| `scripts` | `build.sh`, and `download_*.sh` for the larger real data sets (into the git-ignored `data/`) |
| `datasets` | Small real data sets kept in the repository (iris, breast cancer), with sources and checksums |
| `docs` | The chapters (`docs/part-*/`) and their figures (`docs/images/`) |
| `libs/testing` | Test helpers, e.g. `numerical_gradient` finite-difference checker (header-only) |

Each library is a CMake target `dl::<name>`, created with `dl_add_library()` in
`cmake/DlHelpers.cmake`. First-party code links `dl::project_options` (warnings, `-Werror` in
the presets, sanitizers).

### Dependency graph

Arrows point from a component to what it depends on. Edges already implied by another path are
left out (e.g. `models → core` goes through `tensor`). Dashed boxes are third-party packages, and
dotted arrows are private dependencies that don't appear in public headers.

```mermaid
flowchart TD
    app["deep-learning<br/>(executable, alias dl)"]

    subgraph libs["libs/ (CMake targets dl::*)"]
        models["models"]
        optimizer["optimizer"]
        loss_function["loss-function"]
        neural_network["neural-network"]
        data["data"]
        text["text"]
        audio["audio"]
        image["image"]
        serialization["serialization"]
        onnx["onnx"]
        plot["plot"]
        tensor["tensor"]
        core["core"]
    end

    subgraph third_party["third-party (Conan)"]
        cli11["CLI11"]
        nlohmann_json["nlohmann_json"]
        onnx_package["ONNX<br/>(+ protobuf, abseil)"]
    end

    app --> models
    app --> cli11
    app --> plot
    models --> optimizer
    models --> loss_function
    models --> data
    models --> text
    models --> audio
    models --> image
    models --> serialization
    models --> onnx
    optimizer --> neural_network
    neural_network --> tensor
    serialization --> tensor
    onnx --> tensor
    tensor --> core
    plot --> core
    data --> tensor
    text --> tensor
    audio --> tensor
    loss_function --> tensor
    serialization -. private .-> nlohmann_json
    onnx -. private .-> onnx_package

    classDef external stroke-dasharray: 5 5
    class cli11,nlohmann_json,onnx_package external
```

**Tests live next to the code they test:** `libs/tensor/src/tensor.cpp` is tested by
`libs/tensor/src/tensor.test.cpp`. Every `src/**/*.test.cpp` of a library is picked up
automatically into `dl_<lib>_tests`. Extra test-only dependencies go in `TEST_DEPS`.
End-to-end CLI tests are defined in `apps/deep-learning/CMakeLists.txt`.

## Roadmap

The goal is to cover deep learning broadly: a **core track** from a single neuron to U-Net,
then seven **branches** (recurrent networks, transformers, generative models, reinforcement
learning, audio and speech, identity and metric learning, compute backends for CPU and GPU).
Each stage comes with classic textbook problems that show what it can do, and often what it
cannot.

```mermaid
flowchart TD
    s1["1 ✅ Single neuron"] --> s2["2 ✅ Dense layer"]
    s2 --> s3["3 🚧 Logistic regression"]
    s3 --> s4["4 Multi-layer perceptron"]
    s4 --> s5["5 Training toolkit"]
    s5 --> s6["6 Autograd"]
    s6 --> s7["7 Convolutional networks"]
    s7 --> s8["8 Autoencoders"]
    s8 --> s9["9 U-Net"]

    s6 --> a["A Recurrent networks<br/>RNN, LSTM"]
    s6 --> b["B Transformers<br/>embeddings, attention, GPT, ViT"]
    s9 --> c["C Generative models<br/>VAE, GAN, diffusion"]
    s5 --> d["D Reinforcement learning<br/>Q-learning, DQN, policy gradients"]
    s7 --> e["E Audio and speech<br/>spectrograms, CTC, keyword spotting"]
    s7 --> f["F Identity and metric learning<br/>Siamese networks, triplet loss, face embeddings"]
    s6 --> g["G Compute backends<br/>CPU, CUDA, Vulkan"]
```

### Core track

**1. ✅ Single neuron**\
*Technology:* one neuron `y = w·x + b`, gradients derived by hand, gradient descent.
- **[Fit a line](docs/part-1-linear-models/1.1-one-input.md):** given a number x, predict y. The data are points on a line, with or
  without noise, and the neuron must recover its slope and intercept.
- **[Celsius → Fahrenheit](docs/part-1-linear-models/1.1-one-input.md#experiments-and-edge-cases):** from pairs of temperatures, learn the conversion `F = 1.8·C + 32`
  without being told the formula.
- **[Learn a single value](docs/part-1-linear-models/1.1-one-input.md#examples):** with a constant target, the neuron learns that value (or the mean of
  noisy targets).
- **[What can go wrong](docs/part-1-linear-models/1.1-one-input.md#experiments-and-edge-cases):** a learning rate that's too large diverges, and inputs far from zero
  train slowly.

**2. ✅ Dense layer**\
*Technology:* `y = W·x + b` with a weight matrix on `Tensor`, many inputs and outputs (linear
regression), whole batches as matrices, feature standardization.
- ✅ **[Fit a plane](docs/part-1-linear-models/1.2-several-inputs.md):** from two inputs (x₁, x₂), predict a height y = w₁x₁ + w₂x₂ + b. The same
  idea as a line, one dimension up. Also hyperplanes with any number of inputs, like RGB →
  grayscale.
- ✅ **[Several outputs at once](docs/part-1-linear-models/1.3-several-outputs.md):** learn a linear map from 3 inputs to 2 outputs, e.g. converting
  colors between color spaces (RGB → YCbCr).
- ✅ **[Fit a curve with polynomials](docs/part-1-linear-models/1.4-polynomial-features.md):** feed x, x², x³, … (or Legendre and Chebyshev
  polynomials) as inputs to fit a curve like `sin(2πx)` from a few noisy points. With too high
  a degree the curve passes through every training point but wiggles wildly in between
  (**overfitting**). That's what train/validation splits and L2 regularization are for.
- ✅ **[Predict house prices](docs/part-1-linear-models/1.7-house-prices.md):** from features of a district (median income, rooms per house, age,
  location), predict the median house price (California housing dataset, 20,640 districts).
  Features have very different scales, which shows why inputs must be normalized.

**3. ✅ Logistic regression**\
*Technology:* sigmoid activation (output between 0 and 1 = probability), binary cross-entropy
loss, classification instead of regression.
- ✅ **[Logical operations](docs/part-2-classification/2.1-logic-gates.md):** learn AND, OR, NAND and NOT from their truth tables: two 0/1 inputs
  → one 0/1 output. They're linearly separable, so one neuron learns them exactly.
- ✅ **[Separate two groups of points](docs/part-2-classification/2.2-two-clusters.md):** given 2D points from two clusters, predict which cluster a
  new point belongs to. The neuron learns a straight boundary line.
- ✅ **[Recognize a flower](docs/part-2-classification/2.3-flowers-and-tumors.md):** from four measurements of a petal and sepal, tell whether an iris is
  *setosa* or not (Iris dataset, 150 flowers), then the two species that overlap, and the one
  in the middle that a single line can't cut off.
- ✅ **[Diagnose a tumor](docs/part-2-classification/2.3-flowers-and-tumors.md):** from 30 measurements of cell nuclei in a biopsy image, predict
  whether a breast tumor is malignant (Wisconsin breast cancer dataset, 569 tumors). Missing a
  cancer is worse than a false alarm: precision, recall, choosing the threshold, ROC curves.
- ✅ **[Is a movie review positive or negative?](docs/part-2-classification/2.4-movie-reviews.md) (sentiment analysis, part 1):** turn each of the
  50,000 IMDB reviews into word counts (a "bag of words": tokenize, build a vocabulary, one input
  per word) and classify it with one sigmoid neuron. A linear model already gets close to 90% of
  the reviews right, and its weights are readable: "excellent" pushes toward positive, "waste"
  toward negative. Tens of thousands of inputs for 25,000 training reviews make it a real test
  of regularization. The same data returns in stage 4 and branches A and B, so every new
  architecture is measured on the same task.
- ✅ **[Sparse and dense matrices](docs/part-2-classification/2.5-sparse-and-dense.md):** how each is stored and multiplied, what fits in the caches,
  and at which density a sparse matrix starts to save memory and time (sparse times dense, and
  sparse times sparse), measured with benchmark commands; the dense product with cache blocks,
  with and without AVX2, against OpenBLAS and Intel MKL, chosen when the program runs.
- ✅ **[Is this word "yes" or "no"? (sound, part 1)](docs/part-2-classification/2.6-spoken-words.md):** one-second recordings from Google Speech
  Commands turned into numbers: sampling, the discrete Fourier transform and the FFT (written
  and tested from scratch), windows, spectrograms and the mel scale. One sigmoid neuron on the
  average spectrum and on the flattened spectrogram, and why it breaks when the word starts a
  little later: a linear model can't recognize a pattern that moved. Branch E returns to the
  same clips with CNNs.
- ✅ **[Is this the same person? (faces, part 1)](docs/part-2-classification/2.7-faces.md):** Eigenfaces, PCA on the pixels of the AT&T/ORL
  faces (40 people, 10 photos each), then the nearest photo on the top components. Verification
  instead of classification: few photos of the person against everyone else, and a threshold
  that trades false accepts against false rejects (the ROC curve of the tumors, in biometric
  terms). Lighting, pose and alignment show its limits; branch F replaces it with CNN
  embeddings.
- ✅ **[Where it fails, XOR](docs/part-2-classification/2.8-xor.md):** output 1 when exactly one input is 1. No straight line separates these
  cases, so one neuron can't learn it. That motivates hidden layers.
- ✅ **[Better ways down the hill: optimizers](docs/part-2-classification/2.9-optimizers.md):** plain gradient descent against
  momentum, Nesterov, AdaGrad, RMSProp, Adam, L-BFGS and Newton's method, each with its best
  learning rate, on a narrow valley, Rosenbrock's function, the tumors and the movie reviews.
  What each one fixes (narrow valleys, badly scaled or rare features, curvature), how sensitive
  each is to the learning rate, and when to choose which, with the matching sections of
  Numerical Recipes.

**4. Multi-layer perceptron (MLP)**\
*Technology:* a `Layer` interface, `Sequential`, ReLU/tanh activations as separate layers,
softmax + cross-entropy for several classes, mini-batches.
- **XOR:** the problem logistic regression couldn't solve, now solved with one hidden layer of
  two neurons.
- **Learn any curve:** approximate `sin(x)` or a polynomial from samples, without hand-made
  x² / x³ features. The network invents its own features.
- **Classify tangled 2D shapes:** two interleaving half-moons, a ring around a disc, two
  intertwined spirals. Plotting the learned boundaries shows how depth and width change what a
  network can separate (as in TensorFlow Playground).
- **Identify the iris species:** from the four flower measurements, choose one of three species
  (multi-class classification).
- **Sentiment analysis, part 2:** the IMDB word counts again, now with a hidden layer. Expect a
  small gain at most: word counts are nearly linearly separable already, and a bag of words has
  thrown away the word order that a deeper model could use.
- **Predict the next value of a series:** from the last N values, predict the next one. First a
  noisy sine wave, then real seasonal data such as monthly airline passengers or daily
  temperatures.

**5. Training toolkit**\
*Technology:* the optimizers of 2.9 on deep networks (learning-rate schedules and warmup, why
Adam needs a decaying rate to settle, how they behave on MNIST), weight
initialization (Xavier/He), batch normalization, dropout, weight decay, early stopping, dataset
loaders.
- **Handwritten digit recognition (MNIST):** given a 28×28-pixel grayscale image of a
  handwritten digit, say which digit 0–9 it is. 70,000 images (60,000 for training, 10,000 for
  testing). This is the "hello world" of deep learning; an MLP reaches about 98% accuracy.
- **Recognize clothing (Fashion-MNIST):** the same format, but the images show 10 kinds of
  clothing (shirt, sneaker, bag, …). A harder drop-in replacement for MNIST.
- **Compare training techniques:** train the same network with plain gradient descent vs. Adam,
  with and without dropout, and compare how fast and how well each learns.
- **Fast matrix multiplication:** MNIST is where speed first matters. Chapter 2.5 already has
  the steps (cache blocking, a register tile, AVX2 with fused multiply-add chosen at run time,
  all physical cores with OpenMP) and OpenBLAS and MKL to compare with. What remains: how much
  of MNIST's training time each of them saves, and, in theory only, Strassen's algorithm (7
  multiplications instead of 8, O(n^2.81)), where it would pay off and why its rounding error
  grows, and why the asymptotically faster ones are never used. The same tiling ideas return in
  GPU kernels.

**6. Autograd**\
*Technology:* reverse-mode automatic differentiation over a computation graph. Layers only
define their forward pass; gradients are computed automatically.
- **No new problem; a new capability.** Networks whose data flow isn't a simple chain (skip
  connections, recurrent loops, attention) can't be trained with a hand-written chain of
  `backward()` calls. Autograd computes their gradients automatically, and it must reproduce the
  stage 1–5 results exactly.

**7. Convolutional networks (CNN)**\
*Technology:* `Conv2d` (im2col + `matmul`), pooling, and the multi-core CPU `matmul` of 2.5 (our
blocked loop on all cores, or OpenBLAS and MKL), the baseline for the GPU backends of branch G.
- **Handwritten digit recognition with a CNN (LeNet-5):** MNIST again, now with convolutions.
  About 99% accuracy with fewer weights than the MLP, because the same small filters (edges,
  strokes) are reused across the whole image.
- **Recognize objects in photos (CIFAR-10):** given a 32×32 color photo, decide which of 10
  classes it shows: airplane, car, bird, cat, deer, dog, frog, horse, ship, truck. Much harder
  than digits.
- **Find patterns in signals:** 1D convolutions on time series, e.g. detecting a shape in a
  signal or predicting the next values.

**8. Autoencoders**\
*Technology:* encoder–decoder networks, upsampling and transposed convolutions, a narrow
bottleneck.
- **Compress and reconstruct images:** squeeze each MNIST digit into a handful of numbers and
  rebuild the image from them. The network learns what matters about a digit.
- **Remove noise:** given a digit image covered in random noise, output the clean image
  (denoising autoencoder).

**9. U-Net**\
*Technology:* encoder–decoder with concatenating skip connections, per-pixel classification,
Dice loss.
- **Image segmentation of synthetic shapes:** given an image of random circles, squares and
  triangles, output a mask that labels every pixel with the shape it belongs to. Generated data,
  so the right answer is always known.
- **Find cell boundaries in microscope images:** the original 2015 U-Net task (ISBI challenge):
  mark every pixel that is a cell membrane.
- **Separate objects from background:** cut out the pet in a photo (Oxford-IIIT Pets) or the car
  (Carvana).

### Branches

**A. Recurrent networks** (after 6)\
*Technology:* recurrent networks (RNN, LSTM, GRU), backpropagation through time, gradient
clipping.
- **Forecast a time series:** predict the next values of the sine wave and of the airline
  passenger series with a network that carries memory from step to step, and compare with the
  stage 4 sliding-window MLP.
- **Sentiment analysis, part 3:** read each IMDB review word by word with an LSTM, so word order
  counts: "not good" is no longer "good" plus "not". Compare with the bag-of-words models of
  stages 3 and 4.
- **Generate text character by character:** train on Shakespeare's plays (tiny Shakespeare,
  about 1 MB of text) to predict the next character, then let it write new "Shakespeare".

**B. Transformers** (after 6, independent of A)\
*Technology:* token embeddings, positional encoding, (multi-head) self-attention
`softmax(Q·Kᵀ/√d)·V`, layer normalization, residual connections, encoder–decoder. Most of the
weights are ordinary dense layers; attention is the new idea: each token decides at run time
which other tokens to combine.
- **Learn word meanings from text (word2vec):** represent each word as a vector so that similar
  words end up close together, and analogies like "king − man + woman ≈ queen" emerge. These
  embeddings are the input layer of every transformer.
- **Algorithmic toys:** reverse or sort a sequence of digits, add two multi-digit numbers. They
  train in minutes on a CPU, and their attention patterns are easy to read: when reversing, the
  last output looks at the first input.
- **Translate a date format:** "March 3, 2021" → "2021-03-03", in many written forms. A small
  sequence-to-sequence task for an encoder and a decoder connected by cross-attention, the
  design of the original machine-translation transformer.
- **Decide whether a review is positive or negative (sentiment analysis, part 4):** the IMDB
  reviews with a transformer encoder, compared with the bag-of-words models (stages 3 and 4)
  and the LSTM (branch A). Attention maps show which words decided the verdict.
- **A small GPT:** a character-level decoder-only transformer (about 1–10 million weights)
  trained on tiny Shakespeare to predict the next character, then sampled to write new text. If
  branch A is done, compare: the same task, solved with attention instead of recurrence. This is
  the architecture behind today's language models.
- **Vision Transformer (ViT) on MNIST:** cut each digit into 7×7 patches, treat the patches as
  tokens, and compare accuracy and size with the CNN from stage 7.
- **Recover a formula from data (symbolic regression):** pretrain on many random formulas and
  their sampled points, then read the points of a new function and write its formula token by
  token.
- **Look inside:** visualize the attention maps, which tokens attend to which, for all of the
  above.

**C. Generative models** (after 9)\
*Technology:* variational autoencoders, generative adversarial networks, diffusion models.
- **Generate new handwritten digits (VAE):** learn a smooth "space of digits" and sample new
  digits from it, or morph a 3 into an 8.
- **Generate digits with two competing networks (GAN):** a generator draws fake digits, a
  discriminator tries to tell them from real ones, and both improve together.
- **Generate images by removing noise step by step (diffusion):** start from pure noise and
  denoise it into a digit or a piece of clothing. The U-Net from stage 9 is the denoiser, as in
  image generators like Stable Diffusion.

**D. Reinforcement learning** (after 5)\
*Technology:* learning from rewards instead of labeled examples: Q-learning, deep Q-networks,
policy gradients.
- **Choose the best slot machine (multi-armed bandit):** find the machine with the highest payout
  while balancing trying new ones (exploration) and using the best known (exploitation).
- **Find the way through a maze (grid world):** an agent learns which move to make in every cell
  to reach the goal. Tabular Q-learning, no neural network yet.
- **Balance a pole on a cart (CartPole):** push a cart left or right to keep a pole upright for
  as long as possible. A neural network (DQN) replaces the table; the physics is simulated in C++.
- **Learn the policy directly:** solve CartPole again with policy gradients (REINFORCE, then
  actor-critic). Playing Atari games from screen pixels is a stretch goal.

**E. Audio and speech** (after 7, ideally after B)\
*Technology:* short-time Fourier transform and mel spectrograms (sound as an image), CNNs on
spectrograms, the CTC loss for sequences without known alignment, Griffin–Lim phase
reconstruction.
- **Recognize spoken digits:** classify recordings of "zero" … "nine" (Free Spoken Digit
  Dataset, 3,000 clips, the "MNIST of audio") with a CNN on mel spectrograms.
- **Wake-word detection:** beat the linear "yes or no" of stage 3, then spot one of 35 short
  commands like "yes", "stop" or "left" in one-second clips (Google Speech Commands, about
  100,000 clips), the task behind "Hey Siri" and "OK Google".
- **Recognize a sequence of spoken digits:** read out a phone number from audio (concatenated
  digit clips) with the CTC loss, which trains on audio–transcript pairs without knowing which
  millisecond belongs to which digit. The core idea of speech recognizers like DeepSpeech;
  today's Whisper is a transformer from branch B on the same spectrograms.
- **Who is speaking?** Identify the speaker of a digit clip from their voice, a bridge to
  branch F (speaker embeddings, x-vectors).
- **Toy speech synthesis:** generate the spectrogram of a spoken digit, then turn it into sound
  with Griffin–Lim. Real systems replace that last step with a neural vocoder (WaveNet,
  HiFi-GAN) and need far more data and compute.

**F. Identity and metric learning** (after 7)\
*Technology:* embeddings trained so that the same identity lands close and different identities
far apart (Siamese networks, contrastive and triplet loss), nearest-neighbor search, and
verification metrics: false accept and false reject rates, ROC curves, choosing a threshold.
- **Same or different?** A Siamese network that decides whether two MNIST digits show the same
  number, by comparing their embeddings instead of classifying each one.
- **Recognize a character after seeing it once (one-shot learning):** Omniglot, 1,623
  handwritten characters from 50 alphabets with 20 examples each. A new character needs one
  example and no retraining, the reason face recognition uses embeddings instead of one output
  per person.
- **Recognize faces, the classic way (Eigenfaces):** the PCA baseline from stage 3, related to
  the autoencoders of stage 8, as the yardstick for the CNN embeddings below.
- **Recognize faces with a CNN:** train face embeddings with triplet loss (the FaceNet idea) on
  the same faces, then verify ("is this the same person?") and identify ("who is this?"), and
  plot how the threshold trades false accepts against false rejects.
- **Fingerprints:** mostly theory. The classic pipeline (ridge enhancement, minutiae
  extraction, geometric matching, as in NIST's NBIS) needs no neural network; neural networks
  add enhancement of poor prints, fixed-length embeddings for fast search, and detection of
  fake fingers. Good public fingerprint data is scarce or restricted.

Biometric data is sensitive personal data (a special category under GDPR): this branch uses
only public research datasets and never collects new data.

**G. Compute backends: CPU, CUDA, Vulkan** (after 6)\
*Technology:* one abstract compute interface with several interchangeable implementations,
device memory and transfers, GPU kernels, profiling. The same design as PyTorch's dispatcher,
ONNX Runtime's execution providers and the CPU, CUDA, Metal and Vulkan backends of `ggml`
(llama.cpp).
- **The interface:** a `Backend` (or `Device`) that owns memory (allocate, free, copy between
  host and device) and implements every operation autograd needs: elementwise arithmetic,
  reductions, `matmul`, softmax, convolution. A `Tensor` records which backend holds its data,
  and layers call the interface, never a specific implementation.
- **CPU reference backend:** today's plain loops, kept as the ground truth. Every other backend
  is tested against it, within a tolerance rather than bit for bit, because parallel sums add
  in a different order.
- **Fast CPU backend:** the same interface with OpenMP threads, SIMD and a BLAS `matmul`, the
  baseline the GPUs have to beat.
- **CUDA backend (NVIDIA):** our own kernels in steps: elementwise, then reductions, then
  `matmul` from naive to tiled in shared memory, compared with cuBLAS; convolution compared
  with cuDNN. Optional at build time (`DL_ENABLE_CUDA`), so the CPU build works everywhere.
- **Vulkan backend (any GPU):** the same operations as compute shaders compiled to SPIR-V. It
  runs on NVIDIA, AMD and Intel GPUs, including integrated graphics, so the discrete and the
  integrated GPU of one notebook can be compared.
- **Detection and choice:** `dl devices` lists each backend's devices (name, memory, compute
  units, for CUDA the compute capability); `--device auto|cpu|cuda|vulkan` picks one, where
  `auto` prefers a GPU and warns when a model is so small that the CPU would be faster.
- **Measure:** time the CNN, the small GPT and the U-Net on every backend, profile with Nsight,
  and use a roofline model to see which operations are limited by memory bandwidth and which by
  arithmetic.
- **Mixed precision:** float16 on the tensor cores with float32 accumulation, and what it does
  to accuracy.

The interface is designed once autograd exists, when the set of operations has settled. Until
then, plain CPU loops are faster for our tiny models anyway: copying data to a GPU and launching
a kernel costs more than computing a small layer.

**A note on stock prices:** they're a popular time-series example but a poor one for learning.
Markets are close to a random walk, so "tomorrow ≈ today" is hard to beat, and you can't tell
whether your code is right. Use data with real patterns (sine waves, seasonal series) instead.

## Conventions

**Rule for every new layer:** add a gradient check test (analytic `backward()` vs.
`dl::testing::numerical_gradient`) and an overfit test on a tiny dataset.

**Rule for numerical precision:** `dl::Scalar` is `float`, the industry standard for training.
- *Inner products* (`matmul`, convolutions, dense layers) accumulate in `float`, like BLAS,
  oneDNN and ONNX Runtime. Their error grows only with √K and stays far below the noise of stochastic gradient descent.
- *Large reductions* (loss and metrics over a batch or dataset, batch-norm mean/variance, Dice/IoU
  sums over masks) accumulate in `double` (see `loss_function::mean_squared_error`). Compute variance with
  Welford's algorithm, never as `E[x²] − E[x]²`.
- Use numerically stable formulas: log-sum-exp for softmax, a fused softmax + cross-entropy, and
  a stable sigmoid.

## Adding a model

1. Add a layer in `libs/neural-network`, a loss in `libs/loss-function` and so on, each with a `<file>.test.cpp` next to it.
2. Add a training recipe, checkpoint save/load and ONNX export in `libs/models`, with a test
   that runs the exported model in ONNX Runtime.
3. Add `apps/deep-learning/src/commands/<model>.cpp` with `register_<model>_commands()` and call it from
   `main.cpp`.

## Adding a chapter

Every chapter in `docs/part-N-<topic>/N.M-<name>.md` follows the same outline, so readers know
where to look:

1. **Intro:** the problem in two or three sentences, and *In this chapter* (what you'll learn).
2. **Run it:** the command, its real output, and the run time of the release build.
3. **Examples / results:** tables and figures (`dl figures` regenerates them into `docs/images/`).
4. **Experiments and edge cases:** what breaks and why, with real output.
5. **Theory:** the math, with worked examples that tests check number by number.
6. **The code:** a table of where each idea lives.
7. **Tests:** what verifies the chapter, and how to run it.
8. **Try it yourself:** exercises.

Outputs in chapters are copied from real runs; when a change alters them, rerun and update.
