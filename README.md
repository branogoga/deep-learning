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

## Build and test

```sh
bash scripts/build.sh debug     # conan install + configure + build + ctest
bash scripts/build.sh release
bash scripts/build.sh asan      # Debug + AddressSanitizer/UBSan
```

After the first run you can use CMake directly: `cmake --build --preset debug`, then
`ctest --preset debug`. Rerun the script whenever `conanfile.py` changes.

## Run

```sh
build/debug/apps/deep-learning/deep-learning --help   # short alias: build/debug/apps/deep-learning/dl
build/debug/apps/deep-learning/dl train dense --weights 3,-2 --bias 1 --output plane.safetensors
build/debug/apps/deep-learning/dl predict dense -m plane.safetensors -- 1,2 -1,0.5
build/debug/apps/deep-learning/dl export dense -m plane.safetensors -o plane.onnx
```

`train dense` generates samples from `y = w₁x₁ + … + wₙxₙ + b` (`--weights w1,...,wn --bias b`)
with every input uniform in `[--input-min, --input-max)`, plus Gaussian noise (`--noise`). Then
it fits a neuron with n inputs to them, starting from random weights. `predict dense` takes one
sample per argument, with the inputs separated by commas. The commands below assume `dl` is on
your `PATH`, or run from `build/debug/apps/deep-learning/`.

### Examples: one input (lines and constants)

With a single weight, `--weights 2 --bias 1` means `y = 2x + 1`.

| Example | Command | Result |
|---|---|---|
| A single value (constant) | `dl train dense --weights 0 --bias 3 --noise 0` | `y = 0.0000*x + 3.0000`: the weight goes to 0 and the value goes into the bias |
| A line | `dl train dense --weights 2 --bias 1 --noise 0` | `y = 2.0000*x + 1.0000` |
| Negative slope | `dl train dense --weights -3 --bias 0.5 --noise 0` | `y = -3.0000*x + 0.5000` |
| Noisy data | `dl train dense --weights 2 --bias 1 --noise 0.5 --samples 1000` | Close to `2x + 1`: the best fit to noisy samples (the least-squares line), not the exact line |
| Learning rate too large | `dl train dense --weights 2 --bias 1 --learning-rate 1.5 --epochs 30 --log-every 5` | The loss explodes: every step overshoots the minimum by more than it corrects |
| Inputs far from zero | `dl train dense --weights 2 --bias 1 --input-min 2 --input-max 4 --epochs 30 --log-every 10` | Diverges with the default learning rate 0.1 |
| Same, smaller learning rate | `dl train dense --weights 2 --bias 1 --input-min 2 --input-max 4 --learning-rate 0.05 --epochs 6000 --noise 0` | Converges, but needs about 20× more epochs |
| Same, standardized | `dl train dense --weights 2 --bias 1 --input-min 2 --input-max 4 --noise 0 --standardize` | `y = 2.0000*x + 1.0000` in the default 500 epochs |

### Examples: several inputs (planes and hyperplanes)

With two inputs the samples are 3D points `(x₁, x₂, y)` and the neuron is a plane.

| Example | Command | Result |
|---|---|---|
| A plane through 3D points | `dl train dense --weights 3,-2 --bias 1 --noise 0` | `y = 3.0000*x1 - 2.0000*x2 + 1.0000` |
| Noisy 3D points | `dl train dense --weights 3,-2 --bias 1 --noise 0.3 --samples 1000` | `y = 3.0084*x1 - 1.9894*x2 + 1.0017`: close to the plane, the least-squares fit (the answer of the normal equation), not the exact plane |
| A tilted plane through the origin | `dl train dense --weights 0,1.5 --bias 0 --noise 0` | `y = 0.0000*x1 + 1.5000*x2 + 0.0000`: x₁ doesn't matter, so its weight goes to 0 |
| An input that doesn't matter | `dl train dense --weights 1,0,-2 --bias 0.5 --noise 0` | `y = 1.0000*x1 + 0.0000*x2 - 2.0000*x3 + 0.5000` |
| RGB → grayscale | `dl train dense --weights 0.299,0.587,0.114 --bias 0 --input-min 0 --input-max 1 --noise 0 --epochs 5000 --lr 0.3` | `y = 0.2990*x1 + 0.5870*x2 + 0.1140*x3 + 0.0000`, but only after many epochs: inputs in [0, 1] aren't centered on zero. With the defaults (500 epochs, learning rate 0.1) it stops at `0.2964*x1 + 0.5834*x2 + 0.1126*x3 + 0.0039` |
| Same, standardized | `dl train dense --weights 0.299,0.587,0.114 --bias 0 --input-min 0 --input-max 1 --noise 0 --standardize` | The same result in the default 500 epochs |
| Inputs far from zero | `dl train dense --input-min 9 --input-max 11 --epochs 30 --log-every 5` | Diverges with the default learning rate 0.1 |
| Same, standardized | `dl train dense --input-min 9 --input-max 11 --noise 0 --standardize` | `y = 3.0000*x1 - 2.0000*x2 + 1.0000` |
| Eight inputs | `dl train dense --weights 1,-1,0.5,2,-0.25,0,3,-2 --bias -0.5 --noise 0 --epochs 1500 --lr 0.5` | All eight weights and the bias |

`--standardize` trains on inputs rescaled to mean 0 and standard deviation 1, then converts the
learned weights back, so the saved model takes the raw inputs (see
[Feature scaling](#feature-scaling-why-one-learning-rate-doesnt-fit-all-weights)).

Some of these examples run as CTest cases (`cli.example_*`). All of them, and several outputs
at once, are covered by unit tests in
[dense_regression.test.cpp](libs/models/src/dense_regression.test.cpp).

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
| `libs/tensor` | Row-major N-d `Tensor`, elementwise ops, `matmul`, `transpose` |
| `libs/neural-network` | `Parameter` (a value tensor + its gradient), layers (`Dense` so far) with hand-written `backward()` |
| `libs/loss-function` | Loss functions and their gradients (`mean_squared_error`, for spans and tensors) |
| `libs/optimizer` | Optimizers (`StochasticGradientDescent`) |
| `libs/data` | `Dataset` (inputs and targets as matrices), generator `make_linear`, feature `Standardization` |
| `libs/serialization` | safetensors reader/writer |
| `libs/onnx` | `ModelBuilder`: builds, checks and saves ONNX graphs (wraps protobuf) |
| `libs/models` | Per model: training recipe, checkpoint save/load, ONNX export |
| `apps/deep-learning` | CLI `deep-learning` (+ symlink alias `dl`): `train` / `predict` / `export <model>`, one file per model in `src/commands/` |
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
        serialization["serialization"]
        onnx["onnx"]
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
    models --> optimizer
    models --> loss_function
    models --> data
    models --> serialization
    models --> onnx
    optimizer --> neural_network
    neural_network --> tensor
    serialization --> tensor
    onnx --> tensor
    tensor --> core
    data --> tensor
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
    s1["1 ✅ Single neuron"] --> s2["2 🚧 Dense layer"]
    s2 --> s3["3 Logistic regression"]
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
- **Fit a line:** given a number x, predict y. The data are points on a line, with or
  without noise, and the neuron must recover its slope and intercept.
- **Celsius → Fahrenheit:** from pairs of temperatures, learn the conversion `F = 1.8·C + 32`
  without being told the formula.
- **Learn a single value:** with a constant target, the neuron learns that value (or the mean of
  noisy targets).
- **What can go wrong:** a learning rate that's too large diverges, and inputs far from zero
  train slowly.

**2. 🚧 Dense layer**\
*Technology:* `y = W·x + b` with a weight matrix on `Tensor`, many inputs and outputs (linear
regression), whole batches as matrices, feature standardization.
- ✅ **Fit a plane:** from two inputs (x₁, x₂), predict a height y = w₁x₁ + w₂x₂ + b. The same
  idea as a line, one dimension up. Also hyperplanes with any number of inputs, like RGB →
  grayscale.
- ✅ **Several outputs at once:** learn a linear map from 3 inputs to 2 outputs, e.g. converting
  colors between color spaces (library and tests; the CLI trains one output so far).
- **Fit a curve with polynomials:** feed x, x², x³, … as inputs to fit a curve like `sin(2πx)`
  from a few noisy points. With too high a degree the curve passes through every training point
  but wiggles wildly in between (**overfitting**). That's what train/validation splits and L2
  regularization are for.
- **Predict house prices:** from features of a district (median income, rooms per house, age,
  location), predict the median house price (California housing dataset, 20,640 districts).
  Features have very different scales, which shows why inputs must be normalized.

**3. Logistic regression**\
*Technology:* sigmoid activation (output between 0 and 1 = probability), binary cross-entropy
loss, classification instead of regression.
- **Logical operations:** learn AND, OR, NAND and NOT from their truth tables: two 0/1 inputs
  → one 0/1 output. They're linearly separable, so one neuron learns them exactly.
- **Separate two groups of points:** given 2D points from two clusters, predict which cluster a
  new point belongs to. The neuron learns a straight boundary line.
- **Recognize a flower:** from four measurements of a petal and sepal, tell whether an iris is
  *setosa* or not (Iris dataset, 150 flowers).
- **Predict admission:** from two exam scores, predict the probability that a student gets
  admitted.
- **Where it fails, XOR:** output 1 when exactly one input is 1. No straight line separates these
  cases, so one neuron can't learn it. That motivates hidden layers.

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
- **Predict the next value of a series:** from the last N values, predict the next one. First a
  noisy sine wave, then real seasonal data such as monthly airline passengers or daily
  temperatures.

**5. Training toolkit**\
*Technology:* optimizers (momentum, RMSProp, Adam), learning-rate schedules, weight
initialization (Xavier/He), batch normalization, dropout, weight decay, early stopping, dataset
loaders.
- **Handwritten digit recognition (MNIST):** given a 28×28-pixel grayscale image of a
  handwritten digit, say which digit 0–9 it is. 70,000 images (60,000 for training, 10,000 for
  testing). This is the "hello world" of deep learning; an MLP reaches about 98% accuracy.
- **Recognize clothing (Fashion-MNIST):** the same format, but the images show 10 kinds of
  clothing (shirt, sneaker, bag, …). A harder drop-in replacement for MNIST.
- **Compare training techniques:** train the same network with plain gradient descent vs. Adam,
  with and without dropout, and compare how fast and how well each learns.

**6. Autograd**\
*Technology:* reverse-mode automatic differentiation over a computation graph. Layers only
define their forward pass; gradients are computed automatically.
- **No new problem; a new capability.** Networks whose data flow isn't a simple chain (skip
  connections, recurrent loops, attention) can't be trained with a hand-written chain of
  `backward()` calls. Autograd computes their gradients automatically, and it must reproduce the
  stage 1–5 results exactly.

**7. Convolutional networks (CNN)**\
*Technology:* `Conv2d` (im2col + `matmul`), pooling, and a faster CPU `matmul` (OpenMP or
BLAS), the baseline for the GPU backends of branch G.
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
- **Decide whether a review is positive or negative:** sentiment classification of 50,000 IMDB
  movie reviews with a transformer encoder.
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
- **Wake-word detection:** spot one of 35 short commands like "yes", "stop" or "left" in
  one-second clips (Google Speech Commands, about 100,000 clips), the task behind "Hey Siri"
  and "OK Google".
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
- **Recognize faces, the classic way (Eigenfaces):** PCA on the AT&T/ORL faces (40 people, 10
  photos each), the 1991 method, related to the autoencoders of stage 8.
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

## Theory: how a neuron learns (backpropagation)

A neuron with one input computes $y = w x + b$. Its output feeds a loss $L$: one number saying how
wrong the prediction is. Here that's the mean squared error against a target $t$. Training moves
every parameter against the slope of the loss, so we need $\frac{\partial L}{\partial w}$ and
$\frac{\partial L}{\partial b}$.

```mermaid
flowchart LR
    weight["weight w"] --> neuron["y = w * x + b"]
    bias["bias b"] --> neuron
    input["input x"] --> neuron
    neuron --> loss["loss L(y)"]
```

In the code this neuron is a `Dense(1, 1)` layer: its weight and bias are $1 \times 1$ and
$1$-element tensors, and the formulas below are what
[`Dense::backward()`](libs/neural-network/src/dense.cpp) computes when every matrix is
$1 \times 1$.

**Where one input is enough:**
- *Sensor calibration:* turn a raw reading (ADC counts of a thermometer, load cell or pressure
  sensor) into physical units with a gain $w$ and an offset $b$, fitted from a few reference
  measurements.
- *Hooke's law:* from measured forces and extensions of a spring, find its stiffness, a classic
  physics-lab exercise.
- *Celsius → Fahrenheit:* learn $F = 1.8\,C + 32$ from pairs of temperatures, the first lesson
  of many deep-learning courses (e.g. Udacity's *Intro to TensorFlow for Deep Learning*).
- *Textbook datasets:* Galton's heights of parents and children (1886, where the word
  "regression" comes from), and the *Old Faithful* geyser, where the waiting time predicts the
  length of the next eruption.

### Step 1: local derivatives of the neuron

Differentiate $y = w x + b$ with respect to each input, treating the others as constants:

| Derivative | Value | Why |
|---|---|---|
| $\frac{\partial y}{\partial w}$ | $x$ | $w x$ is linear in $w$ with slope $x$; $b$ doesn't depend on $w$ |
| $\frac{\partial y}{\partial b}$ | $1$ | $b$ enters with coefficient 1 |
| $\frac{\partial y}{\partial x}$ | $w$ | $w x$ is linear in $x$ with slope $w$ |

### Step 2: the chain rule

$L$ depends on $w$ only through $y$, so
$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial w}$.
The neuron doesn't know which loss follows it, so `backward()` receives
$g = \frac{\partial L}{\partial y}$ as `output_gradient` and multiplies it by the local derivatives:

$$
\frac{\partial L}{\partial w} = g \cdot x, \qquad
\frac{\partial L}{\partial b} = g, \qquad
\frac{\partial L}{\partial x} = g \cdot w
$$

**Intuition:** nudge $w$ by a small $\varepsilon$. Then $y$ changes by $x\varepsilon$, and $L$
changes by $g x \varepsilon$. A large input $x$ gives $w$ a lot of influence, so it gets a large
gradient. An input of $x = 0$ means $w$ had no effect on this sample, so its gradient is 0.

### Where g comes from

For the mean squared error over $N$ samples, $L = \frac{1}{N}\sum_i (y_i - t_i)^2$, so

$$
g_i = \frac{\partial L}{\partial y_i} = \frac{2}{N}\,(y_i - t_i)
$$

This is [`loss_function::mean_squared_error_gradient()`](libs/loss-function/src/mean_squared_error.cpp).
$g > 0$ means the prediction is too high, and $g < 0$ means it's too low. $w$ and $b$ appear in
every sample's prediction, so their total gradient is the **sum over all samples**. That's why
`backward()` adds to the gradients, and `zero_gradient()` resets them before each step.

### Worked example (one sample, $N = 1$)

Take $w = 2$, $b = 1$, $x = 3$, target $t = 5$:

| Quantity | Calculation | Value |
|---|---|---|
| Forward: $y$ | $2 \cdot 3 + 1$ | 7 |
| Loss: $L$ | $(7 - 5)^2$ | 4 |
| $g = \partial L / \partial y$ | $2 \cdot (7 - 5)$ | 4 |
| $\partial L / \partial w$ | $g \cdot x = 4 \cdot 3$ | **12** |
| $\partial L / \partial b$ | $g = 4$ | **4** |
| $\partial L / \partial x$ | $g \cdot w = 4 \cdot 2$ | **8** |

This exact example is the test `Dense.OneInputWorkedExample` in
[dense.test.cpp](libs/neural-network/src/dense.test.cpp).

**Numerical check**, the same idea as the gradient-check tests: with $w = 2.001$, $y = 7.003$
and $L = 2.003^2 = 4.012009$. So $\Delta L / \Delta w \approx 0.012009 / 0.001 \approx 12.01$,
which matches $\partial L / \partial w = 12$.

**One gradient-descent step** with learning rate $0.1$ gives $w \leftarrow 2 - 0.1 \cdot 12 = 0.8$
and $b \leftarrow 1 - 0.1 \cdot 4 = 0.6$. Then $y = 0.8 \cdot 3 + 0.6 = 3.0$ overshoots below the
target 5, and later steps settle in. With many samples, the per-sample gradients average out,
and training converges to $w \approx 2$, $b \approx 1$.

### Why compute ∂L/∂x?

For a single neuron, $x$ is the input data, so nobody uses $\frac{\partial L}{\partial x}$. In a
network, this neuron's $x$ is the **previous layer's output**. $\frac{\partial L}{\partial x}$
becomes the $g$ that layer receives, and it repeats the same steps. That's backpropagation: each
layer turns "gradient of my output" into "gradients of my parameters" plus "gradient of my
input", and passes the latter backwards.

## Theory: several inputs

The chapter above holds for every weight of every layer in this project. This chapter shows
what changes when the neuron gets more inputs, and how a whole dataset is processed in one
matrix product.

### One neuron, n inputs

A neuron with n inputs has one weight per input and one bias:

$$
y = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b = \mathbf{w} \cdot \mathbf{x} + b
$$

With two inputs, every sample is a 3D point $(x_1, x_2, y)$, and the neuron is a **plane**:
$w_1$ is its slope along the $x_1$ axis, $w_2$ its slope along $x_2$, and $b$ its height above
the origin. With n inputs it is a hyperplane in n + 1 dimensions. One input is the case n = 1.

**Where several inputs are used:**
- *Plane fitting in 3D point clouds:* find the ground in a LiDAR scan of a self-driving car, or a
  table or bin floor under objects a robot should pick. Libraries like PCL first pick the points
  that lie on the plane (RANSAC), then refine the plane with exactly this least-squares fit.
- *RGB → grayscale:* the luminance $Y = 0.299R + 0.587G + 0.114B$ (ITU-R BT.601) is a neuron with
  three inputs and no bias.
- *Advertising → sales:* how TV, radio and newspaper budgets drive sales, the running example of
  linear regression in *An Introduction to Statistical Learning* (James et al.).
- *Fuel efficiency:* predict miles per gallon from cylinders, horsepower, weight and year (Auto
  MPG dataset, used in TensorFlow's "basic regression" tutorial).
- *House prices:* California housing, 8 features per district, in scikit-learn.
- *Medicine:* the scikit-learn diabetes dataset predicts disease progression from age, BMI,
  blood pressure and six blood measurements.
- *Finance:* the Fama–French model explains a stock's return as a weighted sum of market, size
  and value factors.

**The derivatives don't change.** $y$ is linear in each weight, and $w_k$ multiplies only $x_k$,
so the local derivatives are the one-input table, once per input:

| Derivative | Value |
|---|---|
| $\frac{\partial y}{\partial w_k}$ | $x_k$ |
| $\frac{\partial y}{\partial b}$ | $1$ |
| $\frac{\partial y}{\partial x_k}$ | $w_k$ |

With $g = \frac{\partial L}{\partial y}$ from the loss, the chain rule gives, for every k:

$$
\frac{\partial L}{\partial w_k} = g \cdot x_k, \qquad
\frac{\partial L}{\partial b} = g, \qquad
\frac{\partial L}{\partial x_k} = g \cdot w_k
$$

Each weight is updated as if it were the only one, using only its own input. A weight whose
input is large gets a large gradient, and a weight whose input is always 0 never moves. In
vector form: $\frac{\partial L}{\partial \mathbf{w}} = g\,\mathbf{x}$ and
$\frac{\partial L}{\partial \mathbf{x}} = g\,\mathbf{w}$.

**The weights are a row.** A single neuron has a weight **vector** $(w_1, \dots, w_n)$ and one
bias, not a matrix. The code stores it as a matrix with a single row, shape `[1, n]`: that's
`Dense(n, 1)`. The reason is the next chapter: with several neurons, each one adds a row.

### Many samples at once: the input matrix

Training evaluates the neuron on every sample. Instead of a loop, put the N samples into the
rows of an input matrix X and their targets into a column $\mathbf{t}$:

$$
X =
\begin{bmatrix}
x_{11} & \cdots & x_{1n} \\
\vdots &        & \vdots \\
x_{N1} & \cdots & x_{Nn}
\end{bmatrix}
\quad \text{(row } i = \text{sample } i\text{)}, \qquad
X \text{ is } N \times n
$$

All N predictions are then one matrix product with the weight row $W = [w_1 \cdots w_n]$:

$$
\mathbf{y} = X W^\top + b, \qquad y_i = \sum_k x_{ik} w_k + b \quad (N \times 1)
$$

$W^\top$ appears because both X and W store one thing per row: X a sample, W a neuron. Each
prediction is a row of X times the row of W. In plane fitting, X is $N \times 2$ (N points, two
coordinates each), W is $1 \times 2$, and $\mathbf{y}$ is the column of heights the plane
predicts.

### Gradients for a whole batch

The loss gradient $\mathbf{g}$ is a column with one entry per sample. Every weight appears in
every prediction, so its gradient is the per-sample rule $g \cdot x$ summed over samples:

| Gradient | Sum over samples | Matrix form | Shape |
|---|---|---|---|
| $\frac{\partial L}{\partial w_k}$ | $\sum_i g_i x_{ik}$ | $\mathbf{g}^\top X$ | $1 \times n$, like W |
| $\frac{\partial L}{\partial b}$ | $\sum_i g_i$ | sum of $\mathbf{g}$ | $1$, like b |
| $\frac{\partial L}{\partial x_{ik}}$ | $g_i w_k$ | $\mathbf{g}\, W$ | $N \times n$, like X |

A gradient always has the shape of the thing it differentiates, and only one arrangement of
$\mathbf{g}$, X and W gives that shape, so the matrix forms are easy to rebuild from the shapes
alone.

### Worked example: a plane, two samples

The data come from the plane $y = 3x_1 - 2x_2 + 1$. Start from $\mathbf{w} = (1, 1)$, $b = 0$:

$$
X = \begin{bmatrix} 1 & 2 \\ -1 & 0.5 \end{bmatrix}, \quad
\mathbf{t} = \begin{bmatrix} 0 \\ -3 \end{bmatrix}, \quad
W = \begin{bmatrix} 1 & 1 \end{bmatrix}, \quad b = 0
$$

| Quantity | Calculation | Value |
|---|---|---|
| Forward: $\mathbf{y} = XW^\top + b$ | $(1 + 2,\; -1 + 0.5)$ | $(3,\; -0.5)$ |
| Errors $\mathbf{y} - \mathbf{t}$ | $(3 - 0,\; -0.5 + 3)$ | $(3,\; 2.5)$ |
| Loss $L$ | $(3^2 + 2.5^2) / 2$ | 7.625 |
| $\mathbf{g} = \frac{2}{2}(\mathbf{y} - \mathbf{t})$ | | $(3,\; 2.5)$ |
| $\partial L / \partial w_1$ | $3 \cdot 1 + 2.5 \cdot (-1)$ | **0.5** |
| $\partial L / \partial w_2$ | $3 \cdot 2 + 2.5 \cdot 0.5$ | **7.25** |
| $\partial L / \partial b$ | $3 + 2.5$ | **5.5** |

The two weight gradients, as one product: $\mathbf{g}^\top X = (0.5,\; 7.25)$. This example is
the test `Dense.PlaneWorkedExample` in [dense.test.cpp](libs/neural-network/src/dense.test.cpp).

One step with learning rate 0.1 gives $\mathbf{w} = (0.95,\; 0.275)$ and $b = -0.55$. The
predictions become $(0.95,\; -1.3625)$ and the loss drops from 7.625 to about 1.79. $w_1$ hardly
moves: both samples are too high, but $x_1$ is +1 in one and −1 in the other, so their pulls on
$w_1$ almost cancel. Over many steps and samples, the weights settle at $(3, -2)$ and $b$ at 1.

### The exact answer: the normal equation

For a linear model there is a closed-form solution. Append a column of ones to X, so the bias
becomes one more weight: $\tilde{X} = [X \;\; \mathbf{1}]$ and $\beta = (w_1, \dots, w_n, b)$.
At the minimum the gradient is zero, $\tilde{X}^\top(\tilde{X}\beta - \mathbf{t}) = 0$, so

$$
\beta = (\tilde{X}^\top \tilde{X})^{-1} \tilde{X}^\top \mathbf{t}
$$

[dense_regression.test.cpp](libs/models/src/dense_regression.test.cpp) solves this system (in
`double`, by Gaussian elimination) and checks that gradient descent arrives at the same weights
on noisy data. Why not always use the formula? It exists only because the model is linear. Once
a network has nonlinear layers there's no closed form, and gradient descent is the only option.
It also gets expensive for many inputs: $\tilde{X}^\top \tilde{X}$ is $(n + 1) \times (n + 1)$.

### Feature scaling: why one learning rate doesn't fit all weights

The mean squared error of a linear model is a bowl. Its curvature along weight $w_k$ is
$2 \cdot \text{mean}(x_k^2)$ (the Hessian is $\frac{2}{N}\tilde{X}^\top\tilde{X}$). Gradient
descent uses one learning rate $\eta$ for every weight, and:
- the steepest direction limits it: above $\eta = 2 / \lambda_{\max}$ (the largest curvature)
  training diverges;
- the flattest direction sets the speed: the error along it shrinks by a factor of
  $1 - \eta \lambda_{\min}$ per epoch.

When inputs have very different scales, or sit far from zero, the bowl is a long, narrow
valley, and no single learning rate is both stable and fast. Inputs in $[9, 11]$ give
$\text{mean}(x^2) \approx 100$, so the learning rate has to stay below about 0.005, while the
bias, the only parameter whose input is 1, would like 0.5 or more. Inputs in $[0, 1]$ are
milder, but their nonzero mean still couples the weights with the bias and slows training down.
Real data are usually worse: in house prices, the number of rooms is around 5 while the
population of a district is in the thousands.

**Standardization** fixes this: rescale every input with the mean $\mu_k$ and standard deviation
$\sigma_k$ of the training data, $x'_k = (x_k - \mu_k) / \sigma_k$. All inputs then have mean 0
and standard deviation 1, the bowl is nearly round, and one learning rate suits every weight.

A model trained on $x'$ expects scaled inputs. Since the layer is linear, the scaling can be
folded back into the weights, so the saved model takes the raw inputs:

$$
y = \sum_k w'_k \frac{x_k - \mu_k}{\sigma_k} + b'
\quad\Longrightarrow\quad
w_k = \frac{w'_k}{\sigma_k}, \qquad b = b' - \sum_k \frac{w'_k \mu_k}{\sigma_k}
$$

That's [`data::fit_standardization()` and `data::standardize()`](libs/data/src/standardization.cpp),
[`models::fold_standardization()`](libs/models/src/dense_regression.cpp), and the
`--standardize` flag of `train dense`. Folding works whenever the first layer is linear,
because standardizing is itself a linear map plus a shift. Many libraries instead save $\mu$
and $\sigma$ next to the model as a preprocessing step.

## Theory: several outputs (several neurons)

So far one neuron predicts one number. Many problems need several numbers from the same inputs.
The answer is several neurons side by side, each with its own weights, all reading the same
inputs. That's where the weight **matrix** comes from.

**Where several outputs are used:**
- *Color space conversion:* JPEG converts every pixel from RGB to YCbCr with a $3 \times 3$
  matrix plus an offset: three inputs, three outputs.
- *Camera color correction:* a camera's image processor maps its sensor colors to standard
  colors with a $3 \times 3$ color correction matrix, fitted by least squares from a photo of a
  color chart with known patches (e.g. the 24-patch ColorChecker).
- *Image registration:* an affine transform $x' = a x + b y + c$, $y' = d x + e y + f$ maps
  points of one image onto another. Fitted from matching points, it's a layer with two inputs
  and two outputs.
- *Textbook dataset:* Linnerud (in scikit-learn) predicts three body measurements (weight, waist,
  pulse) from three exercise results (chin-ups, sit-ups, jumps).
- *The last layer of a classifier:* to recognize handwritten digits, the final layer has 10
  outputs, one score per digit. With 784 pixel inputs that is a $10 \times 784$ weight matrix
  (scores become probabilities with softmax, see the roadmap).

### Stacking neurons into a weight matrix

Give the layer m neurons. Neuron j computes $y_j = w_{j1} x_1 + \dots + w_{jn} x_n + b_j$. Write
the weight rows of all neurons below each other:

$$
W =
\begin{bmatrix}
w_{11} & w_{12} & \cdots & w_{1n} \\
w_{21} & w_{22} & \cdots & w_{2n} \\
\vdots &        &        & \vdots \\
w_{m1} & w_{m2} & \cdots & w_{mn}
\end{bmatrix}
\quad \text{(row } j = \text{neuron } j\text{)}, \qquad
\mathbf{b} = \begin{bmatrix} b_1 \\ \vdots \\ b_m \end{bmatrix}
$$

For one sample (a column $\mathbf{x}$), all m outputs are one matrix-vector product,
$\mathbf{y} = W\mathbf{x} + \mathbf{b}$. That's the `Dense` layer: weight `[outputs, inputs]`,
bias `[outputs]`, the same layout as PyTorch's `nn.Linear` and ONNX's `Gemm`. One neuron with n
inputs is the special case m = 1, a single row. Because even one neuron is stored this way, the
same code, checkpoint format and ONNX export work for any number of outputs.

### All samples, all neurons

With the batch matrix X ($N \times n$) and the targets T ($N \times m$, one column per output),
every prediction of every neuron is one matrix product:

$$
Y = X W^\top + \mathbf{b}, \qquad
Y_{ij} = \sum_k X_{ik} W_{jk} + b_j \quad (N \times m)
$$

$Y_{ij}$ is "sample i times the weights of neuron j", row i of X with row j of W, and the bias
row is added to every sample. This is [`Dense::forward()`](libs/neural-network/src/dense.cpp);
`Dense.ForwardComputesWeightedSumPerNeuronAndSample` in
[dense.test.cpp](libs/neural-network/src/dense.test.cpp) works through a small example.

### Gradients in matrix form

The loss is the mean squared error over all $N \cdot m$ entries of Y, so its gradient G has the
shape of Y:

$$
G_{ij} = \frac{\partial L}{\partial Y_{ij}} = \frac{2}{N m}\,(Y_{ij} - T_{ij})
$$

The single-output table from the previous chapter holds for every neuron j, with column j of G
in place of $\mathbf{g}$. Stacking the rows gives:

| Gradient | Sum | Matrix form | Shape |
|---|---|---|---|
| $\frac{\partial L}{\partial W_{jk}}$ | $\sum_i G_{ij} X_{ik}$ | $G^\top X$ | $m \times n$, like W |
| $\frac{\partial L}{\partial b_j}$ | $\sum_i G_{ij}$ | column sums of G | $m$, like $\mathbf{b}$ |
| $\frac{\partial L}{\partial X_{ik}}$ | $\sum_j G_{ij} W_{jk}$ | $G W$ | $N \times n$, like X |

This is [`Dense::backward()`](libs/neural-network/src/dense.cpp), and
`Dense.GradientMatchesNumericalEstimate` checks every entry of all three against finite
differences. For a single sample written as a column, the forms become
$\frac{\partial L}{\partial W} = \mathbf{g}\mathbf{x}^\top$ and
$\frac{\partial L}{\partial \mathbf{x}} = W^\top\mathbf{g}$.

The input gradient is the only place where the neurons meet: every input feeds every neuron, so
$\frac{\partial L}{\partial X_{ik}}$ sums over all of them. That is what a previous layer
receives in a deeper network.

### The outputs are independent problems, for now

Row j of $G^\top X$ uses only column j of G, the errors of neuron j. So with mean squared error,
training m outputs is the same as training m separate neurons, and the normal equation solves
them column by column: $B = (\tilde{X}^\top \tilde{X})^{-1} \tilde{X}^\top T$.
`DenseRegression.SeveralOutputsAreIndependentPlanes` in
[dense_regression.test.cpp](libs/models/src/dense_regression.test.cpp) learns two planes at once
this way. The outputs stop being independent when they share something: hidden layers that all
outputs read from, or a softmax that makes class scores compete.

## Adding a model

1. Add a layer in `libs/neural-network`, a loss in `libs/loss-function` and so on, each with a `<file>.test.cpp` next to it.
2. Add a training recipe, checkpoint save/load and ONNX export in `libs/models`, with a test
   that runs the exported model in ONNX Runtime.
3. Add `apps/deep-learning/src/commands/<model>.cpp` with `register_<model>_commands()` and call it from
   `main.cpp`.
