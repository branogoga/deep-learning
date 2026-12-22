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

### Examples: fitting a curve with polynomials (Bishop's sine)

The classic example from Bishop, *Pattern Recognition and Machine Learning*, §1.1: 10 points
evenly spaced in [0, 1], with targets `t = sin(2πx) + noise` (Gaussian, standard deviation 0.3).
Fit polynomials of degree M = 0, 1, 3 and 9, then judge every fit on 100 fresh random points
from the same source. The polynomial is a `Dense` layer fed with the features φ₁(x), …, φ_M(x)
(see [the theory](#theory-fitting-curves-with-polynomial-features)).

```sh
dl train polynomial                      # degrees 0,1,3,9, power basis, exact solver
dl train polynomial --basis legendre     # same fits, different weights
dl train polynomial --degrees 9 --l2 1e-4
dl train polynomial --degrees 3,9 --samples 100
dl train polynomial --degrees 9 --samples 100 --solver gradient --basis chebyshev --lr 0.2
dl figures -o docs/images                # regenerates every figure in this section
```

| Degree M | Training RMS | Test RMS | Largest \|weight\|: power | Legendre | Chebyshev |
|---|---|---|---|---|---|
| 0 | 0.6623 | 0.7838 | – (only a bias) | – | – |
| 1 | 0.3704 | 0.5605 | 0.86 | 0.86 | 0.86 |
| 3 | 0.1871 | **0.4223** | 2.0 | 1.05 | 0.82 |
| 9 | **0.0000** | 0.6639 | 173 | 1.42 | 1.32 |

M = 0 and M = 1 **underfit**: a constant and a line can't follow the sine, not even through
their own training points. M = 3 is close to the truth. M = 9 has 10 parameters for 10 points,
so it passes through every point exactly (training error 0), but it **overfits**: between and
beyond the points it swings far from the sine, and its test error is worse than the line's. All three
bases give exactly the same curves and errors; only the weights differ (see
[Legendre and Chebyshev](#orthogonal-polynomials-legendre-and-chebyshev)).

| M = 0 | M = 1 |
|---|---|
| ![Degree 0: a horizontal line](docs/images/polynomial_fit_degree_0.svg) | ![Degree 1: a falling line](docs/images/polynomial_fit_degree_1.svg) |
| **M = 3** | **M = 9** |
| ![Degree 3: close to the sine](docs/images/polynomial_fit_degree_3.svg) | ![Degree 9: through every point, wild at the ends](docs/images/polynomial_fit_degree_9.svg) |

Training error keeps falling as the degree grows. Test error falls, flattens, then rises again:
the gap between the two curves is overfitting.

![Training and test RMS error against the degree](docs/images/polynomial_errors.svg)

Two ways to tame degree 9. **More data:** the same degree 9 on 15 and 100 points. With 100
points its test RMS is 0.329, as good as degree 3 and at the noise level 0.3: no fit can predict
the noise.

| N = 15 | N = 100 |
|---|---|
| ![Degree 9 on 15 points](docs/images/polynomial_more_data_15.svg) | ![Degree 9 on 100 points](docs/images/polynomial_more_data_100.svg) |

**L2 regularization** (`--l2 λ`): penalize large weights. Too little and the curve wiggles
(λ = 0), too much and it flattens into underfitting (λ = 0.1, test RMS 0.55); in between it
follows the sine (λ = 10⁻⁴, test RMS 0.40, largest weight 3.9 instead of 173).

![Degree 9 with L2 regularization 0, 0.0001 and 0.1](docs/images/polynomial_regularization.svg)

| Command | Training RMS | Test RMS |
|---|---|---|
| `dl train polynomial --degrees 9` | 0.0000 | 0.6639 |
| `dl train polynomial --degrees 9 --l2 1e-4` | 0.0739 | 0.3952 |
| `dl train polynomial --degrees 9 --l2 0.1` | 0.3387 | 0.5545 |
| `dl train polynomial --degrees 9 --samples 15` | 0.1247 | 0.4290 |
| `dl train polynomial --degrees 9 --samples 100` | 0.3142 | 0.3287 |

**The basis matters for gradient descent.** The table above uses the exact normal equation
(`--solver normal`, the default). With `--solver gradient` (degree 9, 100 points, learning
rate 0.2), the orthogonal bases reach the exact minimum within a few hundred epochs, while the
powers u, u², … are still far from it after 5000:

![Training MSE above its minimum per epoch, for each basis](docs/images/gradient_descent_by_basis.svg)

| `--solver gradient --samples 100 --degrees 9 --lr 0.2 --epochs 2000` | Training RMS | Test RMS |
|---|---|---|
| `--basis power` | 0.3217 | 0.3300 |
| `--basis legendre` | 0.3142 | 0.3287 |
| `--basis chebyshev` | 0.3142 | 0.3287 |
| exact (`--solver normal`), any basis | 0.3142 | 0.3287 |

The table is checked by the CTest case `cli.train_polynomial`, and the behaviors (degree 9
interpolates but generalizes worse than degree 3, training error never grows with the degree,
equal fits in every basis, L2 and more data help, orthogonal bases converge faster) by
[polynomial_regression.test.cpp](libs/models/src/polynomial_regression.test.cpp). The features
are tested in [polynomial_features.test.cpp](libs/data/src/polynomial_features.test.cpp), the
exact solver in [least_squares.test.cpp](libs/models/src/least_squares.test.cpp).

### Examples: predicting house prices (California housing)

The first real data set: the 20,640 districts (census block groups, typically 600 to 3,000
people) of California in the 1990 US census (Pace and Barry, 1997). From 8 features of a
district, predict its median house value. It's the data set behind scikit-learn's
`fetch_california_housing` and the first project in Géron's *Hands-On Machine Learning*. The
model is a `Dense(8, 1)` layer, plain linear regression (see
[the theory](#theory-real-data-california-housing)).

```sh
bash scripts/download_california_housing.sh      # once: 440 kB into data/ (git-ignored), checksum verified
dl train housing                                 # gradient descent on standardized inputs   1.3 s
dl train housing --solver normal                 # the exact least-squares answer            0.1 s
dl train housing --no-standardize                # raw inputs: diverges
dl train housing --no-standardize --lr 2e-7      # stable, but learns almost nothing in 1000 epochs
dl train housing -o house.safetensors            # save the model (it takes raw inputs)
dl predict dense -m house.safetensors -- 8.3252,41,6.98,1.02,322,2.56,37.88,-122.23
```

The last command predicts the first district of the file (Berkeley hills): `y = 4.1272`, i.e.
$412,720, against an actual median value of $452,600. The inputs are in the order of the
weights table below.

Run times are for the release build, including loading the CSV file. The data is split once,
shuffled: 16,512 training and 4,128 test districts (`--test-fraction 0.2`, `--seed 42`).

| `dl train housing` | RMS error | Mean \|error\| | R² |
|---|---|---|---|
| Predict the mean ($206,778) for every test district | $114,848 | $90,735 | 0.000 |
| Linear model, training districts | $72,615 | $53,118 | 0.605 |
| Linear model, test districts | **$71,599** | **$53,070** | **0.611** |
| Exact least squares (`--solver normal`), test | $71,599 | $53,070 | 0.611 |

Eight numbers per district explain 61% of the variance of house prices, and the typical miss
drops from $91k to $53k. Gradient descent on standardized inputs lands exactly on the
least-squares answer. Test error is no worse than training error: with 9 parameters and 16,512
districts, this model is far too simple to overfit. It underfits (see below).

![Predicted against actual house value for 500 test districts](docs/images/housing_predicted_vs_actual.svg)

**What the weights say.** The command prints every weight two ways: per standard deviation of
its feature (trained on standardized inputs, so the weights compare with each other), and per
unit of the raw feature (after folding the standardization back in):

| Feature | Typical spread (1 std. dev.) | Weight per std. dev. | Weight per unit |
|---|---|---|---|
| median income | 1.9 ($19,000) | **+$82,577** | +$43,451 per $10,000 |
| house age | 12.6 years | +$11,963 | +$950 per year |
| rooms per household | 2.5 rooms | −$25,907 | −$10,180 per room |
| bedrooms per household | 0.49 bedrooms | +$30,270 | +$61,750 per bedroom |
| population | 1,147 people | −$484 | −$0.42 per person |
| occupants per household | 11.6 people | −$3,973 | −$342 per person |
| latitude | 2.1° | **−$89,998** | −$42,210 per degree |
| longitude | 2.0° | **−$86,914** | −$43,429 per degree |
| bias | | $206,778 (the mean price) | −$3,688,284 |

- **Income matters most** among the district's own features: one standard deviation more
  income, about $19,000, comes with $83k more house value.
- **Location matters as much:** going north (latitude) or east (longitude) lowers the price by
  about $42k per degree. Both point away from the coast between San Francisco and Los Angeles.
  A straight plane is a crude map, though (see below).
- **Don't read single weights causally.** Rooms get a negative weight and bedrooms a positive
  one, which sounds absurd. But the two are strongly correlated (0.85): the model only ever sees
  them together, so it can trade weight between them. Holding bedrooms fixed, more rooms means
  smaller bedrooms per room, and the pair of weights describes that, not "rooms lower prices".
- **The raw bias is not a price:** −$3.7 million is the prediction at latitude 0, longitude 0
  (off the coast of Africa) with zero income. On standardized inputs the bias is the average
  price, $206,778, the prediction for a perfectly average district.

**Edge cases in the data** (the [theory](#theory-real-data-california-housing) has more):
- **Capped values:** 965 districts (4.7%) have a median value of exactly $500,001: the census
  stored everything above $500,000 as that. In the figure they form the vertical stripe at 5,
  and the model predicts anything from $250k to $690k for them. Median income is capped at 15
  ($150,000) and house age at 52 years in the same way.
- **Negative prices:** a linear model doesn't know prices are positive. A few poor, inland
  districts get predictions below $0.
- **Outliers:** one district has 1,243 occupants per household and another 142 rooms per
  household (institutions, resorts). Squared errors give such points a lot of pull.

**Why standardize?** With raw inputs, population is in the thousands while bedrooms are around
one. At the default learning rate 0.1 the loss goes 5.6 → 1.2·10¹² → 5.3·10²³ → 2.4·10³⁵ → ∞ in
four epochs. The largest learning rate that doesn't diverge, about 2·10⁻⁷, is far too small for
every other weight: after 1000 epochs R² is 0.003, no better than predicting the mean.
Standardized, the same 1000 epochs reach the exact minimum:

![Training error above its minimum per epoch, raw against standardized inputs](docs/images/housing_gradient_descent.svg)

Median income alone already explains a good part of the price; the other features add the rest:

![Median income against median house value for 500 districts](docs/images/housing_income_vs_value.svg)

The CTest case `cli.train_housing` checks the test-set numbers above (it exists only once the
data is downloaded). Unit tests cover the CSV reader
([csv.test.cpp](libs/data/src/csv.test.cpp)), the derived features
([california_housing.test.cpp](libs/data/src/california_housing.test.cpp), the first district
against scikit-learn's values), the split ([split.test.cpp](libs/data/src/split.test.cpp)), the
metrics ([regression_metrics.test.cpp](libs/models/src/regression_metrics.test.cpp)) and the
standardize-fit-fold recipe ([linear_regression.test.cpp](libs/models/src/linear_regression.test.cpp)).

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
| `libs/data` | `Dataset` (inputs and targets as matrices), generators `make_linear` and `make_sine`, feature `Standardization`, `PolynomialFeatures` (power, Legendre, Chebyshev), `read_numeric_csv`, `load_california_housing`, `split_dataset` |
| `libs/serialization` | safetensors reader/writer |
| `libs/onnx` | `ModelBuilder`: builds, checks and saves ONNX graphs (wraps protobuf) |
| `libs/models` | Per model: training recipe, checkpoint save/load, ONNX export; the exact least-squares solver, polynomial regression, `fit_linear_regression` (standardize, fit, fold back) and `regression_metrics` |
| `libs/plot` | SVG line and scatter charts, used by `dl figures` for the images in `docs/images/` |
| `apps/deep-learning` | CLI `deep-learning` (+ symlink alias `dl`): `train` / `predict` / `export <model>`, one file per model in `src/commands/`; `figures` |
| `scripts` | `build.sh`, and `download_*.sh` for real data sets (into the git-ignored `data/`) |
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
    models --> serialization
    models --> onnx
    optimizer --> neural_network
    neural_network --> tensor
    serialization --> tensor
    onnx --> tensor
    tensor --> core
    plot --> core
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

**2. ✅ Dense layer**\
*Technology:* `y = W·x + b` with a weight matrix on `Tensor`, many inputs and outputs (linear
regression), whole batches as matrices, feature standardization.
- ✅ **Fit a plane:** from two inputs (x₁, x₂), predict a height y = w₁x₁ + w₂x₂ + b. The same
  idea as a line, one dimension up. Also hyperplanes with any number of inputs, like RGB →
  grayscale.
- ✅ **Several outputs at once:** learn a linear map from 3 inputs to 2 outputs, e.g. converting
  colors between color spaces (library and tests; the CLI trains one output so far).
- ✅ **Fit a curve with polynomials:** feed x, x², x³, … (or Legendre and Chebyshev
  polynomials) as inputs to fit a curve like `sin(2πx)` from a few noisy points. With too high
  a degree the curve passes through every training point but wiggles wildly in between
  (**overfitting**). That's what train/validation splits and L2 regularization are for.
- ✅ **Predict house prices:** from features of a district (median income, rooms per house, age,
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

`fit_least_squares` in [least_squares.cpp](libs/models/src/least_squares.cpp) solves this system
(in `double`, by Gaussian elimination), and its tests check that gradient descent arrives at the
same weights on noisy data. Why not always use the formula? It exists only because the model is linear. Once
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

## Theory: fitting curves with polynomial features

A `Dense` layer can only draw lines, planes and hyperplanes. To fit a curve like `sin(2πx)`
with it, don't change the layer: change what it sees. Example:
[Bishop's sine](#examples-fitting-a-curve-with-polynomials-bishops-sine).

### Linear in the weights, not in x

Compute fixed functions of the input first, the **features** (or basis functions)
$\phi_1(x), \dots, \phi_M(x)$, and feed them to the layer as if they were M separate inputs:

$$
y(x) = w_1 \phi_1(x) + w_2 \phi_2(x) + \dots + w_M \phi_M(x) + b
$$

With $\phi_j(x) = x^j$ this is a polynomial of degree M. The curve is nonlinear in x, but y is
still linear in the weights, and that's all training cares about. The input matrix X becomes the
**design matrix** Φ, with $\Phi_{ij} = \phi_j(x_i)$, and everything from
[several inputs](#theory-several-inputs) applies unchanged: the gradient is $\Phi^\top g$ and
the [normal equation](#the-exact-answer-the-normal-equation) gives the exact answer.
`PolynomialFeatures::expand` in
[polynomial_features.cpp](libs/data/src/polynomial_features.cpp) turns a column of x into Φ,
and `PolynomialModel` in [polynomial_regression.hpp](libs/models/include/dl/models/polynomial_regression.hpp)
chains it with a `Dense(M, 1)`.

Two details:
- The constant $\phi_0 = 1$ is left out: the bias already plays that role. Degree 0 is then a
  `Dense` layer with no inputs at all, $y = b$, which learns the mean of the targets.
- Every basis is evaluated on $u = \frac{2x - x_{min} - x_{max}}{x_{max} - x_{min}} \in [-1, 1]$,
  not on x itself. It's the same idea as
  [feature scaling](#feature-scaling-why-one-learning-rate-doesnt-fit-all-weights), and it
  matters a lot (see [conditioning](#why-the-basis-matters-conditioning)).

Other fixed features work the same way: $\sin(kx)$ and $\cos(kx)$ (Fourier), Gaussian bumps
$e^{-(x - c_j)^2 / 2s^2}$ around chosen centers (radial basis functions), splines. Their limits
are discussed [at the end](#limits-of-fixed-features).

### Underfitting and overfitting

The degree M sets the **capacity** of the model: how wiggly a curve it can draw.
- **Underfitting:** the model is too simple for the data. M = 0 (a constant) and M = 1 (a line)
  can't follow a sine, so their error is large on the training points *and* on new points.
- **Overfitting:** the model is flexible enough to fit the noise. M = 9 has 10 parameters
  (9 weights and a bias) for 10 points, so it can pass through every one of them, noise
  included. Training error 0, yet between the points the curve swings far from the sine, and on
  new points it does worse than a line.
- In between, M = 3 captures the shape without chasing the noise.

The warning sign of overfitting is the gap between training and test error, and very large
weights that cancel each other out (173 for the power basis at M = 9, against 2 at M = 3).

### Training, validation and test error

Errors are reported as the root mean squared error $E_{RMS} = \sqrt{\frac{1}{N}\sum_i (y_i - t_i)^2}$:
it's in the units of t, and it doesn't depend on N, so data sets of different sizes compare
directly. Training error alone can't detect overfitting: it only ever falls as M grows,
because a degree-M polynomial can always copy the best degree-(M − 1) one by setting its last
weight to 0. So the data is split:
- **training set:** the weights are fitted on it;
- **validation set:** used to choose what training can't, the **hyper-parameters** (M, λ,
  learning rate, number of epochs), by picking the values with the lowest validation error;
- **test set:** touched once, at the very end, for an honest estimate of the error on new data.
  Once it's used to make choices, it becomes a second validation set and its error is too
  optimistic.

With little data, **k-fold cross-validation** reuses it: split into k parts, train on k − 1
and validate on the remaining one, k times, and average. The sine example keeps it short: it
uses one held-out set of 100 points and calls it "test", but because we look at its curve to
pick M, in a real project it would be the validation set.

### Bias and variance

Imagine repeating the experiment many times, each time with a new set of 10 noisy points. The
expected squared error at a point x splits into three parts:

```math
\mathbb{E}\big[(y(x) - t)^2\big] = \underbrace{\big(\mathbb{E}[y(x)] - h(x)\big)^2}_{\text{bias}^2}
+ \underbrace{\mathbb{E}\big[(y(x) - \mathbb{E}[y(x)])^2\big]}_{\text{variance}}
+ \underbrace{\sigma^2}_{\text{noise}}
```

where $h(x) = \sin(2\pi x)$ is the truth and σ the noise level.
- **Bias:** how far the *average* fit is from the truth. High for M = 0 or 1: even averaged over
  many data sets, a line is not a sine.
- **Variance:** how much the fit changes from one data set to the next. High for M = 9 on 10
  points: every new draw of noise gives a completely different wiggle.
- **Noise:** σ² can't be beaten by any model. Here σ = 0.3, so no test RMS can go much below 0.3.

Raising M trades bias for variance. The best M is where their sum is smallest, and it depends
on N.

### More data

Variance shrinks as N grows: with many points the noise averages out, and there are no longer
enough parameters to pass through every point. With N = 100, the same degree 9 has a test RMS
of 0.329, as good as degree 3 and at the noise level. A rough rule: the more parameters, the
more data you need. Collecting data is often impossible or expensive, which is why
regularization exists.

### What regularization means

**Regularization** is anything that keeps a model from fitting the noise. The word comes from
mathematics: a problem is *regular* (well-posed) when it has exactly one solution and that
solution changes only a little when the data change a little. Fitting degree 9 to 10 points
fails the second condition: the curve can pass through every point, so it follows whatever
noise was drawn, and slightly different noise gives a completely different curve with weights
in the hundreds. With more parameters than points it fails the first one too: infinitely many
curves pass through all the points exactly.

Least squares answers its question perfectly, but the question, "fit these points as closely as
possible", doesn't tell noise from signal. Regularizing changes the question so it has one
stable answer, usually by adding a preference for *simple* models. The training error gets
worse, by design: we give up fitting the training points perfectly to fit new points better.

### L2 regularization (ridge regression, weight decay)

How to say "simple" in numbers? An overfitted polynomial is a sum of huge terms that almost
cancel (+173·u⁹, −160·u⁷, …), and the cancellation is what makes it wiggle between the points.
A smooth curve like the sine needs only small weights. So add a second term to the loss that
charges for the size of the weights:

$$
E = \frac{1}{N}\sum_{i=1}^{N} (y_i - t_i)^2 + \lambda \sum_{j=1}^{M} w_j^2
$$

The first term says "fit the points", the second "keep the weights small", and λ ≥ 0 is the
exchange rate between them. Passing exactly through a noisy point needs large weights, which
are now expensive; following the general trend is cheap. Degree 9 on Bishop's 10 points:

| λ | Training RMS | Test RMS | Largest \|weight\| | |
|---|---|---|---|---|
| 0 | 0.0000 | 0.6639 | 173 | fits the noise (overfitting) |
| 10⁻⁴ | 0.0739 | 0.3952 | 3.9 | follows the sine |
| 0.1 | 0.3387 | 0.5545 | 0.77 | too stiff (underfitting again) |

λ = 0 is plain least squares, and a large λ pushes every weight towards 0 and the model towards
a constant. The bias is not penalized: moving the whole curve up or down doesn't make it wiggle,
so it shouldn't cost anything.

An equivalent view: minimizing $\text{MSE} + \lambda \lVert w \rVert^2$ gives the same answer as
minimizing the MSE alone *subject to* $\lVert w \rVert \le c$, for some radius c that shrinks
as λ grows. The weights may only live inside a ball around 0, and the best fit is where the
MSE's elliptical contours first touch that ball.

**Gradient descent:** the penalty adds $2\lambda w_j$ to each weight's gradient, so one step is

$$
w \leftarrow w - \eta\,(\nabla_w \text{MSE} + 2\lambda w) = (1 - 2\eta\lambda)\,w - \eta\,\nabla_w \text{MSE}
$$

Every step first shrinks the weights by a constant factor, hence the name **weight decay**.
Think of a spring pulling every weight back towards 0: a weight stays large only if the data
keep pushing it there. Noise pushes in random directions that average out, the signal pushes
consistently, so the weights that only served the noise decay away. This is the `l2_regularization` of `TrainingConfiguration` in
[training.hpp](libs/models/include/dl/models/training.hpp).

**Exact solution:** setting the gradient to zero adds λ to the diagonal of the normal equation,
scaled by N because the MSE is a mean (by N·m for m outputs, since the MSE averages over all
N·m numbers):

$$
\beta = (\tilde{\Phi}^\top \tilde{\Phi} + N\lambda D)^{-1}\, \tilde{\Phi}^\top \mathbf{t},
\qquad D = \mathrm{diag}(1, \dots, 1, 0)
$$

The 0 in D is the unpenalized bias. Adding a positive diagonal also makes the matrix
invertible even when $\tilde{\Phi}^\top \tilde{\Phi}$ is not (more features than points,
duplicate columns). `fit_least_squares` in [least_squares.cpp](libs/models/src/least_squares.cpp)
implements it, and [least_squares.test.cpp](libs/models/src/least_squares.test.cpp) checks that
gradient descent reaches the same weights for several λ.

λ is a hyper-parameter, chosen on the validation set. Its effect depends on the features: it
penalizes the weights, and a weight of 1 on $u^9$ means something different from a weight of
1 on $P_9(u)$. So the same λ gives different fits in different bases, unlike plain least
squares.

**Why squares?** Nothing forces this exact formula; L2 is popular because it's convenient. The
gradient is just $2\lambda w$, the exact solution still exists, and it has a clean
probabilistic meaning: least squares is the most likely fit if the noise is Gaussian, and
adding $\lambda \lVert w \rVert^2$ makes it the most likely fit if, before seeing any data, we
also believed the weights to be Gaussian around 0, i.e. small weights more likely than large
ones (the *maximum a posteriori* estimate, Bishop §1.2.5). A different belief gives a
different penalty.

### Other ways to regularize

Other penalty terms:
- **L1** (lasso), $\lambda \sum_j |w_j|$: pushes weights to exactly 0, switching useless
  features off, so the model is **sparse**. In the constraint view the ball becomes a diamond,
  and the MSE contours usually touch it at a corner, where some weights are 0. No closed form.
  Its Bayesian prior is the Laplace distribution, sharply peaked at 0.
- **Elastic net:** L1 + L2 together, sparse but stable when features are correlated.
- **Smoothness penalty**, $\lambda \int y''(x)^2 \, dx$: penalizes curvature directly, which is
  closer to "don't wiggle" than "small weights". That's how smoothing splines work.
- **Hard limit:** keep $\lVert w \rVert \le c$ instead of adding a penalty (max-norm, used with
  dropout).

Why penalize the weights when what we dislike is the wiggle? For a deep network "wiggliness" is
hard to measure, while the sum of squared weights is cheap to compute and to differentiate. Small
weights are a cheap stand-in for a simple function.

Many regularizers don't add a term to the loss at all, and in deep learning they matter even
more:
- **A smaller model:** a lower degree, fewer neurons or layers. Capacity is the bluntest knob.
- **More data**, or **data augmentation**: flipped, shifted or noisy copies of images count as
  new samples. N = 100 fixes degree 9 completely in the sine example.
- **Early stopping:** stop training when the validation error starts to rise. Gradient descent
  fits the broad shape first and the noise last, so stopping early is a lot like L2.
- **Dropout:** randomly switch neurons off during training, so no single neuron can memorize
  details (roadmap stage 5).
- **Noise injection:** add noise to the inputs or weights during training; for a linear model,
  input noise is mathematically equivalent to L2.

Which ones and how strong is decided the same way as λ: on the validation set.

### Orthogonal polynomials: Legendre and Chebyshev

Any basis of polynomials up to degree M spans the same curves, so it gives the same exact fit.
But the powers $u^n$ are a bad basis: on [-1, 1], $u^7$ and $u^9$ look almost the same (left
figure), so the columns of Φ are nearly parallel. Orthogonal polynomials fix this by making
the basis functions as different from each other as possible.

| Powers | Legendre | Chebyshev |
|---|---|---|
| ![Powers u^n for n = 0..5](docs/images/basis_power.svg) | ![Legendre polynomials P_n for n = 0..5](docs/images/basis_legendre.svg) | ![Chebyshev polynomials T_n for n = 0..5](docs/images/basis_chebyshev.svg) |

Think of functions on [-1, 1] as vectors, with a dot product that sums (integrates) their
product over the interval, optionally with a weight function w(u):

$$
\langle f, g \rangle = \int_{-1}^{1} f(u)\, g(u)\, w(u)\, du
$$

A family $p_0, p_1, \dots$ is **orthogonal** when $\langle p_m, p_n \rangle = 0$ for m ≠ n.
Apply Gram–Schmidt to $1, u, u^2, \dots$: with w(u) = 1 you get the Legendre polynomials, with
$w(u) = 1/\sqrt{1 - u^2}$ the Chebyshev polynomials. Both can be computed with a three-term
recurrence, which is what `basis_values` does: no powers, no cancellation.

**Legendre** $P_n$:

$$
P_0 = 1, \quad P_1 = u, \quad (n + 1)\,P_{n+1} = (2n + 1)\,u\,P_n - n\,P_{n-1}
$$

$$
P_2 = \tfrac{1}{2}(3u^2 - 1), \quad P_3 = \tfrac{1}{2}(5u^3 - 3u), \qquad
\int_{-1}^{1} P_m P_n \, du = \frac{2}{2n + 1}\,\delta_{mn}, \qquad P_n(1) = 1
$$

Orthogonal with the plain, uniform weight, so they match evenly spread data like ours. Used in
physics (the multipole expansion of gravitational and electric potentials, angular parts of
atomic orbitals), in Gauss–Legendre quadrature (the standard way to integrate numerically),
and in spectral methods for differential equations.

**Chebyshev** $T_n$ (first kind), defined by $T_n(\cos\theta) = \cos(n\theta)$:

$$
T_0 = 1, \quad T_1 = u, \quad T_{n+1} = 2u\,T_n - T_{n-1}, \qquad
T_2 = 2u^2 - 1, \quad T_3 = 4u^3 - 3u
$$

A cosine in disguise: substitute $u = \cos\theta$ and $T_n$ becomes $\cos(n\theta)$, so it
stays between −1 and 1 and touches ±1 exactly n + 1 times, equally high everywhere (figure).
Two consequences:
- **Minimax:** among all polynomials of degree n with leading coefficient 1, $2^{1-n}T_n$ has
  the smallest maximum on [-1, 1]. Truncated Chebyshev series are therefore almost the best
  possible polynomial approximation of a smooth function in the worst-case sense. That's how
  Chebfun computes with functions, the usual starting point for the approximations inside math
  libraries, and the idea behind Chebyshev filters in signal processing.
- **Chebyshev nodes** $u_k = \cos\frac{(2k + 1)\pi}{2n}$, the zeros of $T_n$, cluster towards
  the ends of the interval. Interpolating at them avoids **Runge's phenomenon**, the wild
  oscillations near the ends when a high-degree polynomial is forced through evenly spaced
  points (exactly what M = 9 does in the sine example). The $T_n$ are also exactly orthogonal
  as a *sum* over these nodes, checked in
  [polynomial_features.test.cpp](libs/data/src/polynomial_features.test.cpp).

### Why the basis matters: conditioning

How "nearly parallel" the features are is measured by the **condition number** of
$\Phi^\top\Phi$: its largest eigenvalue divided by its smallest. For a basis including the
constant, with points spread evenly (the integrals of $\phi_i\phi_j$ over the interval):

| Degree | Powers of x on [0, 1] | Powers of u on [-1, 1] | Legendre | Chebyshev |
|---|---|---|---|---|
| 3 | 1.6 · 10⁴ | 68 | 7.0 | 5.9 |
| 5 | 1.5 · 10⁷ | 1.9 · 10³ | 11 | 8.4 |
| 9 | **1.6 · 10¹³** | 1.7 · 10⁶ | **19** | 13.5 |

(Powers of x on [0, 1] give the famous Hilbert matrix. Legendre gives the diagonal matrix
with entries 2/(2n + 1), so its condition number is exactly 2n + 1. Chebyshev is orthogonal for
its own weight, not for the uniform one, but nearly so.)

It matters for both solvers:
- **Normal equation:** a condition number of 10^k costs about k significant digits. A `float`
  has about 7, a `double` about 16. Raw powers of x at degree 9 would leave a `double`
  solution with 3 correct digits and a `float` one with none, which is why `fit_least_squares`
  solves in `double` and why the features are evaluated on u.
- **Gradient descent:** the learning rate must be small enough for the steepest direction
  (largest eigenvalue), and progress along the flattest direction (smallest eigenvalue) is then
  slower by the condition number. With 10⁶ the power basis practically stops, while Legendre and
  Chebyshev converge in a few hundred epochs (figure in the example). It's the same story as
  [feature scaling](#feature-scaling-why-one-learning-rate-doesnt-fit-all-weights), one level
  up: standardization fixes the scale of each feature, orthogonality also removes the
  correlation between them.

What orthogonal polynomials do **not** fix is overfitting: they span the same space, so M = 9
on 10 points interpolates the noise in every basis. Better numerics, same statistics. Only
more data, a lower degree or regularization help there.

### Why not Hermite, Laguerre or Fourier?

Other classic families exist, and they fit other problems:
- **Hermite** $H_n$: orthogonal on (−∞, ∞) with weight $e^{-u^2}$. Natural when the input is
  Gaussian-distributed (polynomial chaos for uncertainty propagation, the quantum harmonic
  oscillator). Our x lives on a bounded interval.
- **Laguerre** $L_n$: orthogonal on [0, ∞) with weight $e^{-u}$. For quantities with exponential
  decay (radial functions of the hydrogen atom). Same reason.
- **Fourier** $\sin(2\pi k x)$, $\cos(2\pi k x)$: here the first feature would be the answer
  itself, and the model would recover the truth with a single weight, which hides everything
  this example is about. For periodic signals Fourier features are exactly right: audio (the
  audio branch), positional encodings in transformers and in NeRF.
- **Splines and radial basis functions** are *local*: each feature affects only part of the
  interval, so a change in one place doesn't make the curve swing elsewhere (Bishop §3.1).

### Limits of fixed features

- **You choose the features.** If the truth isn't well approximated by them, no amount of
  training helps: a polynomial can't be periodic, can't have a vertical asymptote, and outside
  the training interval it shoots off to ±∞ (extrapolation fails, even for M = 3).
- **The number of features explodes with the number of inputs.** All monomials up to degree M
  in d inputs are $\binom{d + M}{M} - 1$ features: 9 for one input at degree 9, but 308,504 for
  a 28 × 28 image (d = 784) at degree 2 alone.
- **The next step is to learn the features** instead of fixing them: put a layer with a
  nonlinear activation in front of the output layer and train both. That's the
  [multi-layer perceptron](#roadmap) (roadmap stage 4), and it's how a network fits a sine
  without being told what a sine or a polynomial is.

## Theory: real data (California housing)

Synthetic data is clean by construction: we know the true function, the noise is Gaussian, and
every input has the range we chose. Real data has none of that. Example:
[house prices](#examples-predicting-house-prices-california-housing).

### From a file to a data set

`load_california_housing` in [california_housing.cpp](libs/data/src/california_housing.cpp)
reads the raw file with `read_numeric_csv` ([csv.cpp](libs/data/src/csv.cpp)) and builds the
features. Its 9 columns hold totals per district: total rooms, total bedrooms, population,
households. Totals mostly measure how big a district is, not what its houses are like, so they
are divided by the number of households: **rooms per household**, **bedrooms per household**,
**occupants per household**. Choosing and constructing inputs like this is **feature
engineering**. It's the part a linear model can't do for itself, and the part neural networks
will later learn (roadmap stage 4). The target is converted to units of $100,000, so it's
around 1 to 5 instead of 100,000 to 500,000.

### Training and test sets, shuffled

`split_dataset` in [split.cpp](libs/data/src/split.cpp) shuffles the districts, then holds out
20% as a test set. Shuffling matters here: the file is grouped by region (it starts in the
Berkeley hills, row 5,000 is in Los Angeles, row 15,000 in San Diego), so neighboring rows are
neighboring districts. Taking the last 20% without shuffling would test a model trained on some
regions on entirely different ones. The split is reproducible from `--seed`. With 20,640 samples a single held-out
set is enough to estimate the error; with few samples
[cross-validation](#training-validation-and-test-error) is better.

### Standardization, fitted on the training set only

The 8 features live on wildly different scales: bedrooms per household is around 1 (standard
deviation 0.49), population around 1,400 (standard deviation 1,147). As in
[feature scaling](#feature-scaling-why-one-learning-rate-doesnt-fit-all-weights), that makes
the loss surface a narrow valley. In numbers, for $\tilde{X}^\top \tilde{X} / N$:

| Inputs | Largest eigenvalue | Condition number | Largest stable learning rate |
|---|---|---|---|
| raw | 3.3 · 10⁶ | 5.7 · 10¹⁰ | ≈ 3 · 10⁻⁷ |
| standardized | 2.0 | 44.5 | ≈ 0.5 |

The step must be below about 1 / (largest eigenvalue) or it overshoots and diverges, and
progress along the flattest direction is then slower by the condition number. Raw inputs
leave gradient descent nothing usable. After standardization 44.5 remains, because some
features are strongly correlated: latitude and longitude (−0.93; California runs from north-west
to south-east) and rooms and bedrooms (0.85). Standardization fixes scales, not correlations.

`fit_linear_regression` in [linear_regression.cpp](libs/models/src/linear_regression.cpp)
computes the mean and standard deviation on the **training set only**, and applies the same
values to the test set. Computing them on all the data would leak information from the test
set into training: a mild case of **data leakage**, the classic way to report a better test
error than the model will really get. After training, `fold_standardization` folds the scaling
into the weights, so the saved model takes raw inputs and `dl predict dense` works on it
unchanged.

### A baseline first

Before judging a model, ask what the dumbest reasonable prediction achieves. Here it's
predicting the average training price, $206,778, for every district: RMS error $114,848.
Every number of the linear model is read against that. A model that can't beat its baseline
has learned nothing, however small its error looks in isolation. (The raw-input run at
learning rate 2·10⁻⁷ is exactly that case.)

### Metrics: RMS error, mean absolute error, R²

`regression_metrics` in [regression_metrics.cpp](libs/models/src/regression_metrics.cpp)
reports three numbers, because no single one tells everything:
- **RMS error** $\sqrt{\frac{1}{N}\sum (y_i - t_i)^2}$: in dollars, and the quantity least
  squares minimizes. Squaring makes large misses count a lot, so a few badly predicted
  districts can dominate it.
- **Mean absolute error** $\frac{1}{N}\sum |y_i - t_i|$: also in dollars, the typical miss.
  Less sensitive to outliers; RMS is always at least as large.
- **R²** $= 1 - \frac{\sum (y_i - t_i)^2}{\sum (t_i - \bar{t})^2}$: the share of the targets'
  variance the model explains, without units. 1 is perfect, 0 is the mean baseline, negative is
  worse than the baseline. Good for comparing across data sets, but it says nothing about how
  large the errors are in dollars.

### Reading the weights

On standardized inputs every weight answers the same question: how much does the prediction
change when this feature moves by one typical amount (one standard deviation)? That makes them
comparable, which raw weights aren't: −$0.42 per person and +$61,750 per bedroom are in
different units. `LinearRegression` keeps both views (`unfold_standardization` turns raw
weights into standardized ones). Two warnings:
- **Correlated features share credit arbitrarily.** When two features move together (rooms and
  bedrooms), many combinations of their weights predict almost equally well, and the model
  picks one. The individual weights can then have surprising signs and change a lot with a
  different split; their combined effect is stable. This is **multicollinearity**. L2
  regularization (`--l2`) reduces it by preferring the combination with small weights.
- **Correlation is not causation.** The weights describe the 1990 data, not what would happen
  if you added a bedroom to a house.

### Why the linear model underfits

Training and test errors are almost equal ($72.6k and $71.6k): no overfitting, so more
capacity would help. Three reasons a single plane falls short:
- **Location is not a plane.** The price per degree of latitude is one number for the whole
  state, but prices peak along the coast and around San Francisco and Los Angeles, and fall in
  between. A plane over latitude and longitude can only tilt.
- **Effects aren't linear.** The price rises with income in a curve, and flattens against the
  $500,000 cap.
- **Effects interact.** An extra room is worth more in an expensive area than in a cheap one;
  a linear model gives it the same value everywhere.

Polynomial features of all 8 inputs could add curves and interactions (degree 2 already gives
44 features), at the cost of the [feature explosion](#limits-of-fixed-features). A
multi-layer perceptron learns them instead (roadmap stage 4); on this data it typically gets
the RMS error down to around $50k.

## Adding a model

1. Add a layer in `libs/neural-network`, a loss in `libs/loss-function` and so on, each with a `<file>.test.cpp` next to it.
2. Add a training recipe, checkpoint save/load and ONNX export in `libs/models`, with a test
   that runs the exported model in ONNX Runtime.
3. Add `apps/deep-learning/src/commands/<model>.cpp` with `register_<model>_commands()` and call it from
   `main.cpp`.
