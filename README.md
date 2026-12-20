# deep-learning

Neural networks from scratch in C++23, built up step by step from a single neuron to U-Net.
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
build/debug/apps/deep-learning/dl train neuron --epochs 200 --noise 0.1 --output neuron.safetensors
build/debug/apps/deep-learning/dl predict neuron -m neuron.safetensors -- -2 0 3.5
build/debug/apps/deep-learning/dl export neuron -m neuron.safetensors -o neuron.onnx
```

### Examples: what a single neuron can learn

`train neuron` generates data from `y = slope·x + intercept` (plus optional Gaussian noise) and
fits `y = w·x + b` to it. The commands below assume `dl` is on your `PATH`, or run from
`build/debug/apps/deep-learning/`.

| Example | Command | Result |
|---|---|---|
| A single value (constant) | `dl train neuron --slope 0 --intercept 3 --noise 0 --epochs 300` | `y = 0.0000*x + 3.0000`: the weight goes to 0 and the value goes into the bias |
| A line | `dl train neuron --slope 2 --intercept 1 --noise 0` | `y = 2.0000*x + 1.0000` |
| Negative slope | `dl train neuron --slope -3 --intercept 0.5 --noise 0 --epochs 300` | `y = -3.0000*x + 0.5000` |
| Noisy data | `dl train neuron --slope 2 --intercept 1 --noise 0.5 --samples 1000` | Close to `2x + 1`: the best fit to noisy samples (the least-squares line), not the exact line |
| Learning rate too large | `dl train neuron --learning-rate 1.5 --epochs 30 --log-every 5` | The loss explodes: every step overshoots the minimum by more than it corrects |
| Inputs far from zero | `dl train neuron --x-min 2 --x-max 4 --epochs 30 --log-every 10` | Diverges with the default learning rate 0.1 |
| Same, smaller learning rate | `dl train neuron --x-min 2 --x-max 4 --learning-rate 0.05 --epochs 6000 --noise 0` | Converges, but needs about 20× more epochs. This is why inputs are normalized to around zero in practice. |

Some of these examples run as CTest cases (`cli.example_*`), and the same situations are covered
by unit tests in `libs/models/src/single_neuron.test.cpp`.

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
| `libs/neural-network` | `Parameter`, layers (`Neuron` so far) with hand-written `backward()` |
| `libs/loss-function` | Loss functions and their gradients (`mean_squared_error`) |
| `libs/optimizer` | Optimizers (`StochasticGradientDescent`) |
| `libs/data` | Dataset generators (`make_linear`) |
| `libs/serialization` | safetensors reader/writer |
| `libs/onnx` | `ModelBuilder`: builds, checks and saves ONNX graphs (wraps protobuf) |
| `libs/models` | Per stage: training recipe, checkpoint save/load, ONNX export |
| `apps/deep-learning` | CLI `deep-learning` (+ symlink alias `dl`): `train` / `predict` / `export <model>`, one file per stage in `src/commands/` |
| `libs/testing` | Test helpers, e.g. `numerical_gradient` finite-difference checker (header-only) |

Each library is a CMake target `dl::<name>`, created with `dl_add_library()` in
`cmake/DlHelpers.cmake`. First-party code links `dl::project_options` (warnings, `-Werror` in
the presets, sanitizers).

### Dependency graph

Arrows point from a component to what it depends on. Edges already implied by another path are
left out (e.g. `models → core` goes through `data`). Dashed boxes are third-party packages, and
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
    data --> core
    loss_function --> core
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

1. ✅ Single neuron, 1 → 1, hand-derived gradients
2. Multiple inputs and outputs: one dense layer on `Tensor`, linear and logistic regression
3. MLP: `Layer` interface, `Sequential`, activations, mini-batches (XOR, MNIST)
4. Autograd: tape-based reverse mode (needed for graphs with skip connections)
5. CNN: Conv2d (im2col), pooling, batch norm
6. U-Net: encoder/decoder, upsampling, concatenating skip connections, Dice loss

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

The stage 1 neuron computes $y = w x + b$. Its output feeds a loss $L$: one number saying how
wrong the prediction is. Here that's the mean squared error against a target $t$. Training moves
every parameter against the slope of the loss, so we need $\frac{\partial L}{\partial w}$ and
$\frac{\partial L}{\partial b}$.

```mermaid
flowchart LR
    w --> neuron["y = w·x + b"]
    b --> neuron
    x --> neuron
    neuron --> loss["L(y)"]
```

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
The neuron doesn't know which loss follows it, so `Neuron::backward()` receives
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

This is `loss_function::mean_squared_error_gradient()`. $g > 0$ means the prediction is too
high, and $g < 0$ means it's too low. $w$ and $b$ appear in every sample's prediction, so their
total gradient is the **sum over all samples**. That's why `backward()` adds with `+=`, and
`zero_gradient()` resets the sums before each step.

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

### Preview: stage 2

With many inputs and outputs, $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ with a weight matrix $W$.
The same rules become matrix operations:

$$
\frac{\partial L}{\partial W} = \mathbf{g}\,\mathbf{x}^\top, \qquad
\frac{\partial L}{\partial \mathbf{b}} = \mathbf{g}, \qquad
\frac{\partial L}{\partial \mathbf{x}} = W^\top \mathbf{g}
$$

## Adding a stage

1. Add a layer in `libs/neural-network`, a loss in `libs/loss-function` and so on, each with a `<file>.test.cpp` next to it.
2. Add a training recipe, checkpoint save/load and ONNX export in `libs/models`, with a test
   that runs the exported model in ONNX Runtime.
3. Add `apps/deep-learning/src/commands/<model>.cpp` with `register_<model>_commands()` and call it from
   `main.cpp`.
