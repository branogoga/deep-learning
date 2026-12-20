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

## Adding a stage

1. Add a layer in `libs/neural-network`, a loss in `libs/loss-function` and so on, each with a `<file>.test.cpp` next to it.
2. Add a training recipe, checkpoint save/load and ONNX export in `libs/models`, with a test
   that runs the exported model in ONNX Runtime.
3. Add `apps/deep-learning/src/commands/<model>.cpp` with `register_<model>_commands()` and call it from
   `main.cpp`.
