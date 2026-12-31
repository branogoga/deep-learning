# Intel MKL, in a stage of its own. The oneAPI packages bring several GB of libraries, tools
# and documentation; the matrix product needs only a few shared libraries of them, which the
# final image copies from this stage. The program loads them at run time (dlopen), so neither
# headers nor link-time libraries are needed.
FROM ubuntu:24.04 AS mkl

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
    && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
        > /etc/apt/sources.list.d/oneAPI.list \
    && apt-get update && apt-get install -y --no-install-recommends intel-oneapi-mkl \
    && rm -rf /var/lib/apt/lists/*
# The single dynamic library (mkl_rt), the GNU OpenMP threading layer, the core and the
# kernels for each instruction set (def/mc3: SSE, avx2, avx512), plus the license.
RUN mkdir -p /opt/mkl/lib \
    && cd /opt/intel/oneapi/mkl/latest/lib \
    && cp -a libmkl_rt.so* libmkl_core.so* libmkl_gnu_thread.so* libmkl_sequential.so* \
             libmkl_intel_lp64.so* libmkl_def.so* libmkl_mc3.so* libmkl_avx2.so* \
             libmkl_avx512.so* /opt/mkl/lib/ \
    && cp -a /opt/intel/oneapi/mkl/latest/share/doc/mkl/licensing /opt/mkl/ 2>/dev/null || true

FROM ubuntu:26.04

ARG DEBIAN_FRONTEND=noninteractive

# Toolchain: GCC 15, CMake (4.x in 26.04), Ninja, ccache, debugger, formatting/linting.
# OpenBLAS (built for every x86-64 generation, picks its kernel at run time), for the
# matrix product backends of chapter 2.5.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-15 g++-15 libc6-dev make \
        cmake ninja-build ccache gdb \
        clang-format clang-tidy \
        git ca-certificates curl \
        python3 python3-venv \
        libopenblas0-pthread \
    && rm -rf /var/lib/apt/lists/*

ENV CC=gcc-15 \
    CXX=g++-15

# Intel MKL's run-time libraries, from the stage above.
COPY --from=mkl /opt/mkl /opt/mkl
RUN echo /opt/mkl/lib > /etc/ld.so.conf.d/mkl.conf && ldconfig

# ONNX Runtime (official prebuilt release) - used by tests to run exported ONNX models.
# Building it from source via Conan would take far longer than everything else combined.
ARG ONNXRUNTIME_VERSION=1.32.0
RUN curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" \
        | tar -xz -C /opt \
    && mv "/opt/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}" /opt/onnxruntime
ENV ONNXRUNTIME_ROOT=/opt/onnxruntime

# Conan 2 in its own virtualenv (Ubuntu forbids system-wide pip installs).
RUN python3 -m venv /opt/conan \
    && /opt/conan/bin/pip install --no-cache-dir "conan>=2.10,<3"
ENV PATH=/opt/conan/bin:$PATH

# The base image ships a non-root user "ubuntu" (uid 1000). Pre-create the cache dirs so
# the named volumes mounted there by devcontainer.json are owned by that user.
ENV CCACHE_DIR=/home/ubuntu/.cache/ccache
RUN mkdir -p /home/ubuntu/.conan2 /home/ubuntu/.cache/ccache \
    && chown -R ubuntu:ubuntu /home/ubuntu

USER ubuntu
WORKDIR /workspace
