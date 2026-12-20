FROM ubuntu:26.04

ARG DEBIAN_FRONTEND=noninteractive

# Toolchain: GCC 15, CMake (4.x in 26.04), Ninja, ccache, debugger, formatting/linting.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-15 g++-15 libc6-dev make \
        cmake ninja-build ccache gdb \
        clang-format clang-tidy \
        git ca-certificates curl \
        python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

ENV CC=gcc-15 \
    CXX=g++-15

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
