FROM ubuntu:26.04

ARG DEBIAN_FRONTEND=noninteractive

# Toolchain: GCC 15, CMake (4.x in 26.04), Ninja, ccache, debugger, formatting/linting.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-15 g++-15 libc6-dev make \
        cmake ninja-build ccache gdb \
        clang-format clang-tidy \
        git ca-certificates \
        python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

ENV CC=gcc-15 \
    CXX=g++-15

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
