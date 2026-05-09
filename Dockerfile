# syntax=docker/dockerfile:1
# ─── Build stage ─────────────────────────────────────────────────────────────
FROM rocm/dev-ubuntu-22.04:latest AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake ninja-build git \
        hipblas-dev rocsolver-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --recursive https://github.com/localai-org/vibevoice.cpp .

RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DVIBEVOICE_BUILD_EXAMPLES=ON \
        -DVIBEVOICE_GGML_HIPBLAS=ON \
        -DVIBEVOICE_SHARED=ON \
    && cmake --build build -j$(nproc)

# ─── Runtime stage (CLI) ─────────────────────────────────────────────────────
FROM rocm/dev-ubuntu-22.04:latest AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        hipblas python3 python3-pip \
    && pip3 install --no-cache-dir huggingface_hub[cli] \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/build/bin/vibevoice-cli /usr/local/bin/vibevoice-cli
COPY --from=builder /src/build/third_party/ggml/src/libggml*.so* /usr/local/lib/
COPY --from=builder /src/build/libvibevoice.so* /usr/local/lib/
RUN ldconfig

WORKDIR /data
VOLUME ["/data/models"]

ENV HSA_OVERRIDE_GFX_VERSION=""
ENV HIP_VISIBLE_DEVICES=0

ENTRYPOINT ["vibevoice-cli"]
CMD ["--help"]

# ─── Server stage ────────────────────────────────────────────────────────────
FROM runtime AS server

RUN pip3 install --no-cache-dir flask gunicorn

COPY server/server.py /app/server.py

WORKDIR /data
VOLUME ["/data/models"]

ENV PORT=8080
ENV MODELS_DIR=/data/models

EXPOSE 8080

ENTRYPOINT ["gunicorn", "--chdir", "/app", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "120", "--access-logfile", "-", "server:app"]
