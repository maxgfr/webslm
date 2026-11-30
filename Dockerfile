# syntax=docker/dockerfile:1
#
# webslm: OpenAI-compatible server for small language models, on the CPU
# (the static image has no GPU drivers; `--device auto` finds no adapter).
# The thread count follows the container's CPU quota (`--cpus`).
#
#   docker build -t webslm .
#   docker run --rm -p 8080:8080 -v webslm-cache:/cache \
#     -e WEBSLM_MODELS=HuggingFaceTB/SmolLM2-360M-Instruct webslm
#
# By default the binary is compiled from source (static musl, rustls). The
# release workflow passes `--build-arg BINARY_SOURCE=prebuilt` to reuse the
# release binaries staged in docker-bin/<arch>/webslm instead.

ARG BINARY_SOURCE=source

FROM rust:1-alpine AS source
RUN apk add --no-cache musl-dev
# Optional: limit build parallelism (`--build-arg CARGO_BUILD_JOBS=2`).
ARG CARGO_BUILD_JOBS
WORKDIR /src
COPY . .
# rustup installs the toolchain pinned in rust-toolchain.toml.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p webslm-cli \
    && mkdir -p /out/cache \
    && cp target/release/webslm /out/webslm

# Runs on the build platform: only copies a binary, no emulation needed.
FROM --platform=$BUILDPLATFORM alpine:3 AS prebuilt
ARG TARGETARCH
COPY docker-bin/${TARGETARCH}/webslm /out/webslm
RUN chmod 0755 /out/webslm && mkdir -p /out/cache

FROM ${BINARY_SOURCE} AS binary

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=binary /out/webslm /usr/local/bin/webslm
COPY --from=binary --chown=65532:65532 /out/cache /cache
ENV WEBSLM_CACHE_DIR=/cache
VOLUME ["/cache"]
EXPOSE 8080
ENTRYPOINT ["webslm"]
CMD ["serve", "--host", "0.0.0.0"]
