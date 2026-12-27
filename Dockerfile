# tinyasr-wyoming-it — a Wyoming speech-to-text server for Home Assistant
# (and any other Wyoming client), with everything needed for Italian baked in:
# the en/es/it/pt model, Silero VAD, tinylid language detection and tinypar
# punctuation. The server is a single static binary with zero dependencies.
#
#   podman build -t tinyasr-wyoming-it .
#   podman run --rm -p 10300:10300 tinyasr-wyoming-it
#
# Environment: LISTEN (default 0.0.0.0:10300), THREADS (4),
# DEFAULT_LANG (unset = detect per utterance with tinylid),
# MODEL / VAD / LID / PARA (model paths inside the image).

# ---- build ----
FROM rust:1-alpine AS build
WORKDIR /src
# The crate has no dependencies: manifest and sources are the whole story.
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release --bin wyoming

# ---- runtime ----
FROM alpine:3.22
# uid 1000 plays nicely with `podman run --userns=keep-id`.
RUN adduser -D -u 1000 wyoming
COPY --from=build /src/target/release/wyoming /usr/local/bin/wyoming
COPY --chown=wyoming:wyoming \
    models/en-es-it-pt.tzf.gz \
    models/silero_vad.onnx.gz \
    models/tinylid.bin.gz \
    models/tinypar.tpar.gz \
    /models/
COPY docker/entrypoint.sh /entrypoint.sh
USER wyoming
EXPOSE 10300
ENTRYPOINT ["/entrypoint.sh"]
