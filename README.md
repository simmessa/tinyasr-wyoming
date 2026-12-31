# tinyasr-wyoming-it

A ready-to-run **Italian speech-to-text server** using [tinyasr](https://github.com/dkaraush/tinyasr) and the
[Wyoming protocol](https://github.com/rhasspy/wyoming). It is intended for Home Assistant voice satellites and any
other Wyoming client.

The implementation is a zero-dependency Rust server. It provides streaming partial transcripts, final transcripts,
language detection, word/term biasing, and audio format conversion. The container is packaged specifically for
Italian: it includes the model that supports Italian (`en-es-it-pt.tzf.gz`), Silero VAD, tinylid, and tinypar.

## What is included

- `src/bin/wyoming/` — the Wyoming TCP server, including JSON/wire handling, PCM decoding, resampling, and in-memory
  gzip decompression.
- `Dockerfile` — a multi-stage build that produces a static binary and a small Alpine runtime image with the models
  baked in.
- `docker/build.sh` — builds `tinyasr-wyoming-it:latest` with Docker or Podman.
- `docker/entrypoint.sh` — starts the server with Italian-friendly defaults and environment-based configuration.
- `start.sh` / `stop.sh` — run the server natively in the background with a pidfile and log.
- `models/` — the recognizer, VAD, language-identification, and punctuation models used by the image.

The bundled recognizer contains **Italian, English, Spanish, and Portuguese**. For an Italian-only deployment, set
`DEFAULT_LANG=it` as shown below. Without a default language, tinylid can detect the language from the speech.

## Build the Docker image

Install Docker or Podman, then run this from the repository root:

```bash
./docker/build.sh
```

The script builds `tinyasr-wyoming-it:latest`. It automatically uses Docker when available and falls back to Podman.
You can select the runtime or tag explicitly:

```bash
CONTAINER_RUNTIME=podman IMAGE_TAG=1.0 ./docker/build.sh
# Additional builder arguments are forwarded:
./docker/build.sh --no-cache
```

The equivalent direct Docker command is:

```bash
docker build -t tinyasr-wyoming-it .
```

The build context is limited by `.dockerignore`, so the image does not need the repository's entire model collection.

## Run the Italian server

Publish port `10300` (the port used inside the container) and set the default language to Italian:

```bash
docker run --rm -p 10300:10300 -e DEFAULT_LANG=it tinyasr-wyoming-it
```

With Podman, use the same command with `podman run`. To expose it on another host port, for example `10301`:

```bash
docker run --rm -p 10301:10300 -e DEFAULT_LANG=it tinyasr-wyoming-it
```

Then connect a Wyoming client to the host and published port. A client can also send `language: "it"` in its
`transcribe` event.

### Container settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `LISTEN` | `0.0.0.0:10300` | Address and port the server listens on inside the container. |
| `THREADS` | `4` | Number of decoder threads. |
| `DEFAULT_LANG` | unset | Language used when the client does not specify one; set to `it` for Italian-only use. |
| `MODEL` | `/models/en-es-it-pt.tzf.gz` | Recognizer model path inside the image. |
| `VAD` | `/models/silero_vad.onnx.gz` | Silero VAD model path. |
| `LID` | `/models/tinylid.bin.gz` | Language-identification model path. |
| `PARA` | `/models/tinypar.tpar.gz` | Punctuation/paragraph model path. |

Additional command-line arguments passed to the image are appended by the entrypoint. Wyoming has no built-in
authentication or encryption, so do not expose this server directly to the internet.

## Run natively

Build and start the server without containers:

```bash
cargo build --release --bin wyoming
./start.sh
```

`start.sh` uses the same model files and writes `wyoming.log` and `wyoming.pid`. Stop that instance with:

```bash
./stop.sh
```

For a one-off Italian server, invoke the binary directly:

```bash
./target/release/wyoming \
  --model models/en-es-it-pt.tzf.gz \
  --vad models/silero_vad.onnx.gz \
  --lid models/tinylid.bin.gz \
  --para models/tinypar.tpar.gz \
  --lang it \
  --listen 0.0.0.0:10300
```

Use `./target/release/wyoming --help` for all native options.

## Wyoming behavior

- `describe` returns the server's `info` event and capabilities.
- `ping` returns `pong`.
- `transcribe` followed by `audio-start`, zero or more `audio-chunk` events, and `audio-stop` produces a final
  `transcript`.
- With a known language, live recognition also emits `transcript-start` and `transcript-chunk` events, followed by
  the final `transcript` and `transcript-stop`.
- Audio may be mono or stereo, 8/16/24/32-bit little-endian PCM, at rates from 1 kHz to 768 kHz; the server converts
  it to 16 kHz mono floating-point audio for recognition.
- `.gz` model files are decompressed in memory at startup, so no pre-decompression step is required.

## Tests

Run the Rust test suite before changing the server:

```bash
cargo test --release
```

## Library and model information

tinyasr is a lightweight, multilingual speech-recognition library with quantized INT4 models. The full benchmark and
web demo are available at:

- [Benchmark](https://dkaraush.github.io/tinyasr/benchmark.html)
- [Web demo](https://dkaraush.github.io/tinyasr/web/)
- [Hugging Face models](https://huggingface.co/TelegramMessenger/TinyASR)

tinyasr and the model files in `models/` are licensed under the [GNU General Public License v3.0 or later](LICENSE).
Voice activity detection uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT). See the original project
for model training data and attribution details.
