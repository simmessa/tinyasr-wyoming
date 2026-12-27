#!/bin/sh
# Start the tinyasr Wyoming ASR server. Every default can be overridden with
# an environment variable; extra arguments are appended to the command line.
set -eu

lang_arg=
if [ -n "${DEFAULT_LANG:-}" ]; then
    lang_arg="--lang $DEFAULT_LANG"
fi

# shellcheck disable=SC2086 # lang_arg is intentionally word-split
exec /usr/local/bin/wyoming \
    --model "${MODEL:-/models/en-es-it-pt.tzf.gz}" \
    --vad "${VAD:-/models/silero_vad.onnx.gz}" \
    --lid "${LID:-/models/tinylid.bin.gz}" \
    --para "${PARA:-/models/tinypar.tpar.gz}" \
    --listen "${LISTEN:-0.0.0.0:10300}" \
    --threads "${THREADS:-4}" \
    $lang_arg \
    "$@"
