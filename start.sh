#!/usr/bin/env bash
# Build (if needed) and start the tinyasr Wyoming ASR server in the background.
#
# Everything can be set through the environment:
#   MODEL   recognizer model (.tzf or .tzf.gz)      default models/en-es-it-pt.tzf.gz
#   VAD     Silero VAD model                        default models/silero_vad.onnx.gz
#   LID     tinylid model for language detection    default models/tinylid.bin.gz ("" to disable)
#   PARA    tinypar model for paragraphing          default: none
#   LISTEN  address to listen on                    default 0.0.0.0:10300
#   LANG    language when the client gives none     default: none (tinylid decides, else error)
#   THREADS decoder threads                         default 4
#   BEAM    beam width                              default 4
#   NAME    program name reported in info           default tinyasr
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-models/en-es-it-pt.tzf.gz}"
VAD="${VAD:-models/silero_vad.onnx.gz}"
LID="${LID:-models/tinylid.bin.gz}"
PARA="${PARA:-}"
LISTEN="${LISTEN:-0.0.0.0:10300}"
LANG_CODE="${LANG:-}"
THREADS="${THREADS:-4}"
BEAM="${BEAM:-4}"
NAME="${NAME:-tinyasr}"

if [[ -f wyoming.pid ]] && kill -0 "$(cat wyoming.pid)" 2>/dev/null; then
    echo "already running (pid $(cat wyoming.pid)); run ./stop.sh first" >&2
    exit 1
fi

cargo build --release --bin wyoming

args=(--model "$MODEL" --vad "$VAD" --listen "$LISTEN" --threads "$THREADS" --beam "$BEAM" --name "$NAME")
[[ -n "$LID" && -f "$LID" ]] && args+=(--lid "$LID")
[[ -n "$PARA" && -f "$PARA" ]] && args+=(--para "$PARA")
[[ -n "$LANG_CODE" ]] && args+=(--lang "$LANG_CODE")

nohup ./target/release/wyoming "${args[@]}" >>wyoming.log 2>&1 &
echo $! >wyoming.pid
sleep 1
if ! kill -0 "$(cat wyoming.pid)" 2>/dev/null; then
    echo "failed to start; last log lines:" >&2
    tail -5 wyoming.log >&2
    rm -f wyoming.pid
    exit 1
fi
echo "tinyasr wyoming asr started (pid $(cat wyoming.pid)) on $LISTEN, log: wyoming.log"
