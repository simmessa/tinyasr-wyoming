#!/usr/bin/env bash
# Stop the tinyasr Wyoming ASR server started by start.sh.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f wyoming.pid ]]; then
    echo "not running (no wyoming.pid)" >&2
    exit 1
fi
pid=$(cat wyoming.pid)
if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "stopped (pid $pid)"
else
    echo "not running (stale pid $pid)"
fi
rm -f wyoming.pid
