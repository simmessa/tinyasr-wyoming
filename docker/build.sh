#!/usr/bin/env bash
# Build the Italian tinyasr Wyoming container image.
# Extra arguments are passed to the container builder, for example --no-cache.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

image="${IMAGE_NAME:-tinyasr-wyoming-it}:${IMAGE_TAG:-latest}"
runtime="${CONTAINER_RUNTIME:-}"

if [[ -z "$runtime" ]]; then
    if command -v docker >/dev/null 2>&1; then
        runtime=docker
    elif command -v podman >/dev/null 2>&1; then
        runtime=podman
    else
        echo "error: Docker or Podman is required to build the image" >&2
        exit 1
    fi
fi

if ! command -v "$runtime" >/dev/null 2>&1; then
    echo "error: container runtime not found: $runtime" >&2
    exit 1
fi

echo "Building $image with $runtime from $repo_root"
"$runtime" build "$@" --file Dockerfile --tag "$image" .
echo "Built $image"
