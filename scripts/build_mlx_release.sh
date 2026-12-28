#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
metal=${1:-"$root/default.metallib"}
if [[ $# -gt 1 || ! -f $metal ]]; then
    echo 'Run ./scripts/build_metal.swift first or supply the matching mlx.metallib path as the only argument.' >&2
    exit 1
fi
metal=$(cd "$(dirname "$metal")" && pwd)/$(basename "$metal")
cd "$root"
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo 'Requires Apple Silicon macOS.' >&2; exit 1; }
echo 'Experimental Release: disables MLX C++ assertions and Metal graph validation.' >&2
args=(--scratch-path .build/mlx-release -c release --product Basalt --disable-automatic-resolution)
swift build "${args[@]}" -Xswiftc -warnings-as-errors -Xcxx -include -Xcxx "$PWD/scripts/mlx_release.h"
bin=$(swift build "${args[@]}" --show-bin-path)
symbols=$(mktemp)
trap 'rm -f "$symbols"' EXIT
nm "$bin/Basalt" > "$symbols"
if ! grep -q 'CommandEncoder12needs_commit' "$symbols" || grep -Eq 'verify_graph|has_invalid_memory|track_allocation' "$symbols"; then
    echo 'Could not verify the expected MLX Metal Release symbols. Check the pinned mlx-swift configuration.' >&2
    exit 1
fi
if [[ ! $metal -ef "$bin/mlx.metallib" ]]; then cp "$metal" "$bin/mlx.metallib"; fi
echo "$bin/Basalt"
