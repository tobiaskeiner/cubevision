#!/usr/bin/env bash
# The desk webcam helper for plus2: `cubevision serve` on the AMD GPU (MIGraphX), the camera cropped to the
# native 1280x720 window the cube sits in. Extra arguments are passed on (--allow-origin https://…).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export ORT_DYLIB_PATH=${ORT_DYLIB_PATH:-/usr/lib/libonnxruntime.so}
export CUBE_MODELS=${CUBE_MODELS:-$root/models}
# CUBE_CONTROLS="" leaves the camera's controls as they are
controls=${CUBE_CONTROLS-exposure_dynamic_framerate=0,power_line_frequency=1,focus_automatic_continuous=0}
args=(serve --device migraphx --crop "${CUBE_CROP:-1280:720:340:0}")
[[ -n $controls ]] && args+=(--controls "$controls")
exec "$root/target/release/cubevision" "${args[@]}" "$@"
