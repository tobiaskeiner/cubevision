#!/usr/bin/env bash
# Crop a desk-webcam solve video to a native 1280x720 window and print the CFOP splits.
# Usage: scripts/analyze.sh <video> "<scramble>" [--device cpu|migraphx] [--crop W:H:X:Y]
set -euo pipefail

video=$1; scramble=$2; shift 2
device=cpu
crop=1280:720:280:0
while [[ $# -gt 0 ]]; do
	case $1 in
		--device) device=$2; shift 2 ;;
		--crop) crop=$2; shift 2 ;;
		*) echo "unknown option $1" >&2; exit 1 ;;
	esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
export ORT_DYLIB_PATH=${ORT_DYLIB_PATH:-/usr/lib/libonnxruntime.so}
export CUBE_MODELS=${CUBE_MODELS:-$root/models}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

ffmpeg -v error -y -i "$video" -vf "crop=$crop" -c:v libx264 -crf 14 -preset fast -an "$work/crop.mp4"

start=$(date +%s.%N)
set +e
"$root/target/release/cubevision" video "$work/crop.mp4" --scramble "$scramble" --device "$device" --json \
	2>"$work/err.txt" >"$work/out.json"
code=$?
set -e
elapsed=$(python3 -I -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.1f}')" "$start" "$(date +%s.%N)")

if [[ ! -s $work/out.json ]]; then
	echo "cubevision failed (exit $code):" >&2
	tail -5 "$work/err.txt" >&2
	exit 1
fi

python3 -I - "$work/out.json" "$video" "$elapsed" "$code" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
r = d["reconstruction"]
print(f"video     {sys.argv[2]}")
print(f"solved    {d['solved']}  (exit {sys.argv[4]}, {sys.argv[3]} s on {d['device']})")
print(f"frames    read {d['readFrames']}/{d['frames']}, cube found {d['cubeFound']}, agreement {d['agreement']:.1%}")
print(f"total     {r['time'] / 1000:.2f} s, {r['moves']} moves, {r['tps']:.2f} tps")
for s in r["steps"]:
    print(f"  {s['step']:<5} {s['duration'] / 1000:6.2f} s  {s['moves']:>3}  {s['alg']}")
if d["gaps"]:
    print(f"gaps at   {', '.join(f'{g / 1000:.1f} s' for g in d['gaps'])}")
EOF
