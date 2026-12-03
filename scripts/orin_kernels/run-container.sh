#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
workspace=$(dirname "$repo")
output=${OUTPUT_DIR:-"$workspace/SpaceDreamer_qi_runs/orin-kernels"}
flashrt=${FLASHRT_SOURCE:-"$workspace/SpaceDreamer_qi_runs/flashrt-source"}
assets=${ASSETS_DIR:-"$workspace/spacedreamer-assets"}
w4=${W4_CACHE:-"$workspace/SpaceDreamer_steerquant_runs/initial/cache/sm87"}
observation=${OBSERVATION:-"$workspace/SpaceDreamer_sparse/data/output/real-observation-study-20261110/inputs/R2026B63T0A9900010_20260824184748417_RAW/fraction-50.npz"}
: "${CUTLASS_PATH:?Set CUTLASS_PATH to the da5e086d CUTLASS checkout}"
revision=$(git -c "safe.directory=$CUTLASS_PATH" -C "$CUTLASS_PATH" rev-parse HEAD)
[[ "$revision" == da5e086dab31d63815acafdac9a9c5893b1c69e2 ]] || { echo "Unexpected CUTLASS revision $revision" >&2; exit 1; }
mkdir -p "$output"
exec docker run --rm --runtime nvidia --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,mode=1777 --shm-size=1g \
    --mount "type=bind,src=$repo,dst=/work/qi,readonly" \
    --mount "type=bind,src=$flashrt,dst=/source,readonly" \
    --mount "type=bind,src=$CUTLASS_PATH,dst=/cutlass,readonly" \
    --mount "type=bind,src=$assets,dst=/work/spacedreamer-assets,readonly" \
    --mount "type=bind,src=$observation,dst=/obs.npz,readonly" \
    --mount "type=bind,src=$w4,dst=/w4,readonly" \
    --mount "type=bind,src=$output,dst=/output" \
    -w /work/qi -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
    -e PYTHONPATH=/work/qi/src:/opt/steerquant/real_robot/src \
    -e FLASHRT_ROOT=/source -e CUTLASS_PATH=/cutlass -e BUILD_DIR=/output/build -e XDG_CACHE_HOME=/tmp/cache \
    -e FASTWAM_W4A8_EXTENSION=/w4/fastwam_steerquant_cutlass_w4a8_sm89_shape_v3/fastwam_steerquant_cutlass_w4a8_sm89_shape_v3.so \
    --entrypoint /home/nvidia/jimmy/spacedreamer/envs/ecbb369-jetpack-r36.3/bin/python \
    jimmy-spacedreamer:steerquant-w4a8-v1 -B "$@"
