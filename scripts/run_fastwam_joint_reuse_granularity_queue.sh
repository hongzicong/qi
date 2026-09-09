#!/usr/bin/env bash
set -euo pipefail

workspace_dir="/mnt/others/qi"
output_dir="${1:?usage: $0 OUTPUT_DIR [EPISODES_PER_TASK] [MODEL_GPU] [EGL_GPU] [WORKERS]}"
episodes_per_task="${2:-50}"
model_gpu="${3:-1}"
egl_gpu="${4:-0}"
workers="${5:-4}"
python_bin="/mnt/conda-store/envs/fast-wam/bin/python"
runner="${workspace_dir}/scripts/evaluate_fastwam_joint_reuse_granularity.py"

if [[ "${model_gpu}" == "${egl_gpu}" ]]; then
    echo "MODEL_GPU and EGL_GPU must differ; same-device CUDA/EGL sync is prohibitively slow" >&2
    exit 2
fi
if (( workers < 1 || workers > 4 )); then
    echo "WORKERS must be between 1 and 4" >&2
    exit 2
fi
mkdir -p "${output_dir}"
if [[ ! -f "${output_dir}/preflight_summary.json" ]]; then
    echo "missing ${output_dir}/preflight_summary.json; run action preflight first" >&2
    exit 2
fi

conditions=(dense)
for granularity in linear_call token tile element; do
    for ratio in 0.50 0.75 0.85 0.90 0.95; do
        conditions+=("${granularity}:${ratio}")
    done
done

condition_id() {
    local spec="$1"
    if [[ "${spec}" == "dense" ]]; then
        printf 'dense\n'
    else
        printf '%s_r%s\n' "${spec%%:*}" "$(awk -v r="${spec##*:}" 'BEGIN { printf "%d", 100*r }')"
    fi
}

run_one() {
    local spec="$1" id
    id="$(condition_id "${spec}")"
    if [[ -f "${output_dir}/${id}/complete.json" ]]; then
        echo "[queue] skip complete ${id}"
        return
    fi
    local -a common=(
        env "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
        "${python_bin}" "${runner}"
        --mode closed_loop --granularity "${spec%%:*}"
        --output-dir "${output_dir}" --gpu "${model_gpu}" --egl-gpu "${egl_gpu}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task "${episodes_per_task}"
    )
    if [[ "${spec}" != "dense" ]]; then
        common+=(--post-warmup-reuse-ratio "${spec##*:}")
    fi
    echo "[queue] model-gpu${model_gpu}/egl-gpu${egl_gpu} starting ${id} with ${workers} task shards"
    local -a pids=()
    local worker task status=0
    for ((worker = 0; worker < workers; worker++)); do
        local -a shard=()
        for ((task = worker; task < 10; task += workers)); do
            shard+=("${task}")
        done
        if [[ "${#shard[@]}" -eq 0 ]]; then continue; fi
        "${common[@]}" --assigned-task-indices "${shard[@]}" \
            >"${output_dir}/scheduler_${id}_shard${worker}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then status=1; fi
    done
    if (( status != 0 )); then
        echo "[queue] ${id} has a failed shard" >&2
        return 1
    fi
    test -f "${output_dir}/${id}/complete.json"
    echo "[queue] completed ${id}"
}

echo "[queue] output=${output_dir} episodes/task=${episodes_per_task} model-gpu=${model_gpu} egl-gpu=${egl_gpu} workers=${workers}"
for spec in "${conditions[@]}"; do
    run_one "${spec}"
done
echo "[queue] all 21 conditions complete"
