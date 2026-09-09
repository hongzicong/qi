#!/usr/bin/env bash
set -euo pipefail

workspace_dir="/mnt/others/qi"
output_dir="${1:?usage: $0 OUTPUT_DIR [EPISODES_PER_TASK]}"
episodes_per_task="${2:-50}"
python_bin="/mnt/conda-store/envs/fast-wam/bin/python"
runner="${workspace_dir}/scripts/evaluate_fastwam_joint_reuse_granularity.py"

mkdir -p "${output_dir}"
if [[ ! -f "${output_dir}/preflight_summary.json" ]]; then
    echo "missing ${output_dir}/preflight_summary.json; run the OSMesa action preflight first" >&2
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

run_condition() {
    local spec="$1" id status=0 pid worker
    id="$(condition_id "${spec}")"
    if [[ -f "${output_dir}/${id}/complete.json" ]]; then
        echo "[osmesa-queue] skip complete ${id}"
        return
    fi
    local -a common=(
        --mode closed_loop --granularity "${spec%%:*}"
        --output-dir "${output_dir}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task "${episodes_per_task}"
    )
    if [[ "${spec}" != "dense" ]]; then
        common+=(--post-warmup-reuse-ratio "${spec##*:}")
    fi
    # Default to GPU0 only so GPU1 remains available for other work. The
    # episode-level flock pool keeps four workers balanced across task
    # families. A future run can explicitly opt back into two GPUs with
    # FASTWAM_GPU_IDS="0 1".
    local gpu_spec="${FASTWAM_GPU_IDS:-0}"
    local workers_per_gpu="${FASTWAM_WORKERS_PER_GPU:-4}"
    local -a selected_gpus=(${gpu_spec}) gpu_ids=() task_shards=()
    local gpu_id replica
    for gpu_id in "${selected_gpus[@]}"; do
        for ((replica = 0; replica < workers_per_gpu; replica++)); do
            gpu_ids+=("${gpu_id}")
            task_shards+=("0 1 2 3 4 5 6 7 8 9")
        done
    done
    if (( ${#gpu_ids[@]} == 0 )); then
        echo "FASTWAM_GPU_IDS must select at least one GPU" >&2
        return 2
    fi
    local -a worker_pids=()
    echo "[osmesa-queue] starting ${id}: ${#gpu_ids[@]} workers on GPU(s) ${gpu_spec} share the episode pool"
    for worker in "${!gpu_ids[@]}"; do
        local gpu_id="${gpu_ids[$worker]}"
        local -a assigned_tasks=(${task_shards[$worker]})
        env MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            "${python_bin}" "${runner}" "${common[@]}" \
            --gpu "${gpu_id}" --egl-gpu "$((1 - gpu_id))" \
            --assigned-task-indices "${assigned_tasks[@]}" \
            >"${output_dir}/scheduler_${id}_worker${worker}_gpu${gpu_id}.log" 2>&1 &
        worker_pids+=("$!")
    done
    for pid in "${worker_pids[@]}"; do
        if ! wait "${pid}"; then status=1; fi
    done
    if (( status != 0 )); then
        echo "[osmesa-queue] ${id} has a failed worker" >&2
        return 1
    fi
    test -f "${output_dir}/${id}/complete.json"
    echo "[osmesa-queue] completed ${id}"
}

echo "[osmesa-queue] output=${output_dir} episodes/task=${episodes_per_task}"
for spec in "${conditions[@]}"; do
    run_condition "${spec}"
done
echo "[osmesa-queue] all 21 conditions complete"
