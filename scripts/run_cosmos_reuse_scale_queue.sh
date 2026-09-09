#!/usr/bin/env bash
set -euo pipefail

workspace_dir="/mnt/others/qi"
output_dir="${1:?usage: $0 OUTPUT_DIR [SEED] [GPU|auto] [EGL_GPU] [MAX_PARALLEL] [GROUP]}"
seed="${2:-195}"
gpu="${3:-auto}"
egl_gpu="${4:-1}"
max_parallel="${5:-2}"
worker_group="${6:-all}"
episodes_per_task=50
runner="${workspace_dir}/scripts/evaluate_cosmos_reuse_granularity.py"
python_path="${workspace_dir}/src:/mnt/others/model/cosmos-policy"
conda_bin="/opt/conda/bin/conda"
mkdir -p "${output_dir}"

if (( max_parallel < 1 || max_parallel > 2 )); then
    echo "MAX_PARALLEL must be 1 or 2" >&2
    exit 2
fi

select_gpu() {
    local required_free_mib=$((20480 + max_parallel * 28672))
    local selected
    selected="$({
        nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
    } | awk -F, -v required="${required_free_mib}" '
        {
            index=$1; free=$2;
            gsub(/ /, "", index); gsub(/ /, "", free);
            if (free >= required && free > best) { best=free; gpu=index }
        }
        END { if (gpu != "") print gpu }
    ')"
    if [[ -z "${selected}" ]]; then
        echo "no GPU has the required ${required_free_mib} MiB free" >&2
        return 1
    fi
    printf '%s\n' "${selected}"
}

if [[ "${gpu}" == "auto" ]]; then
    gpu="$(select_gpu)"
fi
echo "[scale-queue] seed=${seed} gpu=${gpu} egl_gpu=${egl_gpu} max_parallel=${max_parallel}"

condition_name() {
    local granularity="$1"
    if [[ "${granularity}" == "dense" ]]; then
        printf 'dense\n'
    else
        printf '%s_r95\n' "${granularity}"
    fi
}

run_condition() {
    local granularity="$1"
    local condition
    local task_id
    condition="$(condition_name "${granularity}")"
    local -a common=(
        env
        "PYTHONPATH=${python_path}"
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
        "${conda_bin}" run -n cosmos3-policy python "${runner}"
        --mode closed_loop
        --granularity "${granularity}"
        --output-dir "${output_dir}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task "${episodes_per_task}"
        --seed "${seed}"
        --gpu "${gpu}"
        --egl-gpu "${egl_gpu}"
    )
    if [[ "${granularity}" != "dense" ]]; then
        common+=(--post-warmup-reuse-ratio 0.95)
    fi

    echo "[scale-queue] starting ${condition}"
    local episode_path="${output_dir}/${condition}/episode_results.jsonl"
    local completed_for_task
    local -a remaining_tasks=()
    for task_id in 0 1 2 3 4 5 6 7 8 9; do
        completed_for_task=0
        if [[ -f "${episode_path}" ]]; then
            completed_for_task="$(
                awk -v task_id="${task_id}" '
                    index($0, "\"task_id\": " task_id ",") { count += 1 }
                    END { print count + 0 }
                ' "${episode_path}"
            )"
        fi
        if (( completed_for_task >= episodes_per_task )); then
            echo "[scale-queue] skip complete ${condition} task${task_id}"
        else
            remaining_tasks+=("${task_id}")
        fi
    done
    if [[ "${#remaining_tasks[@]}" -eq 0 ]]; then
        if [[ -f "${output_dir}/${condition}/complete.json" ]]; then
            echo "[scale-queue] completed ${condition}"
            return
        fi
        # Recreate a missing marker if interruption followed the final append.
        remaining_tasks=(0)
    fi

    # Keep one model resident per worker. With two workers, use disjoint
    # round-robin task shards instead of reloading the model for every task.
    local -a shard_a=()
    local -a shard_b=()
    local remaining_index
    for ((remaining_index = 0; remaining_index < ${#remaining_tasks[@]}; remaining_index++)); do
        task_id="${remaining_tasks[remaining_index]}"
        if (( max_parallel == 1 || remaining_index % 2 == 0 )); then
            shard_a+=("${task_id}")
        else
            shard_b+=("${task_id}")
        fi
    done

    local -a pids=()
    local -a shard_tasks=()
    local shard_index shard_label pid batch_status
    for ((shard_index = 0; shard_index < max_parallel; shard_index++)); do
        if (( shard_index == 0 )); then
            shard_tasks=("${shard_a[@]}")
        else
            shard_tasks=("${shard_b[@]}")
        fi
        if [[ "${#shard_tasks[@]}" -eq 0 ]]; then
            continue
        fi
        shard_label="$(IFS=-; printf '%s' "${shard_tasks[*]}")"
        "${common[@]}" --assigned-task-indices "${shard_tasks[@]}" \
            >"${output_dir}/scheduler_${condition}_tasks_${shard_label}.log" 2>&1 &
        pids+=("$!")

        # Serialize only first-time manifest creation. Once it exists, the
        # second disjoint shard can safely load and run concurrently.
        if [[ ! -f "${output_dir}/${condition}/manifest.json" ]]; then
            while [[ ! -f "${output_dir}/${condition}/manifest.json" ]]; do
                if ! kill -0 "${pids[0]}" 2>/dev/null; then
                    wait "${pids[0]}"
                    return 1
                fi
                sleep 2
            done
        fi
    done

    batch_status=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            batch_status=1
        fi
    done
    if [[ "${batch_status}" -ne 0 ]]; then
        echo "[scale-queue] ${condition} worker failed" >&2
        return 1
    fi
    test -f "${output_dir}/${condition}/complete.json"
    echo "[scale-queue] completed ${condition}"
}

case "${worker_group}" in
    all)
        for granularity in dense linear_call tile element; do
            run_condition "${granularity}"
        done
        ;;
    lane_a)
        run_condition dense
        run_condition tile
        ;;
    lane_b)
        run_condition linear_call
        run_condition element
        ;;
    sparse)
        for granularity in linear_call tile element; do
            run_condition "${granularity}"
        done
        ;;
    dense|linear_call|tile|element)
        run_condition "${worker_group}"
        ;;
    *)
        echo "GROUP must be all, lane_a, lane_b, sparse, dense, linear_call, tile, or element" >&2
        exit 2
        ;;
esac
