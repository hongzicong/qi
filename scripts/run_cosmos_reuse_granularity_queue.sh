#!/usr/bin/env bash
set -euo pipefail

workspace_dir="/mnt/others/qi"
output_dir="${1:-${workspace_dir}/evaluate_results/cosmos_reuse_granularity/20260818_l20x_poststep_reuse_formal_100}"
gpu="${2:-0}"
egl_gpu="${3:-${gpu}}"
worker_group="${4:-all}"
runner="${workspace_dir}/scripts/evaluate_cosmos_reuse_granularity.py"
python_path="${workspace_dir}/src:/mnt/others/model/cosmos-policy"
conda_bin="/opt/conda/bin/conda"
mkdir -p "${output_dir}"

run_condition() {
    local granularity="$1"
    local ratio="$2"
    local -a command=(
        env "PYTHONPATH=${python_path}"
        "${conda_bin}" run -n cosmos3-policy python "${runner}"
        --mode closed_loop
        --granularity "${granularity}"
        --output-dir "${output_dir}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task 10
        --gpu "${gpu}"
        --egl-gpu "${egl_gpu}"
    )
    if [[ "${granularity}" != "dense" ]]; then
        command+=(--post-warmup-reuse-ratio "${ratio}")
    fi
    "${command[@]}"
}

run_condition_sharded() {
    local granularity="$1"
    local ratio="$2"
    local run_gpu="${3:-${gpu}}"
    local run_egl_gpu="${4:-${egl_gpu}}"
    local condition
    if [[ "${granularity}" == "dense" ]]; then
        condition="dense"
    else
        condition="${granularity}_r$(python3 -c "print(int(round(float('${ratio}') * 100)))")"
    fi

    local -a common=(
        env "PYTHONPATH=${python_path}"
        "${conda_bin}" run -n cosmos3-policy python "${runner}"
        --mode closed_loop
        --granularity "${granularity}"
        --output-dir "${output_dir}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task 10
        --gpu "${run_gpu}"
        --egl-gpu "${run_egl_gpu}"
    )
    if [[ "${granularity}" != "dense" ]]; then
        common+=(--post-warmup-reuse-ratio "${ratio}")
    fi

    echo "[queue] starting ${condition}"
    "${common[@]}" --assigned-task-indices 0 1 \
        >"${output_dir}/scheduler_${condition}_tasks_0_1.log" 2>&1 &
    local -a pids=("$!")

    while [[ ! -f "${output_dir}/${condition}/manifest.json" ]]; do
        if ! kill -0 "${pids[0]}" 2>/dev/null; then
            wait "${pids[0]}"
            return 1
        fi
        sleep 2
    done

    local first second
    for first in 2 4 6 8; do
        second=$((first + 1))
        "${common[@]}" --assigned-task-indices "${first}" "${second}" \
            >"${output_dir}/scheduler_${condition}_tasks_${first}_${second}.log" 2>&1 &
        pids+=("$!")
    done

    local pid
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
    test -f "${output_dir}/${condition}/complete.json"
    echo "[queue] completed ${condition}"
}

run_condition_sharded_limited() {
    local granularity="$1"
    local ratio="$2"
    local run_gpu="$3"
    local run_egl_gpu="$4"
    local max_parallel_pairs="$5"
    local condition="${granularity}_r$(python3 -c "print(int(round(float('${ratio}') * 100)))")"
    local -a common=(
        env "PYTHONPATH=${python_path}"
        "${conda_bin}" run -n cosmos3-policy python "${runner}"
        --mode closed_loop
        --granularity "${granularity}"
        --output-dir "${output_dir}"
        --task-indices 0 1 2 3 4 5 6 7 8 9
        --episodes-per-task 10
        --gpu "${run_gpu}"
        --egl-gpu "${run_egl_gpu}"
        --post-warmup-reuse-ratio "${ratio}"
    )

    echo "[queue] resuming ${condition} with at most ${max_parallel_pairs} task pairs"
    local -a pids=()
    local first second pid
    local batch_status=0
    for first in 0 2 4 6 8; do
        second=$((first + 1))
        "${common[@]}" --assigned-task-indices "${first}" "${second}" \
            >"${output_dir}/scheduler_${condition}_tasks_${first}_${second}_recovery.log" 2>&1 &
        pids+=("$!")
        if [[ "${#pids[@]}" -eq "${max_parallel_pairs}" || "${first}" -eq 8 ]]; then
            batch_status=0
            for pid in "${pids[@]}"; do
                if ! wait "${pid}"; then
                    batch_status=1
                fi
            done
            if [[ "${batch_status}" -ne 0 ]]; then
                return 1
            fi
            pids=()
        fi
    done
    test -f "${output_dir}/${condition}/complete.json"
    echo "[queue] completed recovery for ${condition}"
}

run_aggressive_lane0() {
    run_condition_sharded tile 0.85 0 1
    run_condition_sharded element 0.85 0 1
    run_condition_sharded linear_call 0.85 0 1
    run_condition_sharded linear_call 0.9 0 1
    run_condition_sharded token 0.85 0 1
    run_condition_sharded element 0.95 0 1
}

run_aggressive_lane1() {
    run_condition_sharded tile 0.9 1 1
    run_condition_sharded tile 0.95 1 1
    run_condition_sharded element 0.9 1 1
    run_condition_sharded linear_call 0.95 1 1
    run_condition_sharded token 0.9 1 1
    run_condition_sharded token 0.95 1 1
}

if [[ "${worker_group}" == "tail" ]]; then
    for granularity in tile element; do
        run_condition "${granularity}" 0.5
        run_condition "${granularity}" 0.75
    done
elif [[ "${worker_group}" == "element" ]]; then
    run_condition element 0.5
    run_condition element 0.75
elif [[ "${worker_group}" == "token" ]]; then
    run_condition token 0.5
    run_condition token 0.75
elif [[ "${worker_group}" == "linear" ]]; then
    run_condition linear_call 0.5
    run_condition linear_call 0.75
elif [[ "${worker_group}" == "remaining_sharded" ]]; then
    while [[ ! -f "${output_dir}/linear_call_r75/complete.json" ]]; do
        sleep 10
    done
    for granularity in token tile element; do
        run_condition_sharded "${granularity}" 0.5
        run_condition_sharded "${granularity}" 0.75
    done
elif [[ "${worker_group}" == "aggressive_dual_sharded" ]]; then
    run_aggressive_lane0 &
    lane0_pid="$!"
    run_aggressive_lane1 &
    lane1_pid="$!"
    if wait "${lane0_pid}"; then
        lane0_status=0
    else
        lane0_status="$?"
    fi
    if wait "${lane1_pid}"; then
        lane1_status=0
    else
        lane1_status="$?"
    fi
    if [[ "${lane0_status}" -ne 0 || "${lane1_status}" -ne 0 ]]; then
        echo "aggressive lanes failed: gpu0=${lane0_status}, gpu1=${lane1_status}" >&2
        exit 1
    fi
elif [[ "${worker_group}" == "token95_recovery" ]]; then
    run_condition_sharded_limited token 0.95 "${gpu}" "${egl_gpu}" 3
elif [[ "${worker_group}" == "all" ]]; then
    run_condition dense 1.0
    for granularity in linear_call token tile element; do
        run_condition "${granularity}" 0.5
        run_condition "${granularity}" 0.75
    done
else
    echo "worker group must be 'all', 'tail', 'element', 'token', 'linear', 'remaining_sharded', 'aggressive_dual_sharded', or 'token95_recovery'" >&2
    exit 2
fi
