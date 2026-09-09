#!/usr/bin/env bash
set -euo pipefail

workspace=/mnt/others/qi
python_bin=/mnt/conda-store/envs/cosmos3-nano-server/bin/python
env_lib=/mnt/conda-store/envs/cosmos3-nano-server/lib
data_root=/mnt/others/datasets/Cosmos3-DROID-offline-500
output_dir=${1:-${workspace}/evaluate_results/cosmos3_nano_droid_offline_reuse}
smoke_dir=${output_dir}_smoke

export PATH="/mnt/conda-store/envs/cosmos3-nano-server/bin:${PATH}"
export LD_LIBRARY_PATH="${env_lib}"
export PYTHONPATH="/mnt/others/cosmos-framework:${workspace}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME=/mnt/others/model/huggingface

"${python_bin}" "${workspace}/scripts/prepare_cosmos3_droid_offline_subset.py" \
  --root "${data_root}" --stage all

"${python_bin}" "${workspace}/scripts/evaluate_cosmos3_nano_droid_reuse_offline.py" \
  --data-root "${data_root}" --output-dir "${smoke_dir}" --gpu 0 \
  --max-samples 1 --measure-flops --force

"${python_bin}" "${workspace}/scripts/summarize_cosmos3_nano_droid_reuse_offline.py" \
  --output-dir "${smoke_dir}" --expected-samples 1 \
  --report "${smoke_dir}/smoke_results.md"

"${python_bin}" "${workspace}/scripts/evaluate_cosmos3_nano_droid_reuse_offline.py" \
  --data-root "${data_root}" --output-dir "${output_dir}" --gpu 0 \
  --max-samples 1 --measure-flops --flops-only

"${python_bin}" "${workspace}/scripts/evaluate_cosmos3_nano_droid_reuse_offline.py" \
  --data-root "${data_root}" --output-dir "${output_dir}" --gpu 0 \
  --shard-index 0 --shard-count 2 --max-samples 500 \
  >"${output_dir}/worker_00.log" 2>&1 &
pid0=$!

"${python_bin}" "${workspace}/scripts/evaluate_cosmos3_nano_droid_reuse_offline.py" \
  --data-root "${data_root}" --output-dir "${output_dir}" --gpu 1 \
  --shard-index 1 --shard-count 2 --max-samples 500 \
  >"${output_dir}/worker_01.log" 2>&1 &
pid1=$!

status=0
wait "${pid0}" || status=$?
wait "${pid1}" || status=$?
if [[ "${status}" -ne 0 ]]; then
  tail -n 80 "${output_dir}/worker_00.log" || true
  tail -n 80 "${output_dir}/worker_01.log" || true
  exit "${status}"
fi

"${python_bin}" "${workspace}/scripts/summarize_cosmos3_nano_droid_reuse_offline.py" \
  --output-dir "${output_dir}" --expected-samples 500 \
  --report "${workspace}/cosmos3_nano_droid_offline_reuse_results.md"
