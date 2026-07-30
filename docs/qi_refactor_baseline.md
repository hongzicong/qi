# Qi Refactor Latency Baseline

This document freezes the latency evidence used to evaluate the WAM contract
and execution-layer refactor. Candidate changes must not be compared across
different GPUs, model settings, or timing rules.

## Task contract

- Baseline commit: `1dc09d407d367e55806ccf07527eb5eadd7c2641`
- Python: 3.11.15 (Conda environment `qi`)
- PyTorch: 2.10.0+cu130
- GPU: physical GPU 1, NVIDIA L20X,
  UUID `GPU-eb578344-3e80-3edf-7e29-39b4e57e6fb2`
- GPU admission rule: `utilization.gpu < 5%` immediately before a run
- Precision: BF16
- Workload: 10 denoising steps, 20 sequential chunks
- Disabled features: fixed-step expert cache, CUDA Graph, `torch.compile`
- Checkpoint: `checkpoints/step_008140.pt`
- Dataset statistics: `checkpoints/dataset_stats.json`
- Seed: 42 for chunk 0, incremented by one for every following chunk

The model/component load time and chunk 0 are cold-start observations only.
The promotion gate uses chunks 1 through 19. `joint` is the outer
`model.infer()` wall time. `action` is the action-only sub-path timed inside the
same joint invocation.

## Reproduction command

Run from the repository root. The command pins logical `cuda:0` to physical
GPU 1 and forbids model downloads:

```bash
CUDA_VISIBLE_DEVICES=1 \
DIFFSYNTH_MODEL_BASE_PATH=/mnt/others/qi/checkpoints \
DIFFSYNTH_SKIP_DOWNLOAD=true \
conda run -n qi python tests/test_dry_run.py \
  --ckpt /mnt/others/qi/checkpoints/step_008140.pt \
  --dataset-stats /mnt/others/qi/checkpoints/dataset_stats.json \
  --cam-high /mnt/others/qi/tests/data/cam_high.png \
  --cam-left-wrist /mnt/others/qi/tests/data/cam_left_wrist.png \
  --cam-right-wrist /mnt/others/qi/tests/data/cam_right_wrist.png \
  --state-json /mnt/others/qi/tests/data/state.json \
  --prompt "Pick and place the numbered blocks 9, 1, 5, 11, and 4 to the lower area in order." \
  --output-dir /tmp/qi_baseline_runN \
  --num-inference-steps 10 \
  --num-chunks 20 \
  --no-cuda-graph \
  --per-chunk-timing \
  --seed 42
```

Before each run:

```bash
nvidia-smi \
  --query-gpu=index,name,uuid,utilization.gpu,memory.total,memory.used \
  --format=csv,noheader
```

## Timing statistics

Percentiles use NumPy's default linear interpolation. Per-run warm statistics
are computed over 19 samples. Because the planning run did not retain its raw
samples, the formal baseline is the arithmetic mean of the three per-run
statistics (not a synthetic pooled sample).

| Run | Component load | Chunk 0 | Warm joint mean | P50 | P99 | Warm action mean | P50 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (planning measurement) | 67.11s | 11.846s | 940.7ms | 938.0ms | 963.9ms | 312.3ms | 313.0ms | 321.9ms |
| 2 | 68.24s | 11.669s | 987.1ms | 984.0ms | 1022.5ms | 328.8ms | 326.0ms | 350.6ms |
| 3 | 65.87s | 11.497s | 1042.8ms | 995.0ms | 1219.6ms | 343.7ms | 328.0ms | 412.4ms |
| Formal baseline | 67.07s mean | cold-start only | 990.2ms | 972.3ms | 1068.6ms | 328.3ms | 322.3ms | 361.6ms |

The planning measurement's individual samples were not retained; its summary
is preserved verbatim above instead of reconstructing data. Runs 2 and 3 retain
their complete log and raw samples below.

## Raw samples

Times are milliseconds and exclude chunk 0.

### Run 2

- Joint: `[1012, 981, 970, 986, 1009, 959, 966, 970, 972, 984, 975, 982, 972, 984, 1000, 990, 1000, 1023, 1020]`
- Action: `[343, 322, 323, 332, 352, 317, 320, 321, 325, 323, 328, 328, 326, 323, 344, 317, 332, 337, 334]`
- Raw log: `/tmp/qi_baseline_run2.log`

### Run 3

- Joint: `[970, 978, 984, 993, 1007, 984, 995, 996, 1072, 1155, 1230, 1114, 1148, 965, 980, 970, 977, 1172, 1123]`
- Action: `[324, 322, 328, 337, 358, 327, 326, 323, 324, 382, 416, 336, 394, 320, 330, 324, 327, 396, 337]`
- Raw log: `/tmp/qi_baseline_run3.log`

## Candidate promotion gate

For every candidate, run this workload three times without stacking a rejected
candidate. Relative to the formal baseline:

- warm mean and P50 regression must be no more than 3%;
- warm P99 regression must be no more than 5%;
- the same limits apply independently to joint and action timings;
- action output must remain finite `float32 [T,D]`, and joint output must
  contain 9 frames for this configuration.
