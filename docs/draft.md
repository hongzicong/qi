# Qi Refactor Working Log

This file is the append-only engineering log for the progressive WAM refactor.
Final decisions are summarized in `docs/plan.md`; reproducible latency evidence
lives in `docs/qi_refactor_baseline.md`.

## 2026-07-30

- Confirmed baseline commit
  `1dc09d407d367e55806ccf07527eb5eadd7c2641`.
- Confirmed Conda `qi`: Python 3.11.15, PyTorch 2.10.0+cu130.
- Pinned physical GPU 1, NVIDIA L20X,
  `GPU-eb578344-3e80-3edf-7e29-39b4e57e6fb2`.
- GitNexus impact analysis classified the public loader, FastWAM factories,
  dry-run, deployment policy, quantizer, LIBERO evaluator, and RoboTwin policy
  edits as LOW risk. Hydra `_target_` strings require separate static checks.
- Candidate order is contract, execution/adapter, callers, then legacy removal.
- Completed baseline run 2: load 68.24s, cold chunk 11.669s, warm joint
  987.1/984.0/1022.5ms mean/P50/P99, warm action
  328.8/326.0/350.6ms.
- Completed baseline run 3: load 65.87s, cold chunk 11.497s, warm joint
  1042.8/995.0/1219.6ms, warm action 343.7/328.0/412.4ms. The tail
  variance is retained rather than discarded.

## Candidate log

| Candidate | Parent | Scope | Correctness | Latency | Decision / reason |
| --- | --- | --- | --- | --- | --- |
| C0 | — | Commit baseline | Existing dry-run | Formal warm joint 990.2/972.3/1068.6ms; action 328.3/322.3/361.6ms | Reference |
| C1 | C0 | Contracts, mock adapter, synchronous runner | 7 contract tests pass | No GPU path change | Accepted for correctness |
| C2 | C1 | Registry, worker lifecycle, FastWAM adapter/factories | 2 adapter tests pass; real-model smoke emits finite `float32 [32,14]` action and 9-frame video | Measured cumulatively with C3 | Correctness accepted |
| C3 | C2 | Public API, CLI/deployment/evaluator/quantizer migration, legacy removal | All 20 same-seed actions exactly equal to C0 run 2; all 20 videos byte-identical | Formal joint 1007.4/1001.7/1071.5ms; action 338.5/333.3/388.7ms | Rejected for promotion: joint P50 +3.02%; action mean/P50/P99 +3.12%/+3.42%/+7.49% |

## C3 correctness and latency evidence

- Hydra composes `qi.adapters.fastwam.create_fastwam`.
- The 1-step/1-chunk real-model smoke loaded components in 72.22s and
  completed cold joint inference in 11.311s.
- Smoke action: finite `float32 [32,14]`.
- Smoke video: 9 frames at 8 FPS.
- Against pre-refactor `/tmp/qi_baseline_run2`, all 20 action arrays are
  elementwise and byte-for-byte equal (`max_abs_diff=0.0`), and all 20 MP4
  files are byte-for-byte equal.
- Every latency run was admitted with physical GPU 1 utilization at 0%.
- Raw logs:
  `/tmp/qi_candidate_c3_run1.log`,
  `/tmp/qi_candidate_c3_run2.log`,
  `/tmp/qi_candidate_c3_run3.log`.

| Run | Component load | Cold chunk | Warm joint mean/P50/P99 | Warm action mean/P50/P99 |
| --- | ---: | ---: | ---: | ---: |
| C3.1 | 69.30s | 11.517s | 955.6/951.0/986.6ms | 317.3/316.0/331.4ms |
| C3.2 | 70.24s | 13.233s | 1018.3/1012.0/1140.5ms | 347.6/337.0/469.7ms |
| C3.3 | 68.21s | 11.786s | 1048.4/1042.0/1087.5ms | 350.7/347.0/365.0ms |
| Formal C3 | 69.25s mean | cold-start only | 1007.4/1001.7/1071.5ms | 338.5/333.3/388.7ms |

Warm raw samples in milliseconds:

- C3.1 joint:
  `[951, 985, 987, 982, 946, 955, 961, 961, 942, 944, 973, 958, 943, 936, 945, 942, 942, 946, 957]`
- C3.1 action:
  `[316, 333, 320, 322, 314, 317, 319, 321, 316, 313, 324, 319, 312, 311, 313, 315, 313, 314, 316]`
- C3.2 joint:
  `[1163, 1038, 999, 1000, 999, 997, 997, 1025, 1014, 999, 1012, 1012, 1002, 1025, 1000, 1027, 1028, 1012, 995]`
- C3.2 action:
  `[492, 368, 334, 334, 334, 333, 331, 346, 343, 331, 340, 345, 334, 344, 332, 345, 349, 337, 333]`
- C3.3 joint:
  `[1052, 1037, 1050, 1041, 1036, 1040, 1048, 1055, 1058, 1038, 1038, 1036, 1042, 1039, 1067, 1092, 1066, 1041, 1044]`
- C3.3 action:
  `[354, 345, 344, 345, 346, 352, 347, 355, 360, 347, 348, 345, 346, 344, 359, 365, 365, 345, 351]`

The C3 worktree is retained as an unpromoted implementation candidate so the
requested vertical slice can be reviewed. No later optimization candidate was
stacked on top of this failed measurement.

## 2026-10-20 Qi v2 implementation contract

Implement the agreed model/device/precision/execution/reuse/environment interfaces,
with SM90 capability-based dispatch and explicit session ownership. See
[architecture-v2.md](architecture-v2.md) for the executable sequence and validation
criteria. Preserve all existing research evidence. FP4 remains interface-only;
unsupported combinations must reject before inference. Hardware validation is
conditional on available memory; do not interrupt other GPU workloads.

### 2026-10-20 实施期间约束更新

用户明确要求当前实验结束前只修改代码，不再启动验证。当前代码候选与已有证据边界
记录在 [implementation-v2.md](implementation-v2.md)。后续修改未复测，不作性能晋级。
