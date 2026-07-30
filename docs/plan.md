# Qi Progressive Refactor Plan and Decisions

## Stable boundary

The public inference flow is:

```text
ObservationBundle -> WAMRequest -> WAMRunner
                                      |
                                      v
                                  WAMAdapter
                                      |
                                      v
                           PredictionArtifact[]
```

The boundary is synchronous in this change. `WAMExecutor` reserves the future
asynchronous control-plane shape without introducing thread/process scheduling
yet.

## Candidate rules

1. C1 defines model-independent contracts and validates them with a mock
   adapter.
2. C2 moves FastWAM construction, loading, preprocessing, inference dispatch,
   postprocessing, and resource settings behind the adapter.
3. C3 migrates repository callers to `qi.create_runner`, updates Hydra targets,
   and removes `qi.api` plus the single-file `qi.runtime`.
4. Each candidate must pass its correctness checks before the next candidate is
   evaluated.
5. A latency failure is rejected back to its parent. Later optimizations do not
   offset a regression introduced by a pure refactor.

## Correctness checks

- Capability/mode rejection occurs before adapter inference.
- Request, sequence, source, and model-profile provenance reach every artifact.
- Adapter exceptions propagate unchanged.
- Action artifacts are denormalized finite `float32 [T,D]`.
- Joint inference emits action and video artifacts; the baseline workload keeps
  9 video frames.
- Dry-run arguments and output file names remain stable.
- Repository callers do not use `inspect.signature()` for WAM capabilities.

## Deferred scope

This change does not redesign the RPC wire protocol, robot safety logic,
control/time layers, memory subsystem, or `local_process`. A future
`local_thread` executor will implement the reserved `WAMExecutor` protocol
without changing request, adapter, or artifact contracts.

## Evaluation outcome

C1 contract tests and C2 adapter tests pass. The real FastWAM vertical slice
also preserves outputs exactly: 20 action arrays match the pre-refactor run
elementwise and 20 encoded videos match byte-for-byte.

The cumulative C3 candidate is not promoted under the predeclared latency gate.
Its formal warm joint mean/P50/P99 are
1007.4/1001.7/1071.5ms (+1.74%/+3.02%/+0.28%), and its action sub-path values
are 338.5/333.3/388.7ms (+3.12%/+3.42%/+7.49%). The action timer is inside the
unchanged FastWAM model implementation, and one C3.2 outlier materially affects
the result, but the sample remains included. The implementation remains in the
working tree as an explicitly unpromoted candidate; no compensating
optimization was applied.
