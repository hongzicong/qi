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

## 2026-10-20 Qi v2 execution plan

Follow [architecture-v2.md](architecture-v2.md): contracts/runtime → model adapters
→ environment codecs → pinned reuse implementations → precision/execution → tests
and evidence. Run CPU lifecycle tests before GPU smoke tests. Record actual
validation separately from available interfaces; no automatic performance promotion.

### 2026-10-20 暂缓验证

继续代码修改；暂停所有新增实验/模型验证，等待当前实验结束。
阶段实现、未迁移能力和恢复后的检查项见 [implementation-v2.md](implementation-v2.md)。

### 2026-10-20 继续实施：会话和资源边界

代码阶段补齐队列容量、prepare/close 锁顺序、取消完成边界、会话缓存隔离、
FastWAM 文本编码器配置继承、Cosmos worker 清理与服务断线释放。
回归测试只写入文件，全部等待用户当前实验结束后执行；不据此更新验证或性能晋级状态。
具体行为和测试文件见 [implementation-v2.md](implementation-v2.md)。

### 2026-10-21 恢复验证

用户已明确授权验证。使用空闲物理 GPU 2/3，保留 GPU 0/1 上的服务。
执行顺序：v2 + contracts/adapter 回归 → wheel 及隔离安装 → Cosmos/FastWAM 本地资产单样本 BF16 集成。
失败先定位并修正，按影响范围复测。原生数值对齐、量化×复用质量和性能晋级分别记录，不把 smoke 当作验收。
原始日志先保存在 `/tmp/qi-validation-20261021/`，完成后归档。

### 2026-10-21 验证结果

105 个不同回归用例通过；10 个完整权重单样本组合通过；最终 wheel 的 1,381 个来源文件核验通过。
发现的 IPC、缓存路径、稀疏外部导入、动作编码、NCCL 清理和打包遗漏已修复。
完整证据与未完成验收项见 [验证报告](validation/2026-10-21/report.md)。
单样本 INT4 慢于 BF16，不做性能晋级；已有 GPU 0/1 服务保持运行，本轮 GPU 2/3 已释放。
