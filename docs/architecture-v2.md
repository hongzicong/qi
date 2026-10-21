# Qi WAM runtime v2

Qi separates model mathematics, device capabilities, precision, execution,
reuse, and environment semantics. NVIDIA dispatch uses CUDA capability, never
the board name reported by NVML. The current H200 target is `sm90`.

## Contract and implementation sequence

1. Define typed specifications and plugin protocols; implement a serial worker,
   sessions, prepare admission, cancellation, reset and output ownership.
2. Connect the existing FastWAM numerical implementation, then isolated Cosmos
   Edge/Nano workers. Preserve checkpoint normalization and action semantics.
3. Provide environment codecs and independent observation/action transports.
4. Migrate pinned Sparse-WAM algorithms with provenance and explicit constraints.
5. Integrate precision providers and execution preparation. FP4 is a contract,
   not an H200 implementation. Unimplemented combinations fail before loading.
6. Validate contracts on CPU, kernels on SM90, then checkpoint inference and
   paired quality/performance runs when sufficient device memory is available.

`Engine.load` allocates model resources. `prepare` admits concrete request
shapes/options and warms them before inference. One worker owns all pipeline
operations. `submit` snapshots mutable inputs. Sessions own generations; reset
invalidates queued/running results before they can reach an action sink.
Cancellation never interrupts launched GPU work. Results own their storage.
Closing sessions and engines is idempotent. `ExecutionSpec.max_pending_requests`
(default 16) bounds requests being copied, queued or executed. Capacity is
reserved before snapshotting inputs. Overflow raises `QueueFull`; completion,
queued cancellation and failed admission release capacity. Cancelling running
work retains its slot until the worker finishes. Consuming a completed handle is
not required to release a slot.

Preparation and engine shutdown share a maintenance lock, while worker futures
are awaited outside the session-state lock. New sessions cannot open during
preparation. Failed preparation revokes all previous request admissions because
partially modified pipeline resources may no longer match them. Sampler options
use complete, canonical finite-value keys; mutable tensor options belong in the
explicit noise field, subject to model support.

FastWAM and Cosmos retain only the active session's instruction cache. Switching
sessions invalidates it; resetting an inactive session does not evict another
session's cache. Cosmos additionally invalidates on prompt or input signature
changes. Preparation clears calibration/warmup caches on success and failure.
The policy service closes its session on disconnect, so a new connection must
prepare before inference.

Reuse masks/velocities belong to one action chunk. Instruction caches must key
prompt, layout, weights and precision. Precision is fixed for an engine.
Capabilities distinguish implemented paths from paths with hardware validation;
registration alone is not evidence of supported execution.

## Validation and promotion

Contract tests cover input ownership, serial execution, session isolation,
reset/cancel races, failures, close, shape admission and action semantics.
Hardware tests cover the CUDA/NVML name discrepancy, unsupported targets and
FP4 rejection. Quantized GEMMs compare against quantized mathematical
references. Full model validation requires the same weights, observations and
noise as the pinned reference. Sparse validation includes positions, selection,
CFG ordering and per-chunk invalidation.

Performance promotion requires paired measurements, 30 warmups, 200 samples,
three fresh processes, p50/p95/p99, peak memory, software/device metadata and
quality evidence. No speed or quality improvement is claimed by interface tests.
Existing research logs and candidate results remain historical evidence.
