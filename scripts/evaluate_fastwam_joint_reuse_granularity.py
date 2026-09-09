#!/usr/bin/env python3
"""Evaluate FastWAM-Joint temporal activation reuse in LIBERO-10."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = WORKSPACE / "checkpoints/fastwam_libero_joint"
DEFAULT_CHECKPOINT = DEFAULT_MODEL_ROOT / "checkpoints/weights/step_040000.pt"
DEFAULT_DATASET_STATS = DEFAULT_MODEL_ROOT / "dataset_stats.json"
GRANULARITIES = ("linear_call", "token", "tile", "element")
FORMAL_RATIOS = (0.5, 0.75, 0.85, 0.9, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("action", "closed_loop"), required=True)
    parser.add_argument(
        "--granularity",
        choices=("dense", "all", *GRANULARITIES),
        required=True,
    )
    parser.add_argument("--post-warmup-reuse-ratio", type=float)
    parser.add_argument(
        "--sweep-ratios",
        type=float,
        nargs="+",
        default=list(FORMAL_RATIOS),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--egl-gpu", default=None)
    parser.add_argument("--task-indices", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--assigned-task-indices", type=int, nargs="+", default=None)
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=128)
    parser.add_argument("--num-denoising-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--dataset-stats", default=str(DEFAULT_DATASET_STATS))
    parser.add_argument(
        "--model-base-path",
        default="/mnt/yunhan/qi/checkpoints",
    )
    return parser.parse_args()


def condition_id(granularity: str, ratio: float | None) -> str:
    if granularity == "dense":
        return "dense"
    if ratio is None:
        raise ValueError("non-dense condition requires a ratio")
    return f"{granularity}_r{int(round(100 * ratio))}"


def validate_args(args: argparse.Namespace) -> None:
    if args.num_denoising_steps != 10:
        raise ValueError("the FastWAM-Joint formal protocol requires exactly 10 steps")
    if args.episodes_per_task <= 0:
        raise ValueError("--episodes-per-task must be positive")
    if len(set(args.task_indices)) != len(args.task_indices):
        raise ValueError("--task-indices must not contain duplicates")
    if args.granularity == "dense":
        if args.post_warmup_reuse_ratio is not None:
            raise ValueError("dense does not accept a reuse ratio")
    elif args.granularity == "all":
        if args.mode != "action":
            raise ValueError("--granularity all is only valid in action mode")
        for ratio in args.sweep_ratios:
            validate_ratio(ratio)
    else:
        if args.post_warmup_reuse_ratio is None:
            raise ValueError("non-dense condition requires --post-warmup-reuse-ratio")
        validate_ratio(args.post_warmup_reuse_ratio)


def validate_ratio(ratio: float) -> None:
    if not any(abs(float(ratio) - candidate) <= 1e-10 for candidate in FORMAL_RATIOS):
        raise ValueError(f"formal ratios are exactly {FORMAL_RATIOS}, got {ratio}")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(line)
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def capture_rng(torch_module) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch_module.get_rng_state().clone(),
    }
    if torch_module.cuda.is_available():
        state["cuda"] = [item.clone() for item in torch_module.cuda.get_rng_state_all()]
    return state


def restore_rng(torch_module, state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_module.set_rng_state(state["torch"])
    if "cuda" in state:
        torch_module.cuda.set_rng_state_all(state["cuda"])


def action_payload(artifacts, ArtifactModality) -> np.ndarray:
    payload = next(
        artifact.payload
        for artifact in artifacts
        if artifact.modality is ArtifactModality.ACTION
    )
    if hasattr(payload, "detach"):
        payload = payload.detach().cpu().numpy()
    value = np.asarray(payload, dtype=np.float32)
    if value.shape != (32, 7):
        raise RuntimeError(f"unexpected action shape: {value.shape}")
    if not bool(np.isfinite(value).all()):
        raise RuntimeError("action contains non-finite values")
    return value


def action_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    error = candidate[:, :6] - reference[:, :6]
    left = reference[:, :6].reshape(-1).astype(np.float64)
    right = candidate[:, :6].reshape(-1).astype(np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    cosine = float(np.dot(left, right) / denominator) if denominator else 1.0
    return {
        "continuous_mae": float(np.mean(np.abs(error))),
        "continuous_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "continuous_cosine": cosine,
        "gripper_sign_agreement": float(
            np.mean((reference[:, -1] >= 0.5) == (candidate[:, -1] >= 0.5))
        ),
    }


def setup_runtime(args: argparse.Namespace) -> dict[str, Any]:
    visible = [str(args.gpu)]
    egl_gpu = str(args.gpu if args.egl_gpu is None else args.egl_gpu)
    # OSMesa renders on CPU and must not make an otherwise reserved GPU visible
    # merely because the CLI retains an EGL-device argument.  Preserve the
    # second-device behavior only for actual EGL runs.
    requested_gl = os.environ.get("MUJOCO_GL", "egl").lower()
    if requested_gl == "egl" and egl_gpu not in visible:
        visible.append(egl_gpu)
    render_device = egl_gpu if requested_gl == "egl" else str(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # robosuite validates this variable even when OSMesa performs all rendering
    # on the CPU. Keep it within CUDA_VISIBLE_DEVICES in that mode; its value is
    # otherwise unused by the renderer.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = render_device
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", args.model_base_path)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(WORKSPACE / "tests/libero"))
    sys.path.insert(0, str(WORKSPACE))

    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    # eval_libero_single bootstraps the vendored LIBERO checkout and its
    # per-workspace config before importing libero.libero itself.
    import eval_libero_single as libero_eval
    from libero.libero import benchmark
    from qi import ArtifactModality, DeviceWorker, ResourceSpec, WAMRunner
    from qi.adapters.fastwam import build_fastwam_adapter
    from qi.analysis.cosmos_granularity_reuse import (
        DenseTraceGranularityController,
        GranularityReuseSpec,
    )
    from qi.analysis.fastwam_joint_granularity_reuse import (
        discover_fastwam_joint_linear_targets,
        fastwam_joint_target_manifest,
        validate_release_target_manifest,
    )
    from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from qi.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from qi.utils.pytorch_utils import set_global_seed
    return locals()


def build_config(args: argparse.Namespace, runtime: dict[str, Any]):
    with runtime["initialize_config_dir"](
        version_base="1.3",
        config_dir=str(WORKSPACE / "configs"),
    ):
        cfg = runtime["compose"](
            config_name="sim_libero",
            overrides=[
                "task=libero_joint_2cam224_1e-4",
                f"ckpt={Path(args.checkpoint).resolve()}",
                "model.redirect_common_files=false",
                "model.load_text_encoder=true",
                "EVALUATION.task_suite_name=libero_10",
                "EVALUATION.num_trials=1",
                "EVALUATION.save_rollout_videos=false",
                "EVALUATION.visualize_future_video=false",
                "EVALUATION.expert_cache=false",
                "EVALUATION.cuda_graph=false",
                "EVALUATION.torch_compile=false",
                "+EVALUATION.disable_tqdm=true",
                f"EVALUATION.num_inference_steps={args.num_denoising_steps}",
                f"seed={args.seed}",
                f"gpu_id={args.gpu}",
            ],
        )
    return cfg


def load_model(args: argparse.Namespace, runtime: dict[str, Any], cfg):
    runtime["set_global_seed"](args.seed, get_worker_init_fn=False)
    resource_spec = runtime["ResourceSpec"](
        device="cuda",
        dtype="bf16",
        cuda_graph=False,
        torch_compile=False,
    )
    adapter = runtime["build_fastwam_adapter"](
        resource_spec=resource_spec,
        ckpt=str(Path(args.checkpoint).resolve()),
        dataset_stats=str(Path(args.dataset_stats).resolve()),
        cfg=cfg,
        load_text_encoder=True,
    )
    runner = runtime["WAMRunner"](
        runtime["DeviceWorker"](adapter, resource_spec)
    )
    processor = runtime["instantiate"](cfg.data.train.processor).eval()
    stats = runtime["load_dataset_stats_from_json"](
        str(Path(args.dataset_stats).resolve())
    )
    processor.set_normalizer_from_stats(stats)
    targets = runtime["discover_fastwam_joint_linear_targets"](adapter.model)
    target_manifest = runtime["fastwam_joint_target_manifest"](
        adapter.model,
        targets,
    )
    runtime["validate_release_target_manifest"](target_manifest)
    return adapter, runner, processor, targets, target_manifest


def precache_prompts(adapter, task_descriptions: list[str], prompt_template: str) -> None:
    prompts = [prompt_template.format(task=description) for description in task_descriptions]
    missing = [
        prompt
        for prompt in prompts
        if prompt not in getattr(adapter.model, "_encode_prompt_cache", {})
    ]
    if not missing:
        return
    context, mask = adapter.model.encode_prompt(missing)
    cache = adapter.model._encode_prompt_cache
    for index, prompt in enumerate(missing):
        cache[prompt] = (context[index : index + 1].clone(), mask[index : index + 1].clone())


def reuse_tolerance(granularity: str) -> float:
    return 0.02 if granularity == "linear_call" else 0.005


class OracleRunner:
    def __init__(
        self,
        *,
        base_runner,
        controller,
        condition: str,
        query_path: Path,
        torch_module,
        ArtifactModality,
    ):
        self.base_runner = base_runner
        self.controller = controller
        self.condition = condition
        self.query_path = query_path
        self.torch = torch_module
        self.ArtifactModality = ArtifactModality
        self.context: dict[str, Any] = {}
        self.query_count = 0
        self.error_count = 0

    @property
    def capabilities(self):
        return self.base_runner.capabilities

    @property
    def model_profile(self):
        return self.base_runner.model_profile

    @property
    def resource_spec(self):
        return self.base_runner.resource_spec

    def set_context(self, **context) -> None:
        self.context = dict(context)
        self.query_count = 0
        self.error_count = 0

    def infer(self, request):
        query_index = self.query_count
        self.query_count += 1
        try:
            return self._infer(request, query_index)
        except Exception:
            self.error_count += 1
            if self.controller is not None:
                self.controller.end_query()
            raise

    def _infer(self, request, query_index: int):
        if self.controller is None:
            started = time.perf_counter()
            artifacts = self.base_runner.infer(request)
            self.torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            action_payload(artifacts, self.ArtifactModality)
            append_jsonl(
                self.query_path,
                {
                    **self.context,
                    "condition": self.condition,
                    "query_index": query_index,
                    "dense_probe_seconds": 0.0,
                    "replay_seconds": elapsed,
                    "continuous_mae": 0.0,
                    "continuous_rmse": 0.0,
                    "continuous_cosine": 1.0,
                    "gripper_sign_agreement": 1.0,
                    "allocation": None,
                    "plan": None,
                },
            )
            return artifacts

        rng = capture_rng(self.torch)
        self.controller.begin_trace()
        dense_started = time.perf_counter()
        dense_artifacts = self.base_runner.infer(request)
        self.torch.cuda.synchronize()
        dense_seconds = time.perf_counter() - dense_started
        plan = self.controller.finalize_trace()

        restore_rng(self.torch, rng)
        self.controller.begin_replay(plan)
        replay_started = time.perf_counter()
        replay_artifacts = self.base_runner.infer(request)
        self.torch.cuda.synchronize()
        replay_seconds = time.perf_counter() - replay_started
        allocation = self.controller.replay_summary()
        dense_action = action_payload(dense_artifacts, self.ArtifactModality)
        replay_action = action_payload(replay_artifacts, self.ArtifactModality)
        metrics = action_metrics(dense_action, replay_action)

        planned_ratio = plan.planned_logical_flops / plan.dense_logical_flops
        if abs(planned_ratio - allocation["actual_logical_compute_ratio"]) > 1e-10:
            raise RuntimeError("plan and replay FLOPs do not match")
        actual_reuse = allocation["actual_post_warmup_logical_reuse_ratio"]
        target_reuse = plan.spec.target_post_warmup_reuse_ratio
        tolerance = reuse_tolerance(plan.spec.granularity)
        if abs(actual_reuse - target_reuse) > tolerance:
            raise RuntimeError(
                f"actual reuse {actual_reuse:.6f} misses target "
                f"{target_reuse:.6f} beyond tolerance {tolerance:.6f}"
            )
        row = {
            **self.context,
            "condition": self.condition,
            "query_index": query_index,
            "dense_probe_seconds": dense_seconds,
            "replay_seconds": replay_seconds,
            **metrics,
            "allocation": allocation,
            "plan": {
                "target_post_warmup_reuse_ratio": target_reuse,
                "target_full_request_compute_ratio": (
                    plan.spec.target_full_request_compute_ratio
                ),
                "planned_compute_ratio": planned_ratio,
                "planned_physical_compute_ratio": (
                    plan.planned_physical_flops / plan.dense_logical_flops
                ),
                "dense_logical_flops": plan.dense_logical_flops,
                "planned_logical_flops": plan.planned_logical_flops,
                "planned_physical_flops": plan.planned_physical_flops,
                "target_groups": plan.target_groups,
                "target_modules": plan.target_modules,
            },
        }
        append_jsonl(self.query_path, row)
        self.controller.end_query()
        return replay_artifacts


def make_controller(args, runtime, targets, granularity: str, ratio: float):
    controller = runtime["DenseTraceGranularityController"](
        runtime["GranularityReuseSpec"](
            granularity=granularity,
            post_warmup_reuse_ratio=ratio,
            row_tile=args.row_tile,
            channel_tile=args.channel_tile,
            denoising_steps=args.num_denoising_steps,
        )
    )
    manifest = controller.install_targets(targets)
    if manifest["unique_linear_count"] != 480:
        raise RuntimeError(f"expected 480 target modules, got {manifest}")
    if manifest["target_shared_group_count"] != 360:
        raise RuntimeError(f"expected 360 target groups, got {manifest}")
    return controller


def make_task_suite(runtime):
    return runtime["benchmark"].get_benchmark_dict()["libero_10"]()


def official_states(runtime, task_suite, task_id: int) -> list[np.ndarray]:
    return [
        np.asarray(value)
        for value in runtime["libero_eval"]._get_task_init_states_compat(
            task_suite,
            task_id,
        )
    ]


def build_episode_manifest(
    runtime,
    task_suite,
    task_indices: list[int],
    episodes_per_task: int,
) -> tuple[dict[int, list[np.ndarray]], list[dict], str]:
    states_by_task = {}
    rows = []
    for task_id in task_indices:
        selected = official_states(runtime, task_suite, task_id)[:episodes_per_task]
        if len(selected) != episodes_per_task:
            raise RuntimeError(f"task {task_id} has too few official initial states")
        states_by_task[task_id] = selected
        for episode_index, state in enumerate(selected):
            rows.append(
                {
                    "task_id": task_id,
                    "episode_index": episode_index,
                    "initial_state_sha256": hashlib.sha256(
                        np.ascontiguousarray(state).tobytes()
                    ).hexdigest(),
                }
            )
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return states_by_task, rows, digest


def checkpoint_manifest(path: str) -> dict:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def model_manifest(args, runtime, target_manifest: dict) -> dict:
    torch_module = runtime["torch"]
    props = torch_module.cuda.get_device_properties(0)
    return {
        "checkpoint": checkpoint_manifest(args.checkpoint),
        "dataset_stats": str(Path(args.dataset_stats).resolve()),
        "seed": args.seed,
        "num_denoising_steps": args.num_denoising_steps,
        "action_horizon": 32,
        "num_video_frames": 9,
        "torch": torch_module.__version__,
        "torch_cuda": torch_module.version.cuda,
        "gpu": {
            "name": torch_module.cuda.get_device_name(0),
            "uuid": str(props.uuid),
            "total_memory_bytes": int(props.total_memory),
        },
        "mujoco_egl_device_id": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        "render_backend": os.environ.get("MUJOCO_GL", "egl"),
        "target_manifest": target_manifest,
    }


def predict_action(cfg, runtime, runner, processor, obs, task_description):
    return runtime["libero_eval"]._predict_action_chunk(
        obs=obs,
        task_description=task_description,
        model=runner,
        processor=processor,
        cfg=cfg,
        action_horizon=32,
        input_w=448,
        input_h=224,
        model_device="cuda",
    )[0]


def fixed_observation(args, runtime, cfg, task_suite):
    task = task_suite.get_task(0)
    states = official_states(runtime, task_suite, 0)
    env, description = runtime["libero_eval"].get_libero_env(
        task,
        runtime["libero_eval"].LIBERO_ENV_RESOLUTION,
        args.seed,
    )
    try:
        env.reset()
        obs = env.set_init_state(states[0])
        for _ in range(int(cfg.EVALUATION.num_steps_wait)):
            obs, _, _, _ = env.step(runtime["libero_eval"].get_libero_dummy_action())
        return obs, description
    finally:
        env.close()


def supported_flops(runtime, call) -> tuple[int, dict[str, int]]:
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with counter:
        call()
    runtime["torch"].cuda.synchronize()
    counts = {
        str(operation): int(value)
        for operation, value in counter.get_flop_counts().get("Global", {}).items()
    }
    return sum(counts.values()), dict(sorted(counts.items()))


def run_action_preflight(args, runtime) -> None:
    cfg = build_config(args, runtime)
    task_suite = make_task_suite(runtime)
    adapter, base_runner, processor, targets, target_manifest = load_model(
        args, runtime, cfg
    )
    obs, description = fixed_observation(args, runtime, cfg, task_suite)
    precache_prompts(adapter, [description], runtime["DEFAULT_PROMPT"])

    # Warm model and libraries before measuring supported arithmetic.
    predict_action(cfg, runtime, base_runner, processor, obs, description)
    total_flops, operation_flops = supported_flops(
        runtime,
        lambda: predict_action(
            cfg, runtime, base_runner, processor, obs, description
        ),
    )
    candidates = [
        ("dense", None),
        *[
            (granularity, float(ratio))
            for granularity in GRANULARITIES
            for ratio in args.sweep_ratios
        ],
    ]
    summaries = []
    try:
        for granularity, ratio in candidates:
            condition = condition_id(granularity, ratio)
            condition_dir = args.output_dir / condition
            condition_dir.mkdir(parents=True, exist_ok=True)
            query_path = condition_dir / "preflight_query_metrics.jsonl"
            if query_path.exists():
                query_path.unlink()
            controller = None
            if granularity != "dense":
                controller = make_controller(
                    args, runtime, targets, granularity, float(ratio)
                )
            oracle = OracleRunner(
                base_runner=base_runner,
                controller=controller,
                condition=condition,
                query_path=query_path,
                torch_module=runtime["torch"],
                ArtifactModality=runtime["ArtifactModality"],
            )
            runtime["torch"].cuda.reset_peak_memory_stats()
            oracle.set_context(
                attempt_id=f"preflight:{condition}",
                task_id=0,
                episode_index=0,
                episode_key="task0:episode0",
            )
            action = predict_action(
                cfg, runtime, oracle, processor, obs, description
            )
            if action.shape != (32, 7) or not np.isfinite(action).all():
                raise RuntimeError(f"invalid preflight action for {condition}")
            rows = read_jsonl(query_path)
            if len(rows) != 1:
                raise RuntimeError(f"expected one preflight query for {condition}")
            summaries.append(
                {
                    "condition": condition,
                    "granularity": granularity,
                    "ratio": ratio,
                    "peak_memory_bytes": int(
                        runtime["torch"].cuda.max_memory_allocated()
                    ),
                    **{
                        key: rows[0][key]
                        for key in (
                            "continuous_mae",
                            "continuous_rmse",
                            "continuous_cosine",
                            "gripper_sign_agreement",
                            "allocation",
                            "plan",
                        )
                    },
                }
            )
            if controller is not None:
                controller.restore()
            runtime["torch"].cuda.empty_cache()
            print(f"preflight complete: {condition}", flush=True)
    finally:
        base_runner.close()

    payload = {
        "schema_version": 1,
        "protocol": {
            "suite": "libero_10",
            "num_denoising_steps": args.num_denoising_steps,
            "step_zero_dense": True,
            "ratios": list(args.sweep_ratios),
            "row_tile": args.row_tile,
            "channel_tile": args.channel_tile,
        },
        "model": model_manifest(args, runtime, target_manifest),
        "supported_total_flops": total_flops,
        "operation_flops": operation_flops,
        "conditions": summaries,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "preflight_summary.json", payload)
    write_json_atomic(
        args.output_dir / "flops_reference.json",
        {
            "supported_total_flops": total_flops,
            "operation_flops": operation_flops,
        },
    )


def episode_key(task_id: int, episode_index: int) -> str:
    return f"task{task_id}:episode{episode_index}"


def create_or_validate_manifest(path: Path, manifest: dict) -> None:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            keys = (
                "condition",
                "episode_manifest_sha256",
                "granularity",
                "post_warmup_reuse_ratio",
            )
            mismatches = {
                key: (existing.get(key), manifest.get(key))
                for key in keys
                if existing.get(key) != manifest.get(key)
            }
            if mismatches:
                raise RuntimeError(f"resume manifest mismatch: {mismatches}")
        else:
            write_json_atomic(path, manifest)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_closed_loop(args, runtime) -> None:
    if args.granularity == "all":
        raise ValueError("closed_loop requires one condition")
    ratio = args.post_warmup_reuse_ratio
    condition = condition_id(args.granularity, ratio)
    condition_dir = args.output_dir / condition
    condition_dir.mkdir(parents=True, exist_ok=True)
    query_path = condition_dir / "query_metrics.jsonl"
    episode_path = condition_dir / "episode_results.jsonl"
    manifest_path = condition_dir / "manifest.json"
    complete_path = condition_dir / "complete.json"

    assigned = (
        list(args.task_indices)
        if args.assigned_task_indices is None
        else list(args.assigned_task_indices)
    )
    if not set(assigned).issubset(args.task_indices):
        raise ValueError("assigned tasks must be a subset of task indices")
    cfg = build_config(args, runtime)
    task_suite = make_task_suite(runtime)
    states_by_task, episode_manifest, episode_hash = build_episode_manifest(
        runtime,
        task_suite,
        list(args.task_indices),
        args.episodes_per_task,
    )
    descriptions = [task_suite.get_task(task_id).language for task_id in assigned]
    adapter, base_runner, processor, targets, target_manifest = load_model(
        args, runtime, cfg
    )
    precache_prompts(adapter, descriptions, runtime["DEFAULT_PROMPT"])
    controller = None
    if args.granularity != "dense":
        controller = make_controller(
            args,
            runtime,
            targets,
            args.granularity,
            float(ratio),
        )
    oracle = OracleRunner(
        base_runner=base_runner,
        controller=controller,
        condition=condition,
        query_path=query_path,
        torch_module=runtime["torch"],
        ArtifactModality=runtime["ArtifactModality"],
    )
    manifest = {
        "schema_version": 1,
        "condition": condition,
        "granularity": args.granularity,
        "post_warmup_reuse_ratio": ratio,
        "budget": {
            "post_warmup_reuse_ratio": 0.0 if ratio is None else float(ratio),
            "post_warmup_refresh_ratio": 1.0 if ratio is None else 1.0 - float(ratio),
            "full_request_target_compute_ratio": (
                1.0
                if ratio is None
                else (1.0 + 9.0 * (1.0 - float(ratio))) / 10.0
            ),
        },
        "protocol": {
            "suite": "libero_10",
            "task_indices": list(args.task_indices),
            "episodes_per_task": args.episodes_per_task,
            "num_denoising_steps": args.num_denoising_steps,
            "step_zero_dense": True,
            "row_tile": args.row_tile,
            "channel_tile": args.channel_tile,
            "replan_steps": int(cfg.EVALUATION.replan_steps),
            "num_steps_wait": int(cfg.EVALUATION.num_steps_wait),
            "expert_cache": False,
            "cuda_graph": False,
            "torch_compile": False,
            "skip_intermediate_camera_observations": False,
            "disable_tqdm": True,
        },
        "model": model_manifest(args, runtime, target_manifest),
        "episode_manifest": episode_manifest,
        "episode_manifest_sha256": episode_hash,
        "oracle_only": args.granularity != "dense",
        "measured_sparse_kernel_speedup": False,
    }
    create_or_validate_manifest(manifest_path, manifest)

    assigned_keys = {
        episode_key(task_id, episode_index)
        for task_id in assigned
        for episode_index in range(args.episodes_per_task)
    }
    try:
        while True:
            latest = {
                row["episode_key"]: row for row in read_jsonl(episode_path)
            }
            if assigned_keys.issubset(latest):
                break
            claimed_any = False
            for task_id in assigned:
                task_keys = {
                    episode_key(task_id, episode_index)
                    for episode_index in range(args.episodes_per_task)
                }
                latest = {
                    row["episode_key"]: row for row in read_jsonl(episode_path)
                }
                if task_keys.issubset(latest):
                    continue
                task = task_suite.get_task(task_id)
                env, description = runtime["libero_eval"].get_libero_env(
                    task,
                    runtime["libero_eval"].LIBERO_ENV_RESOLUTION,
                    args.seed,
                )
                try:
                    for episode_index, initial_state in enumerate(
                        states_by_task[task_id]
                    ):
                        key = episode_key(task_id, episode_index)
                        episode_lock_path = condition_dir / f".{key}.lock"
                        with episode_lock_path.open(
                            "a+", encoding="utf-8"
                        ) as episode_lock:
                            try:
                                fcntl.flock(
                                    episode_lock.fileno(),
                                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                                )
                            except BlockingIOError:
                                continue
                            latest = {
                                row["episode_key"]: row
                                for row in read_jsonl(episode_path)
                            }
                            if key in latest:
                                fcntl.flock(
                                    episode_lock.fileno(), fcntl.LOCK_UN
                                )
                                continue
                            claimed_any = True
                            attempt_id = f"{condition}:{key}:{uuid.uuid4().hex}"
                            oracle.set_context(
                                attempt_id=attempt_id,
                                task_id=task_id,
                                task_description=description,
                                episode_index=episode_index,
                                episode_key=key,
                            )
                            started = time.perf_counter()
                            chunk_timings: list[float] = []
                            (
                                success,
                                _images,
                                _future,
                                _psnr,
                                steps_executed,
                            ) = runtime["libero_eval"].run_single_episode(
                                env=env,
                                initial_state=initial_state,
                                task_description=description,
                                model=oracle,
                                processor=processor,
                                cfg=cfg,
                                episode_idx=episode_index,
                                action_horizon=32,
                                input_w=448,
                                input_h=224,
                                model_device="cuda",
                                chunk_timings=chunk_timings,
                            )
                            if oracle.error_count:
                                raise RuntimeError(
                                    "oracle raised "
                                    f"{oracle.error_count} errors during {key}"
                                )
                            row = {
                                "condition": condition,
                                "attempt_id": attempt_id,
                                "task_id": task_id,
                                "task_description": description,
                                "episode_index": episode_index,
                                "episode_key": key,
                                "success": bool(success),
                                "steps": int(steps_executed),
                                "query_count": oracle.query_count,
                                "duration_seconds": time.perf_counter() - started,
                            }
                            append_jsonl(episode_path, row)
                            print(
                                f"{condition} {key}: success={bool(success)} "
                                f"steps={steps_executed} "
                                f"queries={oracle.query_count}",
                                flush=True,
                            )
                            fcntl.flock(episode_lock.fileno(), fcntl.LOCK_UN)
                finally:
                    env.close()
            if not claimed_any:
                time.sleep(0.25)
    finally:
        if controller is not None:
            controller.restore()
        base_runner.close()

    rows = read_jsonl(episode_path)
    latest = {row["episode_key"]: row for row in rows}
    expected = len(args.task_indices) * args.episodes_per_task
    if len(latest) == expected:
        write_json_atomic(
            complete_path,
            {
                "condition": condition,
                "episode_manifest_sha256": episode_hash,
                "episodes": expected,
                "successes": int(sum(bool(row["success"]) for row in latest.values())),
                "success_rate": float(
                    np.mean([bool(row["success"]) for row in latest.values()])
                ),
                "completed_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
            },
        )
    elif args.assigned_task_indices is None:
        raise RuntimeError(f"condition has {len(latest)}/{expected} episodes")
    else:
        print(
            f"partial worker finished {condition}: {len(latest)}/{expected}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    runtime = setup_runtime(args)
    if args.mode == "action":
        run_action_preflight(args, runtime)
    else:
        run_closed_loop(args, runtime)


if __name__ == "__main__":
    main()
