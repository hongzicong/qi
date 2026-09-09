#!/usr/bin/env python3
"""Evaluate dense-trace temporal activation reuse at matched Linear FLOPs."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
COSMOS_ROOT = Path("/mnt/others/model/cosmos-policy")
DEFAULT_MODEL_DIR = Path("/mnt/others/model/Cosmos-Policy-LIBERO-Predict2-2B")
DEFAULT_DATA_DIR = Path(
    "/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen"
)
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
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--full-request-compute-ratio", type=float)
    budget.add_argument("--post-warmup-reuse-ratio", type=float)
    parser.add_argument(
        "--sweep-ratios",
        type=float,
        nargs="+",
        default=list(FORMAL_RATIOS),
        help="Post-warmup reuse ratios used by --granularity all action preflight.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument(
        "--egl-gpu",
        default=None,
        help="Physical GPU used by MuJoCo EGL; defaults to --gpu.",
    )
    parser.add_argument("--task-indices", type=int, nargs="+", default=list(range(10)))
    parser.add_argument(
        "--assigned-task-indices",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Internal resumable-worker assignment. The manifest and completion "
            "target still use --task-indices; this worker only executes this "
            "non-overlapping subset."
        ),
    )
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--split", choices=("calibration", "test"), default="test")
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=128)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_MODEL_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
    )
    parser.add_argument(
        "--dataset-stats",
        default=str(DEFAULT_MODEL_DIR / "libero_dataset_statistics.json"),
    )
    parser.add_argument(
        "--t5-embeddings",
        default=str(DEFAULT_MODEL_DIR / "libero_t5_embeddings.pkl"),
    )
    parser.add_argument(
        "--tokenizer-path",
        default=str(DEFAULT_MODEL_DIR / "tokenizer/tokenizer.pth"),
    )
    parser.add_argument(
        "--model-config",
        default="cosmos_predict2_2b_480p_libero__inference_only",
    )
    parser.add_argument("--config-file", default="cosmos_policy/config/config.py")
    parser.add_argument(
        "--initial-states-path",
        default="DEFAULT",
        help="Official DEFAULT states or a Cosmos-Policy metadata JSON.",
    )
    return parser.parse_args()


def condition_id(granularity: str, ratio: float, budget_mode: str) -> str:
    if granularity == "dense":
        return "dense"
    prefix = "r" if budget_mode == "post_warmup_reuse" else "c"
    return f"{granularity}_{prefix}{int(round(100 * ratio))}"


def selected_budget(args) -> tuple[str, float]:
    if args.post_warmup_reuse_ratio is not None:
        return "post_warmup_reuse", float(args.post_warmup_reuse_ratio)
    if args.full_request_compute_ratio is not None:
        return "full_request_compute", float(args.full_request_compute_ratio)
    raise ValueError(
        "non-dense experiments require --post-warmup-reuse-ratio or "
        "--full-request-compute-ratio"
    )


def reuse_target_tolerance(granularity: str) -> float:
    """Return the allowed nominal-ratio error from indivisible reuse units."""

    return 0.02 if granularity == "linear_call" else 0.005


def validate_formal_ratio(ratio: float) -> None:
    if not any(abs(float(ratio) - candidate) <= 1e-10 for candidate in FORMAL_RATIOS):
        values = ", ".join(str(value) for value in FORMAL_RATIOS)
        raise ValueError(f"formal post-warmup reuse ratios are exactly: {values}")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def action_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError(
            f"action shape mismatch: dense={reference.shape}, candidate={candidate.shape}"
        )
    continuous_reference = reference[:, :6]
    continuous_candidate = candidate[:, :6]
    error = continuous_candidate - continuous_reference
    left = continuous_reference.reshape(-1).astype(np.float64)
    right = continuous_candidate.reshape(-1).astype(np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    cosine = float(np.dot(left, right) / denominator) if denominator else 1.0
    dense_gripper = np.where(reference[:, -1] >= 0.0, 1.0, -1.0)
    sparse_gripper = np.where(candidate[:, -1] >= 0.0, 1.0, -1.0)
    return {
        "continuous_mae": float(np.mean(np.abs(error))),
        "continuous_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "continuous_cosine": cosine,
        "gripper_sign_agreement": float(np.mean(dense_gripper == sparse_gripper)),
    }


def capture_rng(torch_module) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch_module.get_rng_state().clone(),
    }
    if torch_module.cuda.is_available():
        state["cuda"] = [value.clone() for value in torch_module.cuda.get_rng_state_all()]
    return state


def restore_rng(torch_module, state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_module.set_rng_state(state["torch"])
    if "cuda" in state:
        torch_module.cuda.set_rng_state_all(state["cuda"])


def build_eval_config(args, PolicyEvalConfig):
    return PolicyEvalConfig(
        suite="libero",
        model_family="cosmos",
        config=args.model_config,
        ckpt_path=args.checkpoint,
        config_file=args.config_file,
        use_wrist_image=True,
        use_proprio=True,
        flip_images=True,
        use_variance_scale=False,
        use_jpeg_compression=True,
        ar_future_prediction=False,
        ar_value_prediction=False,
        ar_qvalue_prediction=False,
        unnormalize_actions=True,
        normalize_proprio=True,
        dataset_stats_path=args.dataset_stats,
        t5_text_embeddings_path=args.t5_embeddings,
        trained_with_image_aug=True,
        chunk_size=args.chunk_size,
        num_open_loop_steps=args.chunk_size,
        deterministic=True,
        deterministic_reset=False,
        randomize_seed=False,
        num_denoising_steps_action=args.num_denoising_steps,
        num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
        num_queries_best_of_n=1,
        use_parallel_inference=False,
        task_suite_name="libero_10",
        num_trials_per_task=args.episodes_per_task,
        initial_states_path=args.initial_states_path,
        seed=args.seed,
        save_rollout_videos=False,
        data_collection=False,
        use_wandb=False,
    )


class OracleActionRunner:
    def __init__(
        self,
        *,
        condition: str,
        original_get_action,
        controller,
        query_path: Path,
        torch_module,
    ):
        self.condition = condition
        self.original_get_action = original_get_action
        self.controller = controller
        self.query_path = query_path
        self.torch = torch_module
        self.context: dict = {}
        self.query_count = 0
        self.error_count = 0

    def set_context(self, **context) -> None:
        self.context = dict(context)
        self.query_count = 0
        self.error_count = 0

    def __call__(self, *call_args, **call_kwargs):
        try:
            return self._run(*call_args, **call_kwargs)
        except Exception:
            self.error_count += 1
            raise

    def _run(self, *call_args, **call_kwargs):
        query_index = self.query_count
        self.query_count += 1
        started = time.perf_counter()
        if self.controller is None:
            result = self.original_get_action(*call_args, **call_kwargs)
            elapsed = time.perf_counter() - started
            row = {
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
            }
            append_jsonl(self.query_path, row)
            return result

        rng = capture_rng(self.torch)
        self.controller.begin_trace()
        dense_started = time.perf_counter()
        dense_result = self.original_get_action(*call_args, **call_kwargs)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        dense_seconds = time.perf_counter() - dense_started
        plan = self.controller.finalize_trace()

        restore_rng(self.torch, rng)
        self.controller.begin_replay(plan)
        replay_started = time.perf_counter()
        replay_result = self.original_get_action(*call_args, **call_kwargs)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        replay_seconds = time.perf_counter() - replay_started
        allocation = self.controller.replay_summary()
        dense_actions = np.asarray(dense_result["actions"], dtype=np.float32)
        replay_actions = np.asarray(replay_result["actions"], dtype=np.float32)
        metrics = action_metrics(dense_actions, replay_actions)

        actual = float(allocation["actual_logical_compute_ratio"])
        planned = float(plan.planned_compute_ratio)
        if abs(actual - planned) > 1e-10:
            raise RuntimeError(
                f"replay/plan FLOPs mismatch: actual={actual}, planned={planned}"
            )
        target_compute = float(plan.spec.target_full_request_compute_ratio)
        target_reuse = float(plan.spec.target_post_warmup_reuse_ratio)
        if plan.spec.budget_mode == "post_warmup_reuse":
            actual_reuse = float(
                allocation["actual_post_warmup_logical_reuse_ratio"]
            )
            tolerance = reuse_target_tolerance(plan.spec.granularity)
            if abs(actual_reuse - target_reuse) > tolerance:
                raise RuntimeError(
                    f"actual post-warmup reuse {actual_reuse:.6f} "
                    f"misses target {target_reuse:.6f} beyond "
                    f"{tolerance:.6f} quantization tolerance"
                )
        elif abs(actual - target_compute) > 0.005:
            raise RuntimeError(
                f"actual compute ratio {actual:.6f} misses target "
                f"{target_compute:.6f}"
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
                "budget_mode": plan.spec.budget_mode,
                "target_post_warmup_reuse_ratio": target_reuse,
                "target_post_warmup_refresh_ratio": (
                    plan.spec.target_post_warmup_refresh_ratio
                ),
                "target_full_request_compute_ratio": target_compute,
                "planned_compute_ratio": planned,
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
        return replay_result


def setup_runtime(args):
    visible_gpus = [str(args.gpu)]
    if args.egl_gpu is not None and str(args.egl_gpu) not in visible_gpus:
        visible_gpus.append(str(args.egl_gpu))
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible_gpus)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault(
        "MUJOCO_EGL_DEVICE_ID",
        str(args.gpu if args.egl_gpu is None else args.egl_gpu),
    )
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.tokenizer_path)
    os.environ["DETERMINISTIC"] = "True"
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    sys.path.insert(0, str(COSMOS_ROOT))

    import torch
    from libero.libero import benchmark

    import cosmos_policy.experiments.robot.libero.run_libero_eval as official
    from cosmos_policy.experiments.ffn_sparsity.libero_data import (
        iter_libero_profile_samples,
    )
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        get_model,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )
    from cosmos_policy.utils.utils import set_seed_everywhere
    from qi.analysis.cosmos_granularity_reuse import (
        DenseTraceGranularityController,
        GranularityReuseSpec,
    )

    return {
        "torch": torch,
        "benchmark": benchmark,
        "official": official,
        "iter_samples": iter_libero_profile_samples,
        "get_action": get_action,
        "get_model": get_model,
        "init_t5": init_t5_text_embeddings_cache,
        "load_stats": load_dataset_stats,
        "set_seed": set_seed_everywhere,
        "Controller": DenseTraceGranularityController,
        "Spec": GranularityReuseSpec,
    }


def load_model_and_data(args, runtime):
    cfg = build_eval_config(args, runtime["official"].PolicyEvalConfig)
    runtime["official"].validate_config(cfg)
    runtime["set_seed"](args.seed)
    runtime["init_t5"](args.t5_embeddings)
    dataset_stats = runtime["load_stats"](args.dataset_stats)
    model, cosmos_config = runtime["get_model"](cfg)
    if args.chunk_size != cosmos_config.dataloader_train.dataset.chunk_size:
        raise RuntimeError("train/eval chunk size mismatch")
    return cfg, model, dataset_stats


def make_controller(
    args,
    runtime,
    granularity: str,
    ratio: float,
    budget_mode: str,
    model,
):
    budget_args = (
        {"post_warmup_reuse_ratio": ratio}
        if budget_mode == "post_warmup_reuse"
        else {"total_compute_ratio": ratio}
    )
    controller = runtime["Controller"](
        runtime["Spec"](
            granularity=granularity,
            row_tile=args.row_tile,
            channel_tile=args.channel_tile,
            denoising_steps=args.num_denoising_steps,
            **budget_args,
        )
    )
    manifest = controller.install(model)
    if manifest["unique_linear_count"] != 224:
        raise RuntimeError(
            f"expected 224 target Linear modules, got {manifest['unique_linear_count']}"
        )
    if manifest["target_shared_group_count"] != 168:
        raise RuntimeError(
            "expected 168 shared activation groups, got "
            f"{manifest['target_shared_group_count']}"
        )
    return controller, manifest


def model_manifest(runtime, args, module_manifest: dict | None) -> dict:
    torch = runtime["torch"]
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset_stats": str(Path(args.dataset_stats).resolve()),
        "t5_embeddings": str(Path(args.t5_embeddings).resolve()),
        "seed": args.seed,
        "num_denoising_steps": args.num_denoising_steps,
        "chunk_size": args.chunk_size,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": None,
        "mujoco_egl_device_id": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        "target_manifest": module_manifest,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        payload["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "uuid": str(props.uuid),
            "total_memory_bytes": int(props.total_memory),
        }
    return payload


def call_profile_action(args, runtime, cfg, model, dataset_stats, sample):
    return runtime["get_action"](
        cfg,
        model,
        dataset_stats,
        sample.obs,
        sample.task_name,
        seed=args.seed,
        randomize_seed=False,
        num_denoising_steps_action=args.num_denoising_steps,
        generate_future_state_and_value_in_parallel=False,
    )


def run_action_preflight(args, runtime) -> None:
    cfg, model, dataset_stats = load_model_and_data(args, runtime)
    samples = list(
        runtime["iter_samples"](
            args.data_dir,
            split=args.split,
            seed=args.seed,
            episodes_per_task=5,
            progress_fractions=(0.5,),
            chunk_size=args.chunk_size,
            max_tasks=max(args.task_indices) + 1,
            max_samples=args.max_samples,
            task_indices=tuple(args.task_indices),
        )
    )
    if not samples:
        raise RuntimeError("no preflight samples")
    if args.granularity == "dense":
        budget_mode, selected_ratio = "full_request_compute", 1.0
    elif args.granularity == "all":
        budget_mode, selected_ratio = "post_warmup_reuse", None
    else:
        budget_mode, selected_ratio = selected_budget(args)
    candidates = (
        [("dense", 1.0, "full_request_compute")]
        if args.granularity == "dense"
        else (
            [("dense", 1.0, "full_request_compute")]
            + [
                (name, ratio, budget_mode)
                for name in GRANULARITIES
                for ratio in args.sweep_ratios
            ]
            if args.granularity == "all"
            else [(args.granularity, selected_ratio, budget_mode)]
        )
    )
    summaries = []
    for granularity, ratio, candidate_budget_mode in candidates:
        condition = condition_id(granularity, ratio, candidate_budget_mode)
        condition_dir = args.output_dir / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        query_path = condition_dir / "query_metrics.jsonl"
        if query_path.exists():
            query_path.unlink()
        controller = None
        manifest = None
        if granularity != "dense":
            controller, manifest = make_controller(
                args,
                runtime,
                granularity,
                ratio,
                candidate_budget_mode,
                model,
            )
        runner = OracleActionRunner(
            condition=condition,
            original_get_action=runtime["get_action"],
            controller=controller,
            query_path=query_path,
            torch_module=runtime["torch"],
        )
        try:
            for sample_index, sample in enumerate(samples):
                runner.set_context(
                    attempt_id=f"preflight:{condition}:{sample.sample_id}",
                    task_id=sample.task_id,
                    task_description=sample.task_name,
                    episode_index=sample.episode_index,
                    sample_id=sample.sample_id,
                )
                result = runner(
                    cfg,
                    model,
                    dataset_stats,
                    sample.obs,
                    sample.task_name,
                    seed=args.seed,
                    randomize_seed=False,
                    num_denoising_steps_action=args.num_denoising_steps,
                    generate_future_state_and_value_in_parallel=False,
                )
                if np.asarray(result["actions"]).shape != (args.chunk_size, 7):
                    raise RuntimeError("unexpected action shape")
                print(
                    f"preflight {condition} {sample_index + 1}/{len(samples)}",
                    flush=True,
                )
        finally:
            if controller is not None:
                controller.restore()
        rows = read_jsonl(query_path)
        summaries.append(
            {
                "condition": condition,
                "query_count": len(rows),
                "continuous_mae_mean": float(
                    np.mean([row["continuous_mae"] for row in rows])
                ),
                "actual_compute_ratio_mean": (
                    None
                    if granularity == "dense"
                    else float(
                        np.mean(
                            [
                                row["allocation"]["actual_logical_compute_ratio"]
                                for row in rows
                            ]
                        )
                    )
                ),
                "target_manifest": manifest,
                "budget_mode": candidate_budget_mode,
                "nominal_ratio": ratio,
            }
        )
    payload = {
        "mode": "action_preflight",
        "args": vars(args),
        "model": model_manifest(runtime, args, None),
        "sample_ids": [sample.sample_id for sample in samples],
        "conditions": summaries,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "preflight_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def episode_key(task_id: int, episode_index: int) -> str:
    return f"task{task_id}:episode{episode_index}"


def run_closed_loop(args, runtime) -> None:
    if args.granularity == "all":
        raise ValueError("--granularity all is only valid for action preflight")
    granularity = args.granularity
    if granularity == "dense":
        budget_mode, ratio = "full_request_compute", 1.0
    else:
        budget_mode, ratio = selected_budget(args)
    condition = condition_id(granularity, ratio, budget_mode)
    condition_dir = args.output_dir / condition
    condition_dir.mkdir(parents=True, exist_ok=True)
    assigned_tasks = (
        tuple(args.task_indices)
        if args.assigned_task_indices is None
        else tuple(args.assigned_task_indices)
    )
    unknown_tasks = sorted(set(assigned_tasks) - set(args.task_indices))
    if unknown_tasks:
        raise ValueError(
            f"assigned tasks must be a subset of --task-indices: {unknown_tasks}"
        )
    if len(set(assigned_tasks)) != len(assigned_tasks):
        raise ValueError("--assigned-task-indices must not contain duplicates")
    lock_name = ".run.lock"
    if args.assigned_task_indices is not None:
        shard = "-".join(str(task_id) for task_id in sorted(assigned_tasks))
        lock_name = f".run.tasks-{shard}.lock"
    condition_lock = (condition_dir / lock_name).open("a+", encoding="utf-8")
    fcntl.flock(condition_lock.fileno(), fcntl.LOCK_EX)
    query_path = condition_dir / "query_metrics.jsonl"
    episode_path = condition_dir / "episode_results.jsonl"
    manifest_path = condition_dir / "manifest.json"
    complete_path = condition_dir / "complete.json"

    cfg, model, dataset_stats = load_model_and_data(args, runtime)
    controller = None
    target_manifest = None
    if granularity != "dense":
        controller, target_manifest = make_controller(
            args, runtime, granularity, ratio, budget_mode, model
        )
    runner = OracleActionRunner(
        condition=condition,
        original_get_action=runtime["get_action"],
        controller=controller,
        query_path=query_path,
        torch_module=runtime["torch"],
    )
    official = runtime["official"]
    original_official_get_action = official.get_action
    official.get_action = runner
    log_path = condition_dir / "run.log"
    completed_rows = read_jsonl(episode_path)
    completed = {
        episode_key(int(row["task_id"]), int(row["episode_index"]))
        for row in completed_rows
    }

    task_suite = runtime["benchmark"].get_benchmark_dict()["libero_10"]()
    resize_size = official.get_image_resize_size(cfg.model_family)
    states_by_task = {}
    episode_manifest = []
    with log_path.open("a", encoding="utf-8") as log_file:
        for task_id in args.task_indices:
            states, _all_states = official.load_initial_states(
                cfg, task_suite, task_id, log_file
            )
            selected = [np.asarray(value) for value in states[: args.episodes_per_task]]
            if len(selected) != args.episodes_per_task:
                raise RuntimeError(f"task {task_id} has too few initial states")
            states_by_task[int(task_id)] = selected
            for index, state in enumerate(selected):
                episode_manifest.append(
                    {
                        "task_id": int(task_id),
                        "episode_index": index,
                        "initial_state_sha256": hashlib.sha256(
                            np.ascontiguousarray(state).tobytes()
                        ).hexdigest(),
                    }
                )
    episode_hash = hashlib.sha256(
        json.dumps(episode_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 2,
        "condition": condition,
        "granularity": granularity,
        "budget": {
            "mode": budget_mode,
            "nominal_ratio": ratio,
            "post_warmup_reuse_ratio": (
                0.0
                if granularity == "dense"
                else controller.spec.target_post_warmup_reuse_ratio
            ),
            "post_warmup_refresh_ratio": (
                1.0
                if granularity == "dense"
                else controller.spec.target_post_warmup_refresh_ratio
            ),
            "full_request_target_compute_ratio": (
                1.0
                if granularity == "dense"
                else controller.spec.target_full_request_compute_ratio
            ),
        },
        "args": vars(args),
        "model": model_manifest(runtime, args, target_manifest),
        "episode_manifest": episode_manifest,
        "episode_manifest_sha256": episode_hash,
        "oracle_only": granularity != "dense",
        "measured_sparse_kernel_speedup": False,
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["episode_manifest_sha256"] != episode_hash:
            raise RuntimeError("resume manifest does not match requested episodes")
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            for task_id in assigned_tasks:
                task = task_suite.get_task(task_id)
                env, task_description = official.get_libero_env(
                    task, cfg.model_family, resolution=cfg.env_img_res
                )
                try:
                    for episode_index, initial_state in enumerate(
                        states_by_task[int(task_id)]
                    ):
                        key = episode_key(task_id, episode_index)
                        if key in completed:
                            print(f"skip completed {condition} {key}", flush=True)
                            continue
                        attempt_id = f"{condition}:{key}:{uuid.uuid4().hex}"
                        runner.set_context(
                            attempt_id=attempt_id,
                            task_id=int(task_id),
                            task_description=task_description,
                            episode_index=episode_index,
                            episode_key=key,
                        )
                        started = time.perf_counter()
                        with contextlib.redirect_stdout(
                            log_file
                        ), contextlib.redirect_stderr(log_file):
                            (
                                success,
                                _replay_images,
                                _replay_wrist_images,
                                _future_predictions,
                                _collected,
                            ) = official.run_episode(
                                cfg,
                                env,
                                task_description,
                                model,
                                planning_model=None,
                                dataset_stats=dataset_stats,
                                worker_pool=None,
                                resize_size=resize_size,
                                initial_state=initial_state,
                                log_file=log_file,
                                ffn_controller=None,
                            )
                        if runner.error_count:
                            raise RuntimeError(
                                f"oracle runner raised {runner.error_count} "
                                f"errors during {key}; refusing to record it "
                                "as a task failure"
                            )
                        duration = time.perf_counter() - started
                        row = {
                            "condition": condition,
                            "attempt_id": attempt_id,
                            "task_id": int(task_id),
                            "task_description": task_description,
                            "episode_index": episode_index,
                            "episode_key": key,
                            "success": bool(success),
                            "query_count": runner.query_count,
                            "duration_seconds": duration,
                        }
                        append_jsonl(episode_path, row)
                        completed.add(key)
                        print(
                            f"{condition} {key}: success={bool(success)} "
                            f"queries={runner.query_count} duration={duration:.1f}s",
                            flush=True,
                        )
                finally:
                    env.close()
    finally:
        official.get_action = original_official_get_action
        if controller is not None:
            controller.restore()

    rows = read_jsonl(episode_path)
    expected = len(args.task_indices) * args.episodes_per_task
    unique = {
        episode_key(int(row["task_id"]), int(row["episode_index"])) for row in rows
    }
    if len(unique) != expected:
        if args.assigned_task_indices is not None:
            print(
                f"partial worker finished {condition}: "
                f"condition has {len(unique)}/{expected} completed episodes",
                flush=True,
            )
            return
        raise RuntimeError(f"condition has {len(unique)}/{expected} completed episodes")
    latest = {}
    for row in rows:
        latest[row["episode_key"]] = row
    payload = {
        "condition": condition,
        "episode_manifest_sha256": episode_hash,
        "episodes": expected,
        "successes": int(sum(bool(row["success"]) for row in latest.values())),
        "success_rate": float(np.mean([bool(row["success"]) for row in latest.values()])),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    complete_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.num_denoising_steps != 5:
        raise ValueError("the matched-budget experiment requires exactly five steps")
    if args.granularity == "dense":
        if (
            args.post_warmup_reuse_ratio is not None
            or args.full_request_compute_ratio is not None
        ):
            raise ValueError("dense does not accept a reuse/compute ratio")
    elif args.granularity == "all":
        if args.mode != "action":
            raise ValueError("--granularity all is only valid in action mode")
        if args.full_request_compute_ratio is not None:
            raise ValueError("--granularity all uses post-warmup reuse ratios")
        if not args.sweep_ratios:
            raise ValueError("--sweep-ratios must not be empty")
        for ratio in args.sweep_ratios:
            validate_formal_ratio(float(ratio))
    else:
        _budget_mode, ratio = selected_budget(args)
        validate_formal_ratio(ratio)
    if args.episodes_per_task <= 0 or args.max_samples <= 0:
        raise ValueError("sample counts must be positive")
    runtime = setup_runtime(args)
    if args.mode == "action":
        run_action_preflight(args, runtime)
    else:
        run_closed_loop(args, runtime)


if __name__ == "__main__":
    main()
