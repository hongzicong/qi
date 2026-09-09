"""Streaming FFN hot/cold-neuron statistics and oracle interventions."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


LayerKey = tuple[str, int]

DYNAMIC_METHODS = frozenset({"random", "weight_norm", "activation", "contribution"})
COLD_SELECTION_METHODS = frozenset({
    "random_cold",
    "tail_same_score",
    "residual_marginal",
    "residual_greedy_batched",
})
_ERROR_HISTOGRAM_EDGES = np.concatenate(
    (np.asarray([0.0]), np.geomspace(1e-7, 1e2, 2048), np.asarray([np.inf]))
)
_COVERAGE_HISTOGRAM_EDGES = np.linspace(0.0, 1.0, 1002)


def _validate_ratios(ratios: Sequence[float]) -> tuple[float, ...]:
    values = tuple(sorted({float(value) for value in ratios}))
    if not values or values[0] <= 0.0 or values[-1] > 1.0:
        raise ValueError(f"ratios must be in (0, 1], got {values}")
    return values


def ratio_key(ratio: float) -> str:
    return f"p{int(round(float(ratio) * 100)):03d}"


def lorenz_curve(values: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    if data.size == 0:
        raise ValueError("Lorenz curve requires at least one value.")
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Lorenz values must be finite and non-negative.")
    ordered = np.sort(data)
    total = float(ordered.sum())
    cumulative = np.concatenate(([0.0], np.cumsum(ordered, dtype=np.float64)))
    if total > 0.0:
        cumulative /= total
    else:
        cumulative[:] = np.linspace(0.0, 1.0, data.size + 1)
    population = np.linspace(0.0, 1.0, data.size + 1)
    return population, cumulative


def gini_coefficient(values: np.ndarray | torch.Tensor) -> float:
    population, cumulative = lorenz_curve(values)
    area = float(np.trapz(cumulative, population))
    return max(0.0, min(1.0, 1.0 - 2.0 * area))


def jaccard_index(left: Sequence[int] | set[int], right: Sequence[int] | set[int]) -> float:
    left_set = set(int(value) for value in left)
    right_set = set(int(value) for value in right)
    union = left_set | right_set
    if not union:
        return 1.0
    return len(left_set & right_set) / len(union)


def binarize_gripper(values: np.ndarray | torch.Tensor) -> np.ndarray:
    """Binarize denormalized LIBERO gripper values from their [0, 1] range."""

    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values) >= 0.5


def _topk_count_update(target: torch.Tensor, indices: torch.Tensor) -> None:
    flat = indices.reshape(-1)
    target.scatter_add_(0, flat, torch.ones_like(flat, dtype=target.dtype))


def _gate_weighted_column_norm(
    weight: torch.Tensor,
    gate: torch.Tensor,
    sequence_length: int,
) -> torch.Tensor:
    """Return the gated output-vector norm for every FFN neuron."""

    gate = gate.detach().to(dtype=torch.float32)
    weight_sq = weight.detach().to(dtype=torch.float32).square()
    if gate.ndim == 4 and gate.shape[2] == 1:
        gate = gate.squeeze(2)
    if gate.ndim == 3 and gate.shape[0] == 1:
        gate = gate[0]
    elif gate.ndim == 2 and gate.shape[0] == 1:
        gate = gate[0]
    if gate.ndim == 1:
        return torch.sqrt(torch.mv(weight_sq.transpose(0, 1), gate.square()).clamp_min_(0.0))
    if gate.ndim != 2:
        raise ValueError(f"Unsupported gate shape {tuple(gate.shape)}")
    if gate.shape[0] == 1:
        return torch.sqrt(torch.mv(weight_sq.transpose(0, 1), gate[0].square()).clamp_min_(0.0))
    if gate.shape[0] != sequence_length:
        raise ValueError(
            f"Gate sequence length {gate.shape[0]} does not match activation length {sequence_length}."
        )
    result = torch.matmul(gate.square(), weight_sq)
    return torch.sqrt(result.clamp_min_(0.0))


def _gate_matrix(gate: torch.Tensor, sequence_length: int) -> torch.Tensor:
    """Return the FFN residual gate as [sequence, hidden] in float32."""

    value = gate.detach().to(dtype=torch.float32)
    if value.ndim == 4 and value.shape[2] == 1:
        value = value.squeeze(2)
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    elif value.ndim == 2 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 1:
        return value.unsqueeze(0).expand(sequence_length, -1)
    if value.ndim != 2:
        raise ValueError(f"Unsupported gate shape {tuple(value.shape)}")
    if value.shape[0] == 1:
        return value.expand(sequence_length, -1)
    if value.shape[0] != sequence_length:
        raise ValueError(
            f"Gate sequence length {value.shape[0]} does not match activation length {sequence_length}."
        )
    return value


def _stable_dynamic_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def _selection_order(
    method: str,
    *,
    absolute_activation: torch.Tensor,
    contribution: torch.Tensor,
    static_order: torch.Tensor | None,
    seed: int,
) -> torch.Tensor:
    """Build a per-token full neuron ordering for a dynamic oracle method."""

    if method not in DYNAMIC_METHODS:
        raise ValueError(f"Unsupported dynamic method {method!r}")
    token_count, width = absolute_activation.shape
    if method == "activation":
        return torch.argsort(absolute_activation, dim=-1, descending=True)
    if method == "contribution":
        return torch.argsort(contribution, dim=-1, descending=True)
    if method == "weight_norm":
        if static_order is None:
            raise ValueError("weight_norm requires a static per-layer ordering")
        return static_order.to(
            device=absolute_activation.device, dtype=torch.long
        ).view(1, -1).expand(token_count, -1)
    generator = torch.Generator(device=absolute_activation.device).manual_seed(
        int(seed)
    )
    random_scores = torch.rand(
        (token_count, width), device=absolute_activation.device, generator=generator
    )
    return torch.argsort(random_scores, dim=-1)


def _mask_from_order(order: torch.Tensor, count: int) -> torch.Tensor:
    mask = torch.zeros_like(order, dtype=torch.bool)
    mask.scatter_(1, order[:, :count], True)
    return mask


def _mask_jaccard(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    intersection = (left & right).sum(dim=-1).float()
    union = (left | right).sum(dim=-1).float().clamp_min_(1.0)
    return intersection / union


def _histogram_quantile(counts: np.ndarray, edges: np.ndarray, quantile: float) -> float:
    total = int(np.asarray(counts).sum())
    if total <= 0:
        return float("nan")
    target = max(1, math.ceil(float(quantile) * total))
    index = int(np.searchsorted(np.cumsum(counts), target, side="left"))
    upper = float(edges[min(index + 1, len(edges) - 1)])
    if np.isfinite(upper):
        return upper
    return float(edges[-2])


@dataclass
class _LayerStats:
    width: int
    device: torch.device
    activation_frequency: dict[str, torch.Tensor] = field(default_factory=dict)
    contribution_frequency: dict[str, torch.Tensor] = field(default_factory=dict)
    contribution_mass: torch.Tensor | None = None
    event_count: int = 0
    call_count: int = 0

    def __post_init__(self) -> None:
        self.contribution_mass = torch.zeros(self.width, device=self.device, dtype=torch.float32)


class FFNHotnessObserver:
    """Collect layer-local activation and contribution statistics in one pass."""

    def __init__(self, ratios: Sequence[float] = (0.1, 0.2, 0.3, 0.4)) -> None:
        self.ratios = _validate_ratios(ratios)
        self._layers: dict[LayerKey, _LayerStats] = {}
        self._query_meta: dict[str, Any] | None = None
        self._query_mass: dict[LayerKey, torch.Tensor] = {}
        self._query_action_union: dict[tuple[int, str], torch.Tensor] = {}
        self._query_chunk_ratios: dict[str, float] = {}
        self._query_video_union: dict[str, torch.Tensor] = {}
        self._query_records: list[dict[str, Any]] = []
        self._task_mass: dict[tuple[str, LayerKey], torch.Tensor] = {}
        self._step_mass: dict[tuple[int, LayerKey], torch.Tensor] = {}
        self._action_step = -1

    def begin_query(self, **metadata: Any) -> None:
        if self._query_meta is not None:
            raise RuntimeError("Previous query was not ended.")
        self._query_meta = dict(metadata)
        self._query_mass = {}
        self._query_action_union = {}
        self._query_chunk_ratios = {}
        self._query_video_union = {}
        self._action_step = -1

    def end_query(self) -> None:
        if self._query_meta is None:
            raise RuntimeError("No active query.")
        rankings: dict[str, dict[str, list[int]]] = {}
        for (expert_name, layer_idx), mass in sorted(self._query_mass.items()):
            layer_name = f"{expert_name}.{layer_idx:02d}"
            rankings[layer_name] = {}
            order = torch.argsort(mass, descending=True)
            width = int(mass.numel())
            for ratio in self.ratios:
                count = max(1, math.ceil(width * ratio))
                rankings[layer_name][ratio_key(ratio)] = order[:count].to(
                    device="cpu", dtype=torch.int16
                )

        union_ratios: dict[str, dict[str, float]] = {}
        for (step_idx, key), mask in sorted(self._query_action_union.items()):
            step_name = f"step_{step_idx:02d}"
            union_ratios.setdefault(step_name, {})[key] = float(mask.float().mean().item())
        full_action_union: dict[str, float] = {}
        for key in (ratio_key(value) for value in self.ratios):
            masks = [
                mask
                for (step_idx, current_key), mask in self._query_action_union.items()
                if current_key == key
            ]
            if masks:
                full_action_union[key] = float(
                    torch.stack(masks, dim=0).any(dim=0).float().mean().item()
                )
        video_prefill_union = {
            key: float(mask.float().mean().item())
            for key, mask in sorted(self._query_video_union.items())
        }
        self._query_records.append(
            {
                "metadata": self._query_meta,
                "contribution_rankings": rankings,
                "chunk_union_ratio": self._query_chunk_ratios,
                "action_step_union_ratio": union_ratios,
                "action_full_inference_union_ratio": full_action_union,
                "video_prefill_union_ratio": video_prefill_union,
            }
        )
        self._query_meta = None
        self._query_mass = {}
        self._query_action_union = {}
        self._query_chunk_ratios = {}
        self._query_video_union = {}

    @torch.inference_mode()
    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input
        if self._query_meta is None:
            raise RuntimeError("begin_query() must be called before inference.")
        if expert_name == "action" and layer_idx == 0:
            self._action_step += 1

        full_output = output_linear(activation)
        flat_activation = activation.detach().to(dtype=torch.float32).reshape(-1, activation.shape[-1])
        width = int(flat_activation.shape[-1])
        key = (str(expert_name), int(layer_idx))
        stats = self._layers.get(key)
        if stats is None:
            stats = _LayerStats(width=width, device=flat_activation.device)
            for ratio in self.ratios:
                name = ratio_key(ratio)
                stats.activation_frequency[name] = torch.zeros(
                    width, device=flat_activation.device, dtype=torch.float32
                )
                stats.contribution_frequency[name] = torch.zeros(
                    width, device=flat_activation.device, dtype=torch.float32
                )
            self._layers[key] = stats

        sequence_length = int(activation.shape[-2])
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, sequence_length
        )
        absolute_activation = flat_activation.abs()
        if column_norm.ndim == 1:
            contribution = absolute_activation * column_norm.unsqueeze(0)
        else:
            if activation.shape[0] != 1:
                raise ValueError("Per-token gate analysis currently requires batch size 1.")
            contribution = absolute_activation * column_norm
        normalized = contribution / contribution.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        max_count = max(1, math.ceil(width * self.ratios[-1]))
        activation_order = torch.topk(
            absolute_activation, k=max_count, dim=-1, largest=True, sorted=True
        ).indices
        contribution_order = torch.topk(
            contribution, k=max_count, dim=-1, largest=True, sorted=True
        ).indices
        for ratio in self.ratios:
            name = ratio_key(ratio)
            count = max(1, math.ceil(width * ratio))
            _topk_count_update(stats.activation_frequency[name], activation_order[:, :count])
            _topk_count_update(stats.contribution_frequency[name], contribution_order[:, :count])
            selected = contribution_order[:, :count]
            chunk_ratio = float(torch.unique(selected).numel() / width)
            chunk_name = (
                f"{expert_name}.layer_{layer_idx:02d}."
                f"step_{self._action_step:02d}.{name}"
            )
            self._query_chunk_ratios[chunk_name] = chunk_ratio

            if expert_name == "action":
                union_key = (self._action_step, name)
                union_mask = self._query_action_union.get(union_key)
                if union_mask is None:
                    union_mask = torch.zeros(
                        (30, width), device=flat_activation.device, dtype=torch.bool
                    )
                self._query_action_union[union_key] = union_mask
                union_mask[layer_idx, contribution_order[:, :count].reshape(-1)] = True
            elif expert_name == "video":
                video_mask = self._query_video_union.get(name)
                if video_mask is None:
                    video_mask = torch.zeros(
                        (30, width), device=flat_activation.device, dtype=torch.bool
                    )
                    self._query_video_union[name] = video_mask
                video_mask[layer_idx, contribution_order[:, :count].reshape(-1)] = True

        mass_sum = normalized.sum(dim=0)
        stats.contribution_mass.add_(mass_sum)
        stats.event_count += int(flat_activation.shape[0])
        stats.call_count += 1
        query_mass = self._query_mass.get(key)
        if query_mass is None:
            query_mass = torch.zeros_like(stats.contribution_mass)
            self._query_mass[key] = query_mass
        query_mass.add_(mass_sum)
        task_name = str(self._query_meta.get("task", "unknown"))
        task_key = (task_name, key)
        task_mass = self._task_mass.get(task_key)
        if task_mass is None:
            task_mass = torch.zeros_like(stats.contribution_mass)
            self._task_mass[task_key] = task_mass
        task_mass.add_(mass_sum)
        step_idx = self._action_step if expert_name == "action" else -1
        step_key = (step_idx, key)
        step_mass = self._step_mass.get(step_key)
        if step_mass is None:
            step_mass = torch.zeros_like(stats.contribution_mass)
            self._step_mass[step_key] = step_mass
        step_mass.add_(mass_sum)
        return full_output

    def export(self) -> dict[str, Any]:
        if self._query_meta is not None:
            raise RuntimeError("Cannot export while a query is active.")
        layers: dict[str, Any] = {}
        for (expert_name, layer_idx), stats in sorted(self._layers.items()):
            name = f"{expert_name}.{layer_idx:02d}"
            layers[name] = {
                "expert": expert_name,
                "layer_idx": layer_idx,
                "width": stats.width,
                "event_count": stats.event_count,
                "call_count": stats.call_count,
                "activation_frequency": {
                    key: value.detach().cpu()
                    for key, value in stats.activation_frequency.items()
                },
                "contribution_frequency": {
                    key: value.detach().cpu()
                    for key, value in stats.contribution_frequency.items()
                },
                "contribution_mass": stats.contribution_mass.detach().cpu(),
            }
        return {
            "ratios": self.ratios,
            "layers": layers,
            "queries": self._query_records,
            "task_mass": {
                f"{task_name}|{expert_name}.{layer_idx:02d}": value.detach().cpu()
                for (task_name, (expert_name, layer_idx)), value in self._task_mass.items()
            },
            "step_mass": {
                f"{step_idx}|{expert_name}.{layer_idx:02d}": value.detach().cpu()
                for (step_idx, (expert_name, layer_idx)), value in self._step_mass.items()
            },
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export(), path)


@dataclass
class _DynamicMetricStats:
    count: int = 0
    coverage_sum: float = 0.0
    error_sum: float = 0.0
    coverage_histogram: np.ndarray = field(
        default_factory=lambda: np.zeros(
            len(_COVERAGE_HISTOGRAM_EDGES) - 1, dtype=np.int64
        )
    )
    error_histogram: np.ndarray = field(
        default_factory=lambda: np.zeros(
            len(_ERROR_HISTOGRAM_EDGES) - 1, dtype=np.int64
        )
    )
    chunk_union_sum: float = 0.0
    chunk_union_count: int = 0
    position_jaccard_sum: float = 0.0
    position_jaccard_count: int = 0
    adjacent_step_jaccard_sum: float = 0.0
    adjacent_step_jaccard_count: int = 0

    def update_values(self, coverage: np.ndarray, error: np.ndarray) -> None:
        coverage = np.asarray(coverage, dtype=np.float64).reshape(-1)
        error = np.asarray(error, dtype=np.float64).reshape(-1)
        if coverage.shape != error.shape:
            raise ValueError("coverage and error samples must have identical shapes")
        self.count += int(coverage.size)
        self.coverage_sum += float(coverage.sum())
        self.error_sum += float(error.sum())
        self.coverage_histogram += np.histogram(
            coverage, bins=_COVERAGE_HISTOGRAM_EDGES
        )[0]
        self.error_histogram += np.histogram(
            error, bins=_ERROR_HISTOGRAM_EDGES
        )[0]

    def update_structure(
        self,
        *,
        chunk_union: float,
        position_jaccard: np.ndarray,
        adjacent_step_jaccard: np.ndarray | None,
    ) -> None:
        self.chunk_union_sum += float(chunk_union)
        self.chunk_union_count += 1
        position_values = np.asarray(position_jaccard, dtype=np.float64).reshape(-1)
        self.position_jaccard_sum += float(position_values.sum())
        self.position_jaccard_count += int(position_values.size)
        if adjacent_step_jaccard is not None:
            adjacent_values = np.asarray(
                adjacent_step_jaccard, dtype=np.float64
            ).reshape(-1)
            self.adjacent_step_jaccard_sum += float(adjacent_values.sum())
            self.adjacent_step_jaccard_count += int(adjacent_values.size)

    def merge_(self, other: "_DynamicMetricStats") -> None:
        self.count += int(other.count)
        self.coverage_sum += float(other.coverage_sum)
        self.error_sum += float(other.error_sum)
        self.coverage_histogram += np.asarray(other.coverage_histogram)
        self.error_histogram += np.asarray(other.error_histogram)
        self.chunk_union_sum += float(other.chunk_union_sum)
        self.chunk_union_count += int(other.chunk_union_count)
        self.position_jaccard_sum += float(other.position_jaccard_sum)
        self.position_jaccard_count += int(other.position_jaccard_count)
        self.adjacent_step_jaccard_sum += float(other.adjacent_step_jaccard_sum)
        self.adjacent_step_jaccard_count += int(other.adjacent_step_jaccard_count)

    def summary(self) -> dict[str, float | int]:
        return {
            "samples": self.count,
            "coverage_mean": self.coverage_sum / max(self.count, 1),
            "coverage_p10": _histogram_quantile(
                self.coverage_histogram, _COVERAGE_HISTOGRAM_EDGES, 0.10
            ),
            "coverage_p50": _histogram_quantile(
                self.coverage_histogram, _COVERAGE_HISTOGRAM_EDGES, 0.50
            ),
            "error_mean": self.error_sum / max(self.count, 1),
            "error_p50": _histogram_quantile(
                self.error_histogram, _ERROR_HISTOGRAM_EDGES, 0.50
            ),
            "error_p90": _histogram_quantile(
                self.error_histogram, _ERROR_HISTOGRAM_EDGES, 0.90
            ),
            "error_p95": _histogram_quantile(
                self.error_histogram, _ERROR_HISTOGRAM_EDGES, 0.95
            ),
            "chunk_union_mean": self.chunk_union_sum / max(
                self.chunk_union_count, 1
            ),
            "position_jaccard_mean": self.position_jaccard_sum / max(
                self.position_jaccard_count, 1
            ),
            "adjacent_step_jaccard_mean": self.adjacent_step_jaccard_sum / max(
                self.adjacent_step_jaccard_count, 1
            ),
        }

    def export(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "coverage_sum": self.coverage_sum,
            "error_sum": self.error_sum,
            "coverage_histogram": self.coverage_histogram,
            "error_histogram": self.error_histogram,
            "chunk_union_sum": self.chunk_union_sum,
            "chunk_union_count": self.chunk_union_count,
            "position_jaccard_sum": self.position_jaccard_sum,
            "position_jaccard_count": self.position_jaccard_count,
            "adjacent_step_jaccard_sum": self.adjacent_step_jaccard_sum,
            "adjacent_step_jaccard_count": self.adjacent_step_jaccard_count,
        }


@dataclass
class _DynamicLayerStats:
    width: int
    device: torch.device
    ratios: tuple[float, ...]
    event_count: int = 0
    contribution_mass: torch.Tensor = field(init=False)
    selection_frequency: dict[str, torch.Tensor] = field(init=False)
    metrics: dict[str, _DynamicMetricStats] = field(init=False)

    def __post_init__(self) -> None:
        self.contribution_mass = torch.zeros(
            self.width, device=self.device, dtype=torch.float32
        )
        self.selection_frequency = {
            ratio_key(ratio): torch.zeros(
                self.width, device=self.device, dtype=torch.float32
            )
            for ratio in self.ratios
        }
        self.metrics = {
            ratio_key(ratio): _DynamicMetricStats() for ratio in self.ratios
        }


class DynamicFFNOracleObserver:
    """Measure dense-current-state dynamic Top-K structure without changing output."""

    def __init__(
        self,
        ratios: Sequence[float],
        *,
        method: str = "contribution",
        weight_norm_orders: Mapping[LayerKey, Sequence[int] | torch.Tensor] | None = None,
        random_seed: int = 42,
        target_experts: Sequence[str] = ("action",),
    ) -> None:
        self.ratios = _validate_ratios(ratios)
        if method not in DYNAMIC_METHODS:
            raise ValueError(f"Unsupported dynamic method {method!r}")
        self.method = method
        self.weight_norm_orders = dict(weight_norm_orders or {})
        self.random_seed = int(random_seed)
        self.target_experts = frozenset(str(value) for value in target_experts)
        self._layers: dict[LayerKey, _DynamicLayerStats] = {}
        self._query_meta: dict[str, Any] | None = None
        self._query_metrics: dict[tuple[LayerKey, str], _DynamicMetricStats] = {}
        self._query_full_union: dict[tuple[LayerKey, str], torch.Tensor] = {}
        self._previous_step_masks: dict[tuple[LayerKey, str], torch.Tensor] = {}
        self._query_records: list[dict[str, Any]] = []
        self._last_query_by_task: dict[
            tuple[str, LayerKey, str], torch.Tensor
        ] = {}
        self._last_query_any_task: dict[
            tuple[LayerKey, str], tuple[str, torch.Tensor]
        ] = {}
        self._action_step = -1

    def begin_query(self, **metadata: Any) -> None:
        if self._query_meta is not None:
            raise RuntimeError("Previous dynamic-oracle query was not ended.")
        self._query_meta = dict(metadata)
        self._query_metrics = {}
        self._query_full_union = {}
        self._previous_step_masks = {}
        self._action_step = -1

    def end_query(self) -> None:
        if self._query_meta is None:
            raise RuntimeError("No active dynamic-oracle query.")
        task = str(self._query_meta.get("task", "unknown"))
        rows: list[dict[str, Any]] = []
        for (layer_key, key), stats in sorted(self._query_metrics.items()):
            full_mask = self._query_full_union[(layer_key, key)]
            current_cpu = full_mask.detach().cpu()
            same_task_previous = self._last_query_by_task.get(
                (task, layer_key, key)
            )
            same_task_jaccard = (
                float(_mask_jaccard(current_cpu[None], same_task_previous[None])[0])
                if same_task_previous is not None else float("nan")
            )
            cross_task_jaccard = float("nan")
            cross_candidates = [
                (previous_task, previous_mask)
                for (
                    previous_task,
                    previous_layer,
                    previous_key,
                ), previous_mask in self._last_query_by_task.items()
                if previous_task != task
                and previous_layer == layer_key
                and previous_key == key
            ]
            if cross_candidates:
                cross_task_jaccard = float(_mask_jaccard(
                    current_cpu[None],
                    min(cross_candidates, key=lambda item: item[0])[1][None],
                )[0])
            self._last_query_by_task[(task, layer_key, key)] = current_cpu
            self._last_query_any_task[(layer_key, key)] = (task, current_cpu)
            expert_name, layer_idx = layer_key
            rows.append({
                "expert": expert_name,
                "layer": layer_idx,
                "ratio": int(key[1:]) / 100.0,
                **stats.summary(),
                "full_inference_union": float(current_cpu.float().mean().item()),
                "same_task_query_jaccard": same_task_jaccard,
                "cross_task_query_jaccard": cross_task_jaccard,
            })
        self._query_records.append({
            "metadata": self._query_meta,
            "rows": rows,
        })
        self._query_meta = None
        self._query_metrics = {}
        self._query_full_union = {}
        self._previous_step_masks = {}

    def _layer_stats(
        self,
        key: LayerKey,
        *,
        width: int,
        device: torch.device,
    ) -> _DynamicLayerStats:
        stats = self._layers.get(key)
        if stats is None:
            stats = _DynamicLayerStats(width=width, device=device, ratios=self.ratios)
            self._layers[key] = stats
        elif stats.width != width:
            raise ValueError(f"FFN width changed for {key}: {stats.width} -> {width}")
        return stats

    @torch.inference_mode()
    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input
        full_output = output_linear(activation)
        if expert_name not in self.target_experts:
            return full_output
        if self._query_meta is None:
            raise RuntimeError("begin_query() must be called before dynamic observation.")
        if activation.shape[0] != 1:
            raise ValueError("Dynamic FFN oracle currently requires batch size 1.")
        if expert_name == "action" and layer_idx == 0:
            self._action_step += 1

        layer_key = (str(expert_name), int(layer_idx))
        flat_activation = activation[0].detach().float()
        token_count, width = flat_activation.shape
        stats = self._layer_stats(
            layer_key, width=width, device=flat_activation.device
        )
        absolute_activation = flat_activation.abs()
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, token_count
        )
        contribution = (
            absolute_activation * column_norm.unsqueeze(0)
            if column_norm.ndim == 1
            else absolute_activation * column_norm
        )
        normalized_contribution = contribution / contribution.sum(
            dim=-1, keepdim=True
        ).clamp_min_(1e-12)
        stats.contribution_mass.add_(normalized_contribution.sum(dim=0))
        stats.event_count += token_count
        static_order = self.weight_norm_orders.get(layer_key)
        order = _selection_order(
            self.method,
            absolute_activation=absolute_activation,
            contribution=contribution,
            static_order=(
                torch.as_tensor(static_order) if static_order is not None else None
            ),
            seed=_stable_dynamic_seed(
                self.random_seed,
                self._query_meta.get("query_id", "unknown"),
                expert_name,
                layer_idx,
                self._action_step,
            ),
        )
        gate = _gate_matrix(gate_mlp, token_count)
        full_gated = full_output[0].float() * gate
        full_norm = torch.linalg.vector_norm(full_gated, dim=-1).clamp_min_(1e-12)

        for ratio in self.ratios:
            key = ratio_key(ratio)
            count = max(1, math.ceil(width * ratio))
            mask = _mask_from_order(order, count)
            _topk_count_update(stats.selection_frequency[key], order[:, :count])
            coverage = normalized_contribution.masked_fill(~mask, 0.0).sum(dim=-1)
            if count == width:
                hot_output = full_output
            else:
                hot_output = output_linear(
                    activation * mask.unsqueeze(0).to(dtype=activation.dtype)
                )
            hot_gated = hot_output[0].float() * gate
            error = torch.linalg.vector_norm(
                hot_gated - full_gated, dim=-1
            ) / full_norm
            coverage_cpu = coverage.detach().cpu().numpy()
            error_cpu = error.detach().cpu().numpy()
            position = (
                _mask_jaccard(mask[:-1], mask[1:]).detach().cpu().numpy()
                if token_count > 1 else np.empty(0, dtype=np.float32)
            )
            previous = self._previous_step_masks.get((layer_key, key))
            adjacent = (
                _mask_jaccard(previous, mask).detach().cpu().numpy()
                if previous is not None else None
            )
            chunk_union = float(mask.any(dim=0).float().mean().item())
            stats.metrics[key].update_values(coverage_cpu, error_cpu)
            stats.metrics[key].update_structure(
                chunk_union=chunk_union,
                position_jaccard=position,
                adjacent_step_jaccard=adjacent,
            )
            query_stats = self._query_metrics.setdefault(
                (layer_key, key), _DynamicMetricStats()
            )
            query_stats.update_values(coverage_cpu, error_cpu)
            query_stats.update_structure(
                chunk_union=chunk_union,
                position_jaccard=position,
                adjacent_step_jaccard=adjacent,
            )
            self._previous_step_masks[(layer_key, key)] = mask.detach().clone()
            union = self._query_full_union.get((layer_key, key))
            current_union = mask.any(dim=0)
            self._query_full_union[(layer_key, key)] = (
                current_union.clone() if union is None else union | current_union
            )
        return full_output

    def export(self) -> dict[str, Any]:
        if self._query_meta is not None:
            raise RuntimeError("Cannot export while a dynamic-oracle query is active.")
        return {
            "schema": "fastwam_dynamic_oracle_v1",
            "method": self.method,
            "ratios": self.ratios,
            "error_histogram_edges": _ERROR_HISTOGRAM_EDGES,
            "coverage_histogram_edges": _COVERAGE_HISTOGRAM_EDGES,
            "layers": {
                f"{expert}.{layer_idx:02d}": {
                    "expert": expert,
                    "layer_idx": layer_idx,
                    "width": stats.width,
                    "event_count": stats.event_count,
                    "contribution_mass": stats.contribution_mass.detach().cpu(),
                    "selection_frequency": {
                        key: value.detach().cpu()
                        for key, value in stats.selection_frequency.items()
                    },
                    "metrics": {
                        key: value.export() for key, value in stats.metrics.items()
                    },
                }
                for (expert, layer_idx), stats in sorted(self._layers.items())
            },
            "queries": self._query_records,
        }


class DynamicFFNOracleController:
    """Apply per-token dynamic hot-only selection with a fixed ratio budget."""

    def __init__(
        self,
        *,
        method: str,
        ratio: float | Mapping[LayerKey, float],
        weight_norm_orders: Mapping[LayerKey, Sequence[int] | torch.Tensor] | None = None,
        random_seed: int = 42,
        target_experts: Sequence[str] = ("action",),
    ) -> None:
        if method not in DYNAMIC_METHODS:
            raise ValueError(f"Unsupported dynamic method {method!r}")
        self.method = method
        if isinstance(ratio, Mapping):
            self.layer_ratios = {
                (str(key[0]), int(key[1])): float(value)
                for key, value in ratio.items()
            }
            for key, value in self.layer_ratios.items():
                if not 0.0 < value <= 1.0:
                    raise ValueError(f"Invalid ratio for {key}: {value}")
            self.ratio: float | None = None
        else:
            value = float(ratio)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"ratio must be in (0,1], got {value}")
            self.ratio = value
            self.layer_ratios = {}
        self.weight_norm_orders = dict(weight_norm_orders or {})
        self.random_seed = int(random_seed)
        self.target_experts = frozenset(str(value) for value in target_experts)
        self.query_id = "unknown"
        self._action_step = -1
        self.last_masks: dict[LayerKey, torch.Tensor] = {}

    def begin_query(self, query_id: str) -> None:
        self.query_id = str(query_id)
        self._action_step = -1
        self.last_masks = {}

    def _ratio_for(self, key: LayerKey) -> float:
        if self.ratio is not None:
            return self.ratio
        if key not in self.layer_ratios:
            raise KeyError(f"Missing dynamic ratio for {key}")
        return self.layer_ratios[key]

    @torch.inference_mode()
    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input
        full_output = output_linear(activation)
        if expert_name not in self.target_experts:
            return full_output
        if activation.shape[0] != 1:
            raise ValueError("Dynamic FFN oracle currently requires batch size 1.")
        if expert_name == "action" and layer_idx == 0:
            self._action_step += 1
        key = (str(expert_name), int(layer_idx))
        ratio = self._ratio_for(key)
        width = int(activation.shape[-1])
        count = max(1, math.ceil(width * ratio))
        if count == width:
            self.last_masks[key] = torch.ones(
                activation.shape[1], width, dtype=torch.bool
            )
            return full_output
        flat_activation = activation[0].detach().float()
        absolute_activation = flat_activation.abs()
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, int(activation.shape[1])
        )
        contribution = (
            absolute_activation * column_norm.unsqueeze(0)
            if column_norm.ndim == 1
            else absolute_activation * column_norm
        )
        static_order = self.weight_norm_orders.get(key)
        order = _selection_order(
            self.method,
            absolute_activation=absolute_activation,
            contribution=contribution,
            static_order=(
                torch.as_tensor(static_order) if static_order is not None else None
            ),
            seed=_stable_dynamic_seed(
                self.random_seed,
                self.query_id,
                expert_name,
                layer_idx,
                self._action_step,
            ),
        )
        mask = _mask_from_order(order, count)
        self.last_masks[key] = mask.detach().cpu()
        return output_linear(
            activation * mask.unsqueeze(0).to(dtype=activation.dtype)
        )



def _residual_marginal_scores(
    *,
    activation: torch.Tensor,
    residual_gated: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    column_norm: torch.Tensor,
) -> torch.Tensor:
    """Return exact one-neuron reduction in squared gated residual error."""

    projected = torch.matmul(residual_gated * gate, weight.detach().float())
    return (
        2.0 * activation * projected
        - activation.square() * column_norm.square()
    )


def _gather_neuron_output(
    activation: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Sum token-specific selected neuron vectors without expanding all neurons."""

    selected_activation = activation.gather(1, indices)
    selected_weight = weight.detach().float().transpose(0, 1)[indices]
    return torch.einsum("tk,tkh->th", selected_activation, selected_weight)


class DynamicFFNHotColdController:
    """Dynamic hot neurons plus an exact, unscaled sparse cold subset.

    With preserve_dense=True this is a structural oracle observer: masks and
    local errors are measured at the dense current state while the dense output
    is returned. With preserve_dense=False the selected hot+cold output drives
    the remaining trajectory.
    """

    def __init__(
        self,
        *,
        hot_method: str,
        hot_ratio: float,
        cold_method: str,
        cold_ratio: float,
        weight_norm_orders: Mapping[
            LayerKey, Sequence[int] | torch.Tensor
        ] | None = None,
        random_seed: int = 42,
        greedy_block_ratio: float = 0.01,
        target_experts: Sequence[str] = ("action",),
        preserve_dense: bool = False,
        collect_metrics: bool = False,
    ) -> None:
        if hot_method not in DYNAMIC_METHODS:
            raise ValueError(f"Unsupported hot method {hot_method!r}")
        if cold_method not in COLD_SELECTION_METHODS:
            raise ValueError(f"Unsupported cold method {cold_method!r}")
        if not 0.0 < float(hot_ratio) <= 1.0:
            raise ValueError(f"hot_ratio must be in (0,1], got {hot_ratio}")
        if not 0.0 <= float(cold_ratio) < 1.0:
            raise ValueError(f"cold_ratio must be in [0,1), got {cold_ratio}")
        if float(hot_ratio) + float(cold_ratio) > 1.0 + 1e-9:
            raise ValueError("hot_ratio + cold_ratio must not exceed 1")
        if not 0.0 < float(greedy_block_ratio) <= 1.0:
            raise ValueError("greedy_block_ratio must be in (0,1]")

        self.hot_method = str(hot_method)
        self.hot_ratio = float(hot_ratio)
        self.cold_method = str(cold_method)
        self.cold_ratio = float(cold_ratio)
        self.total_ratio = min(1.0, self.hot_ratio + self.cold_ratio)
        self.weight_norm_orders = dict(weight_norm_orders or {})
        self.random_seed = int(random_seed)
        self.greedy_block_ratio = float(greedy_block_ratio)
        self.target_experts = frozenset(str(value) for value in target_experts)
        self.preserve_dense = bool(preserve_dense)
        self.collect_metrics = bool(collect_metrics)

        self.query_id = "unknown"
        self._query_meta: dict[str, Any] | None = None
        self._action_step = -1
        self.last_hot_masks: dict[LayerKey, torch.Tensor] = {}
        self.last_cold_masks: dict[LayerKey, torch.Tensor] = {}
        self.last_total_masks: dict[LayerKey, torch.Tensor] = {}
        self._metrics: dict[LayerKey, _DynamicMetricStats] = {}
        self._union_sums: dict[LayerKey, dict[str, float]] = {}
        self._previous_masks: dict[tuple[LayerKey, str], torch.Tensor] = {}
        self._query_unions: dict[tuple[LayerKey, str], torch.Tensor] = {}
        self._query_records: list[dict[str, Any]] = []
        self._last_cold_union_by_task: dict[
            tuple[str, LayerKey], torch.Tensor
        ] = {}

    def begin_query(self, query_id: str, **metadata: Any) -> None:
        if self._query_meta is not None:
            raise RuntimeError("Previous hot+cold query was not ended.")
        self.query_id = str(query_id)
        self._query_meta = {"query_id": self.query_id, **metadata}
        self._action_step = -1
        self.last_hot_masks = {}
        self.last_cold_masks = {}
        self.last_total_masks = {}
        self._previous_masks = {}
        self._query_unions = {}

    def end_query(self) -> list[dict[str, Any]]:
        if self._query_meta is None:
            raise RuntimeError("No active hot+cold query.")
        task = str(self._query_meta.get("task", "unknown"))
        rows: list[dict[str, Any]] = []
        layer_keys = sorted({key for key, _ in self._query_unions})
        for layer_key in layer_keys:
            hot = self._query_unions[(layer_key, "hot")].detach().cpu()
            cold = self._query_unions[(layer_key, "cold")].detach().cpu()
            total = self._query_unions[(layer_key, "total")].detach().cpu()
            same_previous = self._last_cold_union_by_task.get((task, layer_key))
            same_task = (
                float(_mask_jaccard(cold[None], same_previous[None])[0])
                if same_previous is not None else float("nan")
            )
            cross_candidates = [
                mask
                for (previous_task, previous_layer), mask
                in self._last_cold_union_by_task.items()
                if previous_task != task and previous_layer == layer_key
            ]
            cross_task = (
                float(_mask_jaccard(cold[None], cross_candidates[0][None])[0])
                if cross_candidates else float("nan")
            )
            self._last_cold_union_by_task[(task, layer_key)] = cold
            expert, layer_idx = layer_key
            rows.append({
                "expert": expert,
                "layer": layer_idx,
                "hot_full_union": float(hot.float().mean().item()),
                "cold_full_union": float(cold.float().mean().item()),
                "total_full_union": float(total.float().mean().item()),
                "cold_same_task_query_jaccard": same_task,
                "cold_cross_task_query_jaccard": cross_task,
            })
        self._query_records.append({"metadata": self._query_meta, "rows": rows})
        self._query_meta = None
        self._previous_masks = {}
        self._query_unions = {}
        return rows

    def _marginal_scores(
        self,
        *,
        activation: torch.Tensor,
        residual_gated: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        column_norm: torch.Tensor,
        excluded: torch.Tensor,
    ) -> torch.Tensor:
        return _residual_marginal_scores(
            activation=activation,
            residual_gated=residual_gated,
            gate=gate,
            weight=weight,
            column_norm=column_norm,
        ).masked_fill(excluded, -torch.inf)

    def _select_cold(
        self,
        *,
        key: LayerKey,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate: torch.Tensor,
        column_norm: torch.Tensor,
        hot_order: torch.Tensor,
        hot_mask: torch.Tensor,
        hot_count: int,
        cold_count: int,
        full_gated: torch.Tensor,
        hot_gated: torch.Tensor,
    ) -> torch.Tensor:
        if cold_count <= 0:
            return torch.zeros_like(hot_mask)
        if self.cold_method == "tail_same_score":
            return (
                _mask_from_order(hot_order, hot_count + cold_count) & ~hot_mask
            )
        if self.cold_method == "random_cold":
            generator = torch.Generator(device=activation.device).manual_seed(
                _stable_dynamic_seed(
                    self.random_seed,
                    self.query_id,
                    key[0],
                    key[1],
                    self._action_step,
                    "cold",
                )
            )
            scores = torch.rand(
                activation.shape, device=activation.device, generator=generator
            ).masked_fill(hot_mask, -torch.inf)
            indices = torch.topk(scores, k=cold_count, dim=-1).indices
            cold_mask = torch.zeros_like(hot_mask)
            cold_mask.scatter_(1, indices, True)
            return cold_mask

        residual = full_gated - hot_gated
        if self.cold_method == "residual_marginal":
            scores = self._marginal_scores(
                activation=activation,
                residual_gated=residual,
                gate=gate,
                weight=output_linear.weight,
                column_norm=column_norm,
                excluded=hot_mask,
            )
            indices = torch.topk(scores, k=cold_count, dim=-1).indices
            cold_mask = torch.zeros_like(hot_mask)
            cold_mask.scatter_(1, indices, True)
            return cold_mask

        cold_mask = torch.zeros_like(hot_mask)
        block_count = max(
            1, math.ceil(hot_mask.shape[1] * self.greedy_block_ratio)
        )
        remaining = cold_count
        while remaining > 0:
            take = min(block_count, remaining)
            scores = self._marginal_scores(
                activation=activation,
                residual_gated=residual,
                gate=gate,
                weight=output_linear.weight,
                column_norm=column_norm,
                excluded=hot_mask | cold_mask,
            )
            indices = torch.topk(scores, k=take, dim=-1).indices
            cold_mask.scatter_(1, indices, True)
            added = _gather_neuron_output(
                activation, output_linear.weight, indices
            )
            residual = residual - added * gate
            remaining -= take
        return cold_mask

    def _record(
        self,
        *,
        key: LayerKey,
        contribution: torch.Tensor,
        hot_mask: torch.Tensor,
        cold_mask: torch.Tensor,
        total_mask: torch.Tensor,
        full_gated: torch.Tensor,
        selected_gated: torch.Tensor,
    ) -> None:
        normalized = contribution / contribution.sum(
            dim=-1, keepdim=True
        ).clamp_min_(1e-12)
        full_norm = torch.linalg.vector_norm(
            full_gated, dim=-1
        ).clamp_min_(1e-12)
        error = torch.linalg.vector_norm(
            selected_gated - full_gated, dim=-1
        ) / full_norm
        coverage = normalized.masked_fill(~total_mask, 0.0).sum(dim=-1)
        stats = self._metrics.setdefault(key, _DynamicMetricStats())
        stats.update_values(
            coverage.detach().cpu().numpy(),
            error.detach().cpu().numpy(),
        )
        previous_total = self._previous_masks.get((key, "total"))
        stats.update_structure(
            chunk_union=float(total_mask.any(dim=0).float().mean().item()),
            position_jaccard=(
                _mask_jaccard(total_mask[:-1], total_mask[1:])
                .detach().cpu().numpy()
                if total_mask.shape[0] > 1
                else np.empty(0, dtype=np.float32)
            ),
            adjacent_step_jaccard=(
                _mask_jaccard(previous_total, total_mask).detach().cpu().numpy()
                if previous_total is not None else None
            ),
        )
        self._previous_masks[(key, "total")] = total_mask.detach().clone()
        sums = self._union_sums.setdefault(
            key,
            {
                "calls": 0.0,
                "hot_chunk": 0.0,
                "cold_chunk": 0.0,
                "total_chunk": 0.0,
                "cold_position_sum": 0.0,
                "cold_position_count": 0.0,
                "cold_step_sum": 0.0,
                "cold_step_count": 0.0,
                "hot_coverage_sum": 0.0,
            },
        )
        sums["calls"] += 1.0
        sums["hot_chunk"] += float(hot_mask.any(dim=0).float().mean().item())
        sums["cold_chunk"] += float(cold_mask.any(dim=0).float().mean().item())
        sums["total_chunk"] += float(total_mask.any(dim=0).float().mean().item())
        sums["hot_coverage_sum"] += float(
            normalized.masked_fill(~hot_mask, 0.0).sum().item()
        )
        if cold_mask.shape[0] > 1:
            values = _mask_jaccard(cold_mask[:-1], cold_mask[1:])
            sums["cold_position_sum"] += float(values.sum().item())
            sums["cold_position_count"] += float(values.numel())
        previous_cold = self._previous_masks.get((key, "cold"))
        if previous_cold is not None:
            values = _mask_jaccard(previous_cold, cold_mask)
            sums["cold_step_sum"] += float(values.sum().item())
            sums["cold_step_count"] += float(values.numel())
        self._previous_masks[(key, "cold")] = cold_mask.detach().clone()

    @torch.inference_mode()
    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input
        full_output = output_linear(activation)
        if expert_name not in self.target_experts:
            return full_output
        if self._query_meta is None:
            raise RuntimeError("begin_query() must be called before hot+cold execution.")
        if activation.shape[0] != 1:
            raise ValueError("Dynamic hot+cold currently requires batch size 1.")
        if expert_name == "action" and layer_idx == 0:
            self._action_step += 1

        key = (str(expert_name), int(layer_idx))
        flat_activation = activation[0].detach().float()
        token_count, width = flat_activation.shape
        hot_count = max(1, math.ceil(width * self.hot_ratio))
        total_count = min(
            width, max(hot_count, math.ceil(width * self.total_ratio))
        )
        cold_count = total_count - hot_count
        absolute_activation = flat_activation.abs()
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, token_count
        )
        contribution = (
            absolute_activation * column_norm.unsqueeze(0)
            if column_norm.ndim == 1 else absolute_activation * column_norm
        )
        static_order = self.weight_norm_orders.get(key)
        hot_order = _selection_order(
            self.hot_method,
            absolute_activation=absolute_activation,
            contribution=contribution,
            static_order=(
                torch.as_tensor(static_order)
                if static_order is not None else None
            ),
            seed=_stable_dynamic_seed(
                self.random_seed,
                self.query_id,
                expert_name,
                layer_idx,
                self._action_step,
                "hot",
            ),
        )
        hot_mask = _mask_from_order(hot_order, hot_count)
        gate = _gate_matrix(gate_mlp, token_count)
        full_gated = full_output[0].float() * gate
        hot_output = output_linear(
            activation * hot_mask.unsqueeze(0).to(dtype=activation.dtype)
        )
        hot_gated = hot_output[0].float() * gate
        cold_mask = self._select_cold(
            key=key,
            activation=flat_activation,
            output_linear=output_linear,
            gate=gate,
            column_norm=column_norm,
            hot_order=hot_order,
            hot_mask=hot_mask,
            hot_count=hot_count,
            cold_count=cold_count,
            full_gated=full_gated,
            hot_gated=hot_gated,
        )
        total_mask = hot_mask | cold_mask
        selected_output = (
            full_output
            if total_count == width
            else output_linear(
                activation * total_mask.unsqueeze(0).to(dtype=activation.dtype)
            )
        )
        self.last_hot_masks[key] = hot_mask.detach().cpu()
        self.last_cold_masks[key] = cold_mask.detach().cpu()
        self.last_total_masks[key] = total_mask.detach().cpu()
        for name, mask in (
            ("hot", hot_mask),
            ("cold", cold_mask),
            ("total", total_mask),
        ):
            current = mask.any(dim=0)
            previous = self._query_unions.get((key, name))
            self._query_unions[(key, name)] = (
                current.detach().clone() if previous is None else previous | current
            )

        if self.collect_metrics:
            self._record(
                key=key,
                contribution=contribution,
                hot_mask=hot_mask,
                cold_mask=cold_mask,
                total_mask=total_mask,
                full_gated=full_gated,
                selected_gated=selected_output[0].float() * gate,
            )
        return full_output if self.preserve_dense else selected_output

    def export(self) -> dict[str, Any]:
        if self._query_meta is not None:
            raise RuntimeError("Cannot export while a hot+cold query is active.")
        layers: dict[str, Any] = {}
        for (expert, layer_idx), stats in sorted(self._metrics.items()):
            sums = self._union_sums[(expert, layer_idx)]
            calls = max(sums["calls"], 1.0)
            samples = max(stats.count, 1)
            layers[f"{expert}.{layer_idx:02d}"] = {
                "expert": expert,
                "layer_idx": layer_idx,
                **stats.export(),
                "hot_coverage_mean": sums["hot_coverage_sum"] / samples,
                "hot_coverage_sum": sums["hot_coverage_sum"],
                "hot_chunk_union_mean": sums["hot_chunk"] / calls,
                "cold_chunk_union_mean": sums["cold_chunk"] / calls,
                "total_chunk_union_mean": sums["total_chunk"] / calls,
                "cold_position_jaccard_mean": sums["cold_position_sum"]
                / max(sums["cold_position_count"], 1.0),
                "cold_step_jaccard_mean": sums["cold_step_sum"]
                / max(sums["cold_step_count"], 1.0),
                "hot_chunk_union_sum": sums["hot_chunk"],
                "cold_chunk_union_sum": sums["cold_chunk"],
                "total_chunk_union_sum": sums["total_chunk"],
                "cold_position_jaccard_sum": sums["cold_position_sum"],
                "cold_position_jaccard_count": sums["cold_position_count"],
                "cold_step_jaccard_sum": sums["cold_step_sum"],
                "cold_step_jaccard_count": sums["cold_step_count"],
            }
        return {
            "schema": "fastwam_dynamic_hot_cold_v1",
            "hot_method": self.hot_method,
            "hot_ratio": self.hot_ratio,
            "cold_method": self.cold_method,
            "cold_ratio": self.cold_ratio,
            "total_ratio": self.total_ratio,
            "greedy_block_ratio": self.greedy_block_ratio,
            "preserve_dense": self.preserve_dense,
            "layers": layers,
            "queries": self._query_records,
        }

class FFNInterventionController:
    """Apply layer-local static hot-only or exact hot+cold FFN execution."""

    VALID_MODES = {"hot_only", "hot_plus_exact_cold"}

    def __init__(
        self,
        rankings: Mapping[LayerKey, Sequence[int] | torch.Tensor],
        *,
        ratio: float,
        mode: str,
        target_experts: Sequence[str] = ("video", "action"),
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}")
        if not 0.0 < float(ratio) <= 1.0:
            raise ValueError(f"ratio must be in (0,1], got {ratio}")
        self.rankings = dict(rankings)
        self.ratio = float(ratio)
        self.mode = mode
        self.target_experts = frozenset(str(value) for value in target_experts)

    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input, gate_mlp
        full_output = output_linear(activation)
        if expert_name not in self.target_experts:
            return full_output
        key = (str(expert_name), int(layer_idx))
        if key not in self.rankings:
            raise KeyError(f"Missing static ranking for {key}")
        order = torch.as_tensor(self.rankings[key], device=activation.device, dtype=torch.long)
        count = max(1, math.ceil(activation.shape[-1] * self.ratio))
        hot_indices = order[:count]
        hot_activation = activation.index_select(-1, hot_indices)
        hot_weight = output_linear.weight.index_select(1, hot_indices)
        hot_output = F.linear(hot_activation, hot_weight, output_linear.bias)
        if self.mode == "hot_only":
            return hot_output
        # The exact-cold mode is an oracle identity check, not an optimization.
        # Computing hot + (full - hot) in bf16 changes association and can
        # accumulate roundoff across 30 layers, so return the already-computed
        # full output as the exact reconstruction.
        cold_residual = full_output - hot_output
        del cold_residual
        return full_output


class FFNRelativeErrorObserver:
    """Measure exact FFN residual error at every integer neuron percentage."""

    def __init__(
        self,
        rankings: Mapping[str, Mapping[LayerKey, Sequence[int] | torch.Tensor]],
        *,
        action_token_positions: Sequence[int] = tuple(range(32)),
        video_token_samples: int = 8,
    ) -> None:
        self.rankings = {
            method: dict(layer_rankings)
            for method, layer_rankings in rankings.items()
        }
        self.action_token_positions = tuple(int(value) for value in action_token_positions)
        self.video_token_samples = int(video_token_samples)
        self._records: dict[tuple[str, int, str], dict[str, Any]] = {}

    def _sample_positions(self, expert_name: str, sequence_length: int) -> torch.Tensor:
        if expert_name == "action":
            values = sorted({
                min(max(0, value), sequence_length - 1)
                for value in self.action_token_positions
            })
        else:
            count = min(max(1, self.video_token_samples), sequence_length)
            values = np.linspace(0, sequence_length - 1, count, dtype=np.int64).tolist()
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _common_gate(gate_mlp: torch.Tensor, sequence_length: int) -> torch.Tensor:
        gate = gate_mlp.detach().to(dtype=torch.float32)
        if gate.ndim == 4 and gate.shape[2] == 1:
            gate = gate.squeeze(2)
        if gate.ndim == 3 and gate.shape[0] == 1:
            gate = gate[0]
        elif gate.ndim == 2 and gate.shape[0] == 1:
            gate = gate[0]
        if gate.ndim == 2:
            if gate.shape[0] == 1:
                gate = gate[0]
            elif gate.shape[0] == sequence_length:
                reference = gate[0]
                if not torch.allclose(gate, reference.unsqueeze(0), atol=0.0, rtol=0.0):
                    raise ValueError("Relative-error observer requires a shared token gate.")
                gate = reference
        if gate.ndim != 1:
            raise ValueError(f"Unsupported gate shape {tuple(gate.shape)}")
        return gate

    @torch.inference_mode()
    def process_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        activation: torch.Tensor,
        output_linear: torch.nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del ffn_input
        full_output = output_linear(activation)
        if activation.shape[0] != 1:
            raise ValueError("Relative-error observer requires batch size 1.")
        key = (str(expert_name), int(layer_idx))
        positions = self._sample_positions(expert_name, int(activation.shape[1])).to(
            activation.device
        )
        selected_activation = activation[0].index_select(0, positions).float()
        gate = self._common_gate(gate_mlp, int(activation.shape[1]))
        columns = output_linear.weight.detach().float().transpose(0, 1)
        if output_linear.bias is None:
            bias = torch.zeros_like(gate)
        else:
            bias = output_linear.bias.detach().float()
        width = int(activation.shape[-1])
        boundaries = torch.tensor(
            [0] + [math.ceil(width * percent / 100) for percent in range(1, 101)],
            device=activation.device,
            dtype=torch.long,
        )
        group_sizes = boundaries[1:] - boundaries[:-1]
        group_width = int(group_sizes.max().item())
        offsets = torch.arange(group_width, device=activation.device)
        valid_slots = offsets.unsqueeze(0) < group_sizes.unsqueeze(1)
        group_indices = boundaries[:-1].unsqueeze(1) + offsets.unsqueeze(0)
        group_indices = torch.where(valid_slots, group_indices, torch.zeros_like(group_indices))

        for method, layer_rankings in self.rankings.items():
            if key not in layer_rankings:
                raise KeyError(f"Missing relative-error ranking for {method}/{key}")
            order = torch.as_tensor(
                layer_rankings[key], device=activation.device, dtype=torch.long
            )
            ordered_activation = selected_activation.index_select(1, order)
            ordered_columns = columns.index_select(0, order)
            activation_groups = ordered_activation[:, group_indices] * valid_slots.unsqueeze(0)
            column_groups = ordered_columns[group_indices] * valid_slots.unsqueeze(-1)
            group_outputs = torch.einsum(
                "tpg,pgo->tpo", activation_groups, column_groups
            )
            hot_residuals = (
                torch.cumsum(group_outputs, dim=1) + bias.view(1, 1, -1)
            ) * gate.view(1, 1, -1)
            full_residual = hot_residuals[:, -1]
            full_norm = torch.linalg.vector_norm(
                full_residual, dim=-1
            ).clamp_min(1e-12)
            errors = torch.linalg.vector_norm(
                hot_residuals - full_residual.unsqueeze(1), dim=-1
            ) / full_norm.unsqueeze(1)
            errors_cpu = errors.detach().cpu().numpy()
            record_key = (expert_name, layer_idx, method)
            record = self._records.setdefault(
                record_key,
                {
                    "error_sum": np.zeros(100, dtype=np.float64),
                    "count": 0,
                    "required_1pct": [],
                    "required_5pct": [],
                },
            )
            record["error_sum"] += errors_cpu.sum(axis=0)
            record["count"] += int(errors_cpu.shape[0])
            for row in errors_cpu:
                for threshold, output_name in (
                    (0.01, "required_1pct"),
                    (0.05, "required_5pct"),
                ):
                    valid = np.flatnonzero(row <= threshold)
                    record[output_name].append(
                        int(valid[0] + 1) if valid.size else 100
                    )
        return full_output

    def summary_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (expert, layer_idx, method), record in sorted(self._records.items()):
            count = max(1, int(record["count"]))
            mean_error = record["error_sum"] / count
            required_1 = np.asarray(record["required_1pct"], dtype=np.float64)
            required_5 = np.asarray(record["required_5pct"], dtype=np.float64)
            rows.append(
                {
                    "expert": expert,
                    "layer": layer_idx,
                    "method": method,
                    "samples": count,
                    "required_1pct_median": float(np.median(required_1)),
                    "required_1pct_p90": float(np.quantile(required_1, 0.9)),
                    "required_5pct_median": float(np.median(required_5)),
                    "required_5pct_p90": float(np.quantile(required_5, 0.9)),
                    **{
                        f"mean_error_p{percent:03d}": float(mean_error[percent - 1])
                        for percent in range(1, 101)
                    },
                }
            )
        return rows


# Backwards-compatible name retained for early experiment scripts.
FFNProjectedErrorObserver = FFNRelativeErrorObserver
