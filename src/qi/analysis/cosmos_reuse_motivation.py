"""Dense-trace utilities for the Cosmos temporal-reuse motivation study.

The helpers in this module are analysis only.  They never install a sparse
runtime path and define ``reuse_mask=True`` to mean that a tile remains cached.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from qi.analysis.cosmos_activation_tiles import LinearTarget


def flatten_activation(value: torch.Tensor) -> torch.Tensor:
    """Flatten every non-channel dimension without changing element order."""

    if value.ndim < 2:
        raise ValueError("activation must have at least two dimensions")
    return value.reshape(-1, value.shape[-1])


def element_reuse_mask(scores: torch.Tensor, reuse_ratio: float) -> torch.Tensor:
    """Select the globally lowest-score activation elements for reuse."""

    if scores.ndim != 2:
        raise ValueError("element scores must be a matrix")
    if not 0.0 <= reuse_ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")
    count = math.floor(scores.numel() * reuse_ratio + 1e-12)
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    if count:
        indices = torch.topk(
            scores.reshape(-1).float(), count, largest=False, sorted=False
        ).indices
        mask.scatter_(0, indices, True)
    return mask.reshape_as(scores)


def tile_score_grid(
    element_scores: torch.Tensor,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    """Return mean element score for every padded BM-by-BK activation tile."""

    if element_scores.ndim != 2:
        raise ValueError("element scores must be a matrix")
    if row_tile <= 0 or channel_tile <= 0:
        raise ValueError("tile dimensions must be positive")
    rows, channels = element_scores.shape
    row_groups = math.ceil(rows / row_tile)
    channel_groups = math.ceil(channels / channel_tile)
    padded_rows = row_groups * row_tile
    padded_channels = channel_groups * channel_tile
    padded = F.pad(
        element_scores.float(),
        (0, padded_channels - channels, 0, padded_rows - rows),
    )
    values = padded.reshape(
        row_groups,
        row_tile,
        channel_groups,
        channel_tile,
    ).sum(dim=(1, 3))
    valid_rows = torch.tensor(
        [max(0, min(row_tile, rows - group * row_tile)) for group in range(row_groups)],
        device=element_scores.device,
        dtype=torch.float32,
    ).reshape(-1, 1)
    valid_channels = torch.tensor(
        [
            max(0, min(channel_tile, channels - group * channel_tile))
            for group in range(channel_groups)
        ],
        device=element_scores.device,
        dtype=torch.float32,
    ).reshape(1, -1)
    return values / (valid_rows * valid_channels).clamp_min(1.0)


def tile_reuse_grid(
    element_scores: torch.Tensor,
    reuse_ratio: float,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    """Select the lowest-score BK tiles independently in every BM group."""

    scores = tile_score_grid(element_scores, row_tile, channel_tile)
    count = reuse_tile_count(scores.shape[1], reuse_ratio)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if count:
        indices = torch.topk(scores, count, dim=1, largest=False, sorted=False).indices
        mask.scatter_(1, indices, True)
    return mask


def expand_tile_reuse_grid(
    tile_mask: torch.Tensor,
    shape: tuple[int, int],
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    """Expand a BM-by-BK mask to the valid element matrix."""

    if tile_mask.ndim != 2:
        raise ValueError("tile mask must be a matrix")
    if row_tile <= 0 or channel_tile <= 0:
        raise ValueError("tile dimensions must be positive")
    rows, channels = shape
    expected = (math.ceil(rows / row_tile), math.ceil(channels / channel_tile))
    if tuple(tile_mask.shape) != expected:
        raise ValueError(f"tile mask shape {tuple(tile_mask.shape)} != {expected}")
    expanded = tile_mask.repeat_interleave(row_tile, dim=0).repeat_interleave(
        channel_tile, dim=1
    )
    return expanded[:rows, :channels]


def reuse_relative_l2(
    delta: torch.Tensor,
    current: torch.Tensor,
    reuse_mask: torch.Tensor,
) -> float:
    """Relative activation error caused by keeping masked elements stale."""

    delta_matrix = flatten_activation(delta)
    current_matrix = flatten_activation(current)
    if delta_matrix.shape != current_matrix.shape or delta_matrix.shape != reuse_mask.shape:
        raise ValueError("delta, current, and mask shapes must match")
    numerator = delta_matrix.float().square().masked_select(reuse_mask.bool()).sum()
    denominator = current_matrix.float().square().sum().clamp_min(1e-30)
    return float(torch.sqrt(numerator / denominator).item())


def normalized_absolute_change(
    current: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    """Elementwise absolute change normalized by the anchor activation RMS."""

    current_matrix = flatten_activation(current).float()
    anchor_matrix = flatten_activation(anchor).float()
    if current_matrix.shape != anchor_matrix.shape:
        raise ValueError("current and anchor activation shapes must match")
    rms = anchor_matrix.square().mean().sqrt().clamp_min(1e-30)
    return (current_matrix - anchor_matrix).abs() / rms


def normalize_rows(scores: torch.Tensor) -> torch.Tensor:
    """Normalize non-negative tile scores independently in every BM group."""

    if scores.ndim != 2:
        raise ValueError("scores must be [row_groups, channel_groups]")
    if torch.any(scores < 0):
        raise ValueError("scores must be non-negative")
    denominator = scores.double().sum(dim=1, keepdim=True).clamp_min(1e-30)
    return (scores.double() / denominator).float()


def reuse_tile_count(channel_groups: int, reuse_ratio: float) -> int:
    """Return the exact floor-rounded number of K tiles marked for reuse."""

    if channel_groups < 0:
        raise ValueError("channel_groups must be non-negative")
    if not 0.0 <= reuse_ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")
    return min(
        channel_groups,
        math.floor(channel_groups * reuse_ratio + 1e-12),
    )


def reuse_mask_from_scores(
    scores: torch.Tensor,
    reuse_ratio: float,
) -> torch.Tensor:
    """Select the lowest-score K tiles in every row group for cache reuse."""

    count = reuse_tile_count(scores.shape[1], reuse_ratio)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if count:
        order = torch.argsort(scores.float(), dim=1, stable=True)
        mask.scatter_(1, order[:, :count], True)
    return mask


def reuse_mask_from_order(
    order: torch.Tensor,
    reuse_ratio: float,
) -> torch.Tensor:
    """Materialize a reuse mask from a stable-to-volatile K-tile order."""

    if order.ndim != 2:
        raise ValueError("order must be [row_groups, channel_groups]")
    expected = torch.arange(order.shape[1], device=order.device).expand_as(order)
    if not torch.equal(torch.sort(order.to(torch.long), dim=1).values, expected):
        raise ValueError("each order row must be a permutation")
    count = reuse_tile_count(order.shape[1], reuse_ratio)
    mask = torch.zeros_like(order, dtype=torch.bool)
    if count:
        mask.scatter_(1, order[:, :count].to(torch.long), True)
    return mask


def reused_energy_fraction(
    actual_scores: torch.Tensor,
    reuse_mask: torch.Tensor,
) -> float:
    """Return the fraction of actual weighted delta energy left stale."""

    if actual_scores.shape != reuse_mask.shape:
        raise ValueError("score and mask shapes must match")
    total = actual_scores.double().sum()
    if total.item() == 0:
        return 0.0
    reused = actual_scores.double().masked_select(reuse_mask).sum()
    return float((reused / total).item())


def mask_jaccard(left: torch.Tensor, right: torch.Tensor) -> float:
    """Jaccard similarity of two same-semantics reuse masks."""

    if left.shape != right.shape:
        raise ValueError("mask shapes must match")
    left = left.to(torch.bool)
    right = right.to(torch.bool)
    union = torch.logical_or(left, right).sum().item()
    if union == 0:
        return 1.0
    return float(torch.logical_and(left, right).sum().item() / union)


def mask_retention(reference: torch.Tensor, target: torch.Tensor) -> float:
    """Return the fraction of target reuse tiles recovered by a reference mask."""

    if reference.shape != target.shape:
        raise ValueError("mask shapes must match")
    reference = reference.to(torch.bool)
    target = target.to(torch.bool)
    target_count = target.sum().item()
    if target_count == 0:
        return 1.0
    overlap = torch.logical_and(reference, target).sum().item()
    return float(overlap / target_count)


def active_run_counts(reuse_mask: torch.Tensor) -> torch.Tensor:
    """Count disjoint active (refreshed) K runs in every BM mask row."""

    if reuse_mask.ndim != 2:
        raise ValueError("reuse_mask must be [row_groups, channel_groups]")
    active = torch.logical_not(reuse_mask.to(torch.bool))
    previous = F.pad(active[:, :-1], (1, 0), value=False)
    return torch.logical_and(active, torch.logical_not(previous)).sum(dim=1)


def task_bootstrap_mean_ci(
    task_values: Mapping[int, float],
    samples: int = 10_000,
    seed: int = 195,
) -> tuple[float, float, float]:
    """Return an equal-task mean and deterministic task-bootstrap 95% CI."""

    if not task_values:
        raise ValueError("task_values must not be empty")
    if samples <= 0:
        raise ValueError("samples must be positive")
    values = np.asarray(
        [float(task_values[key]) for key in sorted(task_values)], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def mask_churn(left: torch.Tensor, right: torch.Tensor) -> float:
    """Return the fraction of physical mask bits that flip."""

    if left.shape != right.shape:
        raise ValueError("mask shapes must match")
    if left.numel() == 0:
        return 0.0
    return float(torch.logical_xor(left.bool(), right.bool()).float().mean().item())


def score_spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    """Deterministic Spearman correlation using stable ordinal ranks."""

    if left.shape != right.shape:
        raise ValueError("score shapes must match")
    left_flat = left.detach().double().reshape(-1)
    right_flat = right.detach().double().reshape(-1)
    if left_flat.numel() < 2:
        return 1.0

    def ranks(value: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(value, stable=True)
        result = torch.empty_like(value, dtype=torch.double)
        result[order] = torch.arange(
            value.numel(), device=value.device, dtype=torch.double
        )
        return result

    a = ranks(left_flat)
    b = ranks(right_flat)
    a = a - a.mean()
    b = b - b.mean()
    denominator = a.square().sum().sqrt() * b.square().sum().sqrt()
    if denominator.item() == 0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a.mul(b).sum() / denominator).item())


def row_channel_energy(value: torch.Tensor, row_tile: int) -> torch.Tensor:
    """Reduce a dense activation to squared energy per BM group/channel."""

    if value.ndim < 2:
        raise ValueError("value must have at least two dimensions")
    if row_tile <= 0:
        raise ValueError("row_tile must be positive")
    width = value.shape[-1]
    rows = value.numel() // width
    row_groups = math.ceil(rows / row_tile)
    flat = value.reshape(rows, width).float()
    padded = F.pad(flat.square(), (0, 0, 0, row_groups * row_tile - rows))
    return padded.reshape(row_groups, row_tile, width).sum(dim=1)


def sampled_row_channel_energy(
    delta: torch.Tensor,
    weight_energy: torch.Tensor,
    row_tile: int,
    sample_rows: int,
) -> torch.Tensor:
    """Estimate weighted BM/channel delta energy from evenly sampled rows."""

    if sample_rows <= 0 or sample_rows > row_tile:
        raise ValueError("sample_rows must be in [1, row_tile]")
    width = delta.shape[-1]
    if weight_energy.ndim != 1 or weight_energy.numel() != width:
        raise ValueError("weight energy width mismatch")
    rows = delta.numel() // width
    row_groups = math.ceil(rows / row_tile)
    padded = F.pad(
        delta.reshape(rows, width).float(),
        (0, 0, 0, row_groups * row_tile - rows),
    ).reshape(row_groups, row_tile, width)
    indices = torch.linspace(
        0,
        row_tile - 1,
        steps=sample_rows,
        device=delta.device,
    ).round().to(torch.long)
    sampled = padded.index_select(1, indices).square().sum(dim=1)
    valid_rows = torch.tensor(
        [max(0, min(row_tile, rows - group * row_tile)) for group in range(row_groups)],
        device=delta.device,
        dtype=torch.float32,
    )
    sampled_valid = torch.stack(
        [(indices < int(count.item())).sum() for count in valid_rows]
    ).to(torch.float32).clamp_min(1.0)
    scale = (valid_rows / sampled_valid).reshape(-1, 1)
    return sampled * scale * weight_energy.to(delta.device).reshape(1, -1)


def pack_channel_energy(
    row_channels: torch.Tensor,
    permutation: torch.Tensor,
    channel_tile: int,
) -> torch.Tensor:
    """Pack row/channel energies into physical BK tiles after a permutation."""

    if row_channels.ndim != 2:
        raise ValueError("row_channels must be [row_groups, channels]")
    if channel_tile <= 0:
        raise ValueError("channel_tile must be positive")
    width = row_channels.shape[1]
    if permutation.ndim != 1 or permutation.numel() != width:
        raise ValueError("permutation width mismatch")
    expected = torch.arange(width, device=permutation.device)
    if not torch.equal(torch.sort(permutation.to(torch.long)).values, expected):
        raise ValueError("permutation must be bijective")
    groups = math.ceil(width / channel_tile)
    packed = row_channels.index_select(1, permutation.to(row_channels.device))
    packed = F.pad(packed, (0, groups * channel_tile - width))
    return packed.reshape(row_channels.shape[0], groups, channel_tile).sum(dim=2)


def relative_tile_delta(
    delta_energy: torch.Tensor,
    current_energy: torch.Tensor,
) -> torch.Tensor:
    """Compute per-tile relative Frobenius change."""

    if delta_energy.shape != current_energy.shape:
        raise ValueError("delta/current tile shapes must match")
    return torch.sqrt(
        delta_energy.double() / current_energy.double().clamp_min(1e-30)
    ).float()


def mask_fragmentation(reuse_mask: torch.Tensor) -> dict[str, float]:
    """Describe K-run fragmentation for reused and actively refreshed tiles."""

    if reuse_mask.ndim != 2:
        raise ValueError("reuse_mask must be [row_groups, channel_groups]")

    def run_stats(mask: torch.Tensor) -> tuple[float, float]:
        runs = []
        lengths = []
        for row in mask.detach().cpu().bool().numpy():
            starts = np.logical_and(row, np.logical_not(np.r_[False, row[:-1]]))
            runs.append(int(starts.sum()))
            padded = np.r_[False, row, False].astype(np.int8)
            edges = np.diff(padded)
            begin = np.flatnonzero(edges == 1)
            end = np.flatnonzero(edges == -1)
            lengths.extend((end - begin).tolist())
        return float(np.mean(runs)), float(np.mean(lengths) if lengths else 0.0)

    reuse_runs, reuse_length = run_stats(reuse_mask)
    active_runs, active_length = run_stats(torch.logical_not(reuse_mask))
    prefix_lengths = []
    for row in reuse_mask.detach().cpu().bool().numpy():
        false_positions = np.flatnonzero(np.logical_not(row))
        prefix_lengths.append(int(false_positions[0]) if false_positions.size else len(row))
    return {
        "reuse_runs_mean": reuse_runs,
        "reuse_run_length_mean": reuse_length,
        "active_runs_mean": active_runs,
        "active_run_length_mean": active_length,
        "reuse_prefix_fraction_mean": float(
            np.mean(prefix_lengths) / reuse_mask.shape[1]
        ),
    }


def hybrid_weight_grid(step: float = 0.25) -> tuple[tuple[float, float, float], ...]:
    """Return all non-negative prior/previous/sampled weights summing to one."""

    if step <= 0 or step > 1:
        raise ValueError("step must be in (0, 1]")
    denominator = round(1.0 / step)
    if not math.isclose(denominator * step, 1.0):
        raise ValueError("step must evenly divide one")
    values = []
    for prior, previous, sampled in itertools.product(
        range(denominator + 1), repeat=3
    ):
        if prior + previous + sampled == denominator:
            values.append(
                (
                    prior / denominator,
                    previous / denominator,
                    sampled / denominator,
                )
            )
    return tuple(values)


def hybrid_scores(
    prior: torch.Tensor,
    previous: torch.Tensor,
    sampled: torch.Tensor,
    weights: tuple[float, float, float],
) -> torch.Tensor:
    """Combine normalized causal predictors with fixed calibration weights."""

    if prior.shape != previous.shape or prior.shape != sampled.shape:
        raise ValueError("hybrid input shapes must match")
    if any(value < 0 for value in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError("hybrid weights must be non-negative and sum to one")
    return (
        weights[0] * normalize_rows(prior)
        + weights[1] * normalize_rows(previous)
        + weights[2] * normalize_rows(sampled)
    )


class AnchoredActivationStream:
    """Capture one Linear input at Step 0 and compare later denoising steps."""

    def __init__(
        self,
        target: LinearTarget,
        callback: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], None],
        expected_steps: int = 5,
    ):
        self.target = target
        self.callback = callback
        self.expected_steps = expected_steps
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._anchor: torch.Tensor | None = None
        self._calls = 0

    def install(self) -> None:
        if self._handle is not None:
            raise RuntimeError("anchored activation stream is already installed")

        def hook(_module, args):
            current = args[0].detach()
            step = self._calls
            if step == 0:
                self._anchor = current.clone()
            else:
                if self._anchor is None:
                    raise RuntimeError("missing Step-0 activation")
                self.callback(step, current, self._anchor, current - self._anchor)
            self._calls += 1

        self._handle = self.target.module.register_forward_pre_hook(hook)

    def begin_request(self) -> None:
        self._anchor = None
        self._calls = 0

    def end_request(self) -> None:
        if self._calls != self.expected_steps:
            raise RuntimeError(
                f"unexpected denoise call count: {self._calls}, "
                f"expected {self.expected_steps}"
            )

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.begin_request()

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.remove()


class TemporalMotivationStream:
    """Passively stream dense current/previous activations once per input group."""

    def __init__(
        self,
        grouped_targets: Mapping[str, Iterable[LinearTarget]],
        callback: Callable[
            [str, int, torch.Tensor, torch.Tensor, torch.Tensor], None
        ],
        expected_steps: int = 5,
    ):
        self.grouped_targets = {
            group: list(targets) for group, targets in grouped_targets.items()
        }
        self.callback = callback
        self.expected_steps = expected_steps
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._previous: dict[str, torch.Tensor] = {}
        self._calls: defaultdict[str, int] = defaultdict(int)

    def install(self) -> None:
        if self._handles:
            raise RuntimeError("motivation stream is already installed")
        for group, targets in self.grouped_targets.items():
            if not targets:
                continue

            def hook(_module, args, key=group):
                current = args[0].detach()
                call = self._calls[key]
                previous = self._previous.get(key)
                if previous is not None:
                    self.callback(
                        key,
                        call - 1,
                        current,
                        previous,
                        current - previous,
                    )
                self._previous[key] = current.clone()
                self._calls[key] = call + 1

            self._handles.append(
                targets[0].module.register_forward_pre_hook(hook)
            )

    def begin_request(self) -> None:
        self._previous.clear()
        self._calls.clear()

    def end_request(self) -> None:
        incomplete = {
            group: self._calls.get(group, 0)
            for group in self.grouped_targets
            if self._calls.get(group, 0) != self.expected_steps
        }
        if incomplete:
            first = list(incomplete.items())[:5]
            raise RuntimeError(f"unexpected denoise call counts: {first}")

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.begin_request()

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.remove()
