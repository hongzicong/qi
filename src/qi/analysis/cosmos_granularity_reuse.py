"""Dense-trace oracle for temporal activation reuse at multiple granularities.

This module is a quality and arithmetic-accounting reference. Except for an
exact whole-Linear reuse fast path, replay uses dense ``F.linear`` on a
zero-filled delta; it is not a sparse kernel and its wall time must not be
interpreted as a speedup.
"""

from __future__ import annotations

import types
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Literal, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from qi.analysis.cosmos_activation_tiles import (
    LinearTarget,
    discover_linear_targets,
    role_manifest,
)


Granularity = Literal["linear_call", "token", "tile", "element"]

TIME_VARYING_ROLES = {
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
}


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def post_warmup_refresh_ratio(
    total_compute_ratio: float,
    denoising_steps: int = 5,
) -> float:
    """Convert a full-request ratio to the ratio used after dense step zero."""

    if denoising_steps < 2:
        raise ValueError("denoising_steps must be at least two")
    minimum = 1.0 / denoising_steps
    if not minimum <= total_compute_ratio <= 1.0:
        raise ValueError(
            "total_compute_ratio must be in "
            f"[{minimum}, 1] when step zero is dense"
        )
    return (denoising_steps * total_compute_ratio - 1.0) / (
        denoising_steps - 1
    )


def scheduled_keep_count(
    unit_count: int,
    total_compute_ratio: float,
    denoise_step: int,
    denoising_steps: int = 5,
) -> int:
    """Largest-remainder schedule whose total matches the full-request budget."""

    if unit_count < 0:
        raise ValueError("unit_count must be non-negative")
    if not 0 <= denoise_step < denoising_steps:
        raise ValueError("denoise_step is outside the denoising schedule")
    if denoise_step == 0:
        return unit_count
    ratio = post_warmup_refresh_ratio(total_compute_ratio, denoising_steps)
    transitions = denoising_steps - 1
    selected_total = int(round(ratio * transitions * unit_count))
    base, extra = divmod(selected_total, transitions)
    return min(unit_count, base + int(denoise_step <= extra))


def post_warmup_scheduled_keep_count(
    unit_count: int,
    post_warmup_reuse_ratio: float,
    denoise_step: int,
    denoising_steps: int = 5,
) -> int:
    """Refresh a fixed fraction independently in every post-warmup step."""

    if unit_count < 0:
        raise ValueError("unit_count must be non-negative")
    if not 0.0 <= post_warmup_reuse_ratio <= 1.0:
        raise ValueError("post_warmup_reuse_ratio must be in [0, 1]")
    if not 0 <= denoise_step < denoising_steps:
        raise ValueError("denoise_step is outside the denoising schedule")
    if denoise_step == 0:
        return unit_count
    refresh_ratio = 1.0 - post_warmup_reuse_ratio
    return min(unit_count, int(np.floor(refresh_ratio * unit_count + 0.5)))


@dataclass(frozen=True)
class GranularityReuseSpec:
    granularity: Granularity
    total_compute_ratio: float | None = None
    row_tile: int = 128
    channel_tile: int = 128
    denoising_steps: int = 5
    calls_per_denoising_step: int = 1
    post_warmup_reuse_ratio: float | None = None

    def validate(self) -> None:
        if self.granularity not in {"linear_call", "token", "tile", "element"}:
            raise ValueError(f"unsupported granularity: {self.granularity}")
        specified = sum(
            value is not None
            for value in (
                self.total_compute_ratio,
                self.post_warmup_reuse_ratio,
            )
        )
        if specified != 1:
            raise ValueError(
                "specify exactly one of total_compute_ratio or "
                "post_warmup_reuse_ratio"
            )
        if self.total_compute_ratio is not None:
            post_warmup_refresh_ratio(
                self.total_compute_ratio,
                self.denoising_steps,
            )
        elif not 0.0 <= float(self.post_warmup_reuse_ratio) <= 1.0:
            raise ValueError("post_warmup_reuse_ratio must be in [0, 1]")
        if self.row_tile <= 0 or self.channel_tile <= 0:
            raise ValueError("tile dimensions must be positive")
        if self.calls_per_denoising_step <= 0:
            raise ValueError("calls_per_denoising_step must be positive")

    @property
    def budget_mode(self) -> str:
        return (
            "post_warmup_reuse"
            if self.post_warmup_reuse_ratio is not None
            else "full_request_compute"
        )

    @property
    def target_post_warmup_refresh_ratio(self) -> float:
        if self.post_warmup_reuse_ratio is not None:
            return 1.0 - self.post_warmup_reuse_ratio
        return post_warmup_refresh_ratio(
            float(self.total_compute_ratio),
            self.denoising_steps,
        )

    @property
    def target_post_warmup_reuse_ratio(self) -> float:
        return 1.0 - self.target_post_warmup_refresh_ratio

    @property
    def target_full_request_compute_ratio(self) -> float:
        if self.total_compute_ratio is not None:
            return self.total_compute_ratio
        return (
            1.0
            + (self.denoising_steps - 1)
            * self.target_post_warmup_refresh_ratio
        ) / self.denoising_steps

    def keep_count(self, unit_count: int, denoise_step: int) -> int:
        if self.post_warmup_reuse_ratio is not None:
            return post_warmup_scheduled_keep_count(
                unit_count,
                self.post_warmup_reuse_ratio,
                denoise_step,
                self.denoising_steps,
            )
        return scheduled_keep_count(
            unit_count,
            float(self.total_compute_ratio),
            denoise_step,
            self.denoising_steps,
        )


@dataclass(frozen=True)
class PackedMask:
    shape: tuple[int, ...]
    packed: np.ndarray
    selected_units: int
    unit_count: int
    selected_elements: int
    logical_elements: int
    physical_selected_elements: int
    device_mask: torch.Tensor | None = None

    @classmethod
    def from_bool(
        cls,
        mask: torch.Tensor,
        *,
        selected_elements: int | None = None,
        logical_elements: int | None = None,
        physical_selected_elements: int | None = None,
        keep_on_device: bool = False,
        selected_units_override: int | None = None,
    ) -> "PackedMask":
        detached = mask.detach().to(dtype=torch.bool)
        selected_units = (
            int(detached.sum().item())
            if selected_units_override is None
            else int(selected_units_override)
        )
        unit_count = detached.numel()
        logical = int(unit_count if logical_elements is None else logical_elements)
        selected = int(selected_units if selected_elements is None else selected_elements)
        physical = int(
            selected
            if physical_selected_elements is None
            else physical_selected_elements
        )
        return cls(
            shape=tuple(detached.shape),
            packed=(
                np.empty(0, dtype=np.uint8)
                if keep_on_device
                else np.packbits(
                    detached.to(device="cpu").reshape(-1).numpy(),
                    bitorder="little",
                )
            ),
            selected_units=selected_units,
            unit_count=unit_count,
            selected_elements=selected,
            logical_elements=logical,
            physical_selected_elements=physical,
            device_mask=detached if keep_on_device else None,
        )

    def unpack(self, device: torch.device | str) -> torch.Tensor:
        if self.device_mask is not None:
            return self.device_mask.reshape(self.shape).to(device=device)
        requested_device = torch.device(device)
        if requested_device.type == "cuda":
            # Transfer the bit-packed representation (8x smaller than a bool
            # mask) and unpack on GPU. This is essential for Nano element
            # masks: CPU np.unpackbits followed by a dense H2D copy otherwise
            # dominates each quality-only replay.
            packed = torch.from_numpy(self.packed).to(device=requested_device)
            shifts = torch.arange(8, device=requested_device, dtype=torch.uint8)
            flat = ((packed[:, None] >> shifts[None, :]) & 1).reshape(-1)
            return flat[: self.unit_count].to(dtype=torch.bool).reshape(self.shape)
        flat = np.unpackbits(
            self.packed,
            count=self.unit_count,
            bitorder="little",
        ).astype(np.bool_, copy=False)
        return torch.from_numpy(flat.copy()).reshape(self.shape).to(device=device)


@dataclass(frozen=True)
class GranularityReusePlan:
    spec: GranularityReuseSpec
    masks: Mapping[tuple[str, int], PackedMask]
    dense_logical_flops: int
    planned_logical_flops: int
    planned_physical_flops: int
    target_groups: int
    target_modules: int

    @property
    def planned_compute_ratio(self) -> float:
        if not self.dense_logical_flops:
            return 0.0
        return self.planned_logical_flops / self.dense_logical_flops


def _exact_top_mask(scores: torch.Tensor, keep: int) -> torch.Tensor:
    """Return an exact top-k mask, selecting the smaller kept/dropped index set."""

    flat = scores.reshape(-1)
    count = flat.numel()
    keep = min(count, max(0, int(keep)))
    if keep == 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if keep == count:
        return torch.ones_like(scores, dtype=torch.bool)
    if keep <= count - keep:
        indices = torch.topk(flat, keep, largest=True, sorted=False).indices
        selected = torch.zeros_like(flat, dtype=torch.bool)
        selected[indices] = True
    else:
        drop = count - keep
        indices = torch.topk(flat, drop, largest=False, sorted=False).indices
        selected = torch.ones_like(flat, dtype=torch.bool)
        selected[indices] = False
    return selected.reshape_as(scores)


def _flat_shape(value: torch.Tensor) -> tuple[int, int]:
    if value.ndim < 2:
        raise ValueError("Linear input must have at least two dimensions")
    width = int(value.shape[-1])
    return value.numel() // width, width


def _tile_scores(
    element_scores: torch.Tensor,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    rows, width = element_scores.shape
    padded_rows = _ceil_div(rows, row_tile) * row_tile
    padded_width = _ceil_div(width, channel_tile) * channel_tile
    padded = F.pad(
        element_scores,
        (0, padded_width - width, 0, padded_rows - rows),
    )
    return (
        padded.reshape(
            padded_rows // row_tile,
            row_tile,
            padded_width // channel_tile,
            channel_tile,
        )
        .sum(dim=(1, 3))
    )


def _tile_element_count_matrix(
    tile_shape: tuple[int, int],
    rows: int,
    width: int,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    row_sizes = torch.full(
        (tile_shape[0],),
        row_tile,
        dtype=torch.int64,
    )
    channel_sizes = torch.full(
        (tile_shape[1],),
        channel_tile,
        dtype=torch.int64,
    )
    row_sizes[-1] = rows - row_tile * (tile_shape[0] - 1)
    channel_sizes[-1] = width - channel_tile * (tile_shape[1] - 1)
    return row_sizes[:, None] * channel_sizes[None, :]


def _tile_selected_element_count(
    selected: torch.Tensor,
    rows: int,
    width: int,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    counts = _tile_element_count_matrix(
        tuple(selected.shape),
        rows,
        width,
        row_tile,
        channel_tile,
    ).to(device=selected.device)
    return counts[selected].sum()


def expand_packed_mask(
    packed: PackedMask,
    granularity: Granularity,
    rows: int,
    width: int,
    row_tile: int,
    channel_tile: int,
    device: torch.device | str,
) -> torch.Tensor:
    mask = packed.unpack(device)
    if granularity == "linear_call":
        return mask.reshape(1, 1).expand(rows, width)
    if granularity == "token":
        return mask.reshape(rows, 1).expand(rows, width)
    if granularity == "element":
        return mask.reshape(rows, width)
    if granularity == "tile":
        return (
            mask[:, :, None, None]
            .expand(-1, -1, row_tile, channel_tile)
            .permute(0, 2, 1, 3)
            .reshape(mask.shape[0] * row_tile, mask.shape[1] * channel_tile)
        )[:rows, :width]
    raise AssertionError(granularity)


class DenseTraceGranularityController:
    """Patch Cosmos Linear modules for dense planning and causal replay."""

    def __init__(
        self,
        spec: GranularityReuseSpec,
        *,
        trace_specs: tuple[GranularityReuseSpec, ...] | None = None,
        quality_only_dense_replay: bool = False,
        keep_masks_on_device: bool = True,
    ):
        spec.validate()
        requested_specs = tuple(trace_specs or (spec,))
        if not requested_specs:
            raise ValueError("trace_specs must not be empty")
        reference_key = (
            spec.granularity,
            spec.row_tile,
            spec.channel_tile,
            spec.denoising_steps,
            spec.calls_per_denoising_step,
        )
        for candidate in requested_specs:
            candidate.validate()
            shape_key = (
                candidate.granularity,
                candidate.row_tile,
                candidate.channel_tile,
                candidate.denoising_steps,
                candidate.calls_per_denoising_step,
            )
            if shape_key != reference_key:
                raise ValueError(
                    "multi-budget trace specs must share granularity, tile shape, "
                    "and denoising step count"
                )
        self.spec = spec
        self._trace_specs = requested_specs
        self.quality_only_dense_replay = bool(quality_only_dense_replay)
        self.keep_masks_on_device = bool(keep_masks_on_device)
        self.mode: Literal["disabled", "trace", "replay"] = "disabled"
        self.targets: list[LinearTarget] = []
        self._original_forwards: dict[nn.Linear, Callable] = {}
        self._group_targets: dict[str, list[LinearTarget]] = {}
        self._group_roles: dict[str, str] = {}
        self._weight_scores: dict[str, torch.Tensor] = {}
        self._group_out_features: dict[str, int] = {}
        self._call_counts: Counter = Counter()
        self._trace_previous: dict[tuple[str, int], torch.Tensor] = {}
        self._trace_masks: dict[tuple[str, int], PackedMask] = {}
        self._trace_masks_by_spec: list[dict[tuple[str, int], PackedMask]] = [
            self._trace_masks,
            *({} for _ in requested_specs[1:]),
        ]
        self._linear_scores: defaultdict[
            tuple[str, int], list[tuple[str, torch.Tensor]]
        ] = defaultdict(list)
        self._batched_scores: defaultdict[
            tuple[str, int],
            list[tuple[str, torch.Tensor, int, int]],
        ] = defaultdict(list)
        self._dense_group_flops: dict[tuple[str, int], int] = {}
        self._plan: GranularityReusePlan | None = None
        self._activation_states: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}
        self._output_states: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}
        self._shared_replay_delta: dict[
            tuple[str, int], tuple[torch.Tensor | None, torch.Tensor]
        ] = {}
        self._replay_rows: list[dict] = []
        self._recorded_replay_keys: set[tuple[str, int]] = set()

    @staticmethod
    def _group_key(target: LinearTarget) -> str:
        return target.shared_group or target.name

    def _logical_step(self, model_call_index: int) -> int:
        return model_call_index // self.spec.calls_per_denoising_step

    def _guidance_lane(self, model_call_index: int) -> int:
        return model_call_index % self.spec.calls_per_denoising_step

    def install(self, model: nn.Module) -> dict:
        """Install the default Cosmos target set discovered from ``model``."""

        return self.install_targets(
            target
            for target in discover_linear_targets(model)
            if target.role in TIME_VARYING_ROLES
        )

    def install_targets(self, targets) -> dict:
        """Install an explicit homogeneous-role Linear target set.

        Analysis adapters for other model families may provide their own
        ``LinearTarget`` list while reusing the same dense-trace oracle. A
        role is also an allocation pool, so groups sharing a role must have
        equal unit cost within that pool.
        """

        if self._original_forwards:
            raise RuntimeError("granularity controller is already installed")
        self.targets = list(targets)
        if not self.targets:
            raise ValueError("granularity controller requires at least one target")
        groups: defaultdict[str, list[LinearTarget]] = defaultdict(list)
        for target in self.targets:
            groups[self._group_key(target)].append(target)
        self._group_targets = dict(groups)

        for group, targets in self._group_targets.items():
            roles = {target.role for target in targets}
            widths = {target.module.in_features for target in targets}
            if len(roles) != 1 or len(widths) != 1:
                raise ValueError(f"incompatible shared Linear group: {group}")
            self._group_roles[group] = roles.pop()
            self._group_out_features[group] = sum(
                target.module.out_features for target in targets
            )
            self._weight_scores[group] = torch.stack(
                [
                    target.module.weight.detach().float().square().sum(dim=0)
                    for target in targets
                ]
            ).sum(dim=0)

        for target in self.targets:
            module = target.module
            self._original_forwards[module] = module.forward

            def patched(this: nn.Linear, value: torch.Tensor, _target=target):
                return self._forward(_target, value)

            module.forward = types.MethodType(patched, module)
        manifest = role_manifest(self.targets)
        manifest["target_shared_group_count"] = len(self._group_targets)
        return manifest

    def _reset_runtime(self) -> None:
        self._call_counts.clear()
        self._activation_states.clear()
        self._output_states.clear()
        self._shared_replay_delta.clear()
        self._replay_rows.clear()
        self._recorded_replay_keys.clear()

    def begin_trace(self) -> None:
        self.spec = self._trace_specs[0]
        self.mode = "trace"
        self._reset_runtime()
        self._trace_previous.clear()
        for masks in self._trace_masks_by_spec:
            masks.clear()
        self._linear_scores.clear()
        self._batched_scores.clear()
        self._dense_group_flops.clear()
        self._plan = None

    def begin_replay(self, plan: GranularityReusePlan | None = None) -> None:
        if plan is not None:
            self._plan = plan
        if self._plan is None:
            raise RuntimeError("replay requires a finalized trace plan")
        self.spec = self._plan.spec
        self.mode = "replay"
        self._reset_runtime()
        self._trace_previous.clear()

    def disable(self) -> None:
        self.mode = "disabled"
        self._reset_runtime()
        self._trace_previous.clear()

    def end_query(self) -> None:
        """Release the dense-oracle plan after its metrics have been recorded."""
        self.disable()
        for masks in self._trace_masks_by_spec:
            masks.clear()
        self._linear_scores.clear()
        self._batched_scores.clear()
        self._dense_group_flops.clear()
        self._plan = None

    def _score_and_pack(
        self,
        group: str,
        step: int,
        value: torch.Tensor,
        previous: torch.Tensor,
    ) -> PackedMask | None:
        rows, width = _flat_shape(value)
        delta = value.reshape(rows, width) - previous.reshape(rows, width)
        weight_scores = self._weight_scores[group].to(device=value.device)
        granularity = self.spec.granularity
        if granularity == "linear_call":
            self._linear_scores[(self._group_roles[group], step)].append(
                (
                    group,
                    (
                        delta.float().square().sum(dim=0)
                        * weight_scores
                    ).sum(),
                )
            )
            return None
        element_scores = (
            delta.float().square() * weight_scores.reshape(1, width)
        )
        if granularity == "token":
            scores = element_scores.sum(dim=1)
        elif granularity == "element":
            scores = element_scores
        else:
            scores = _tile_scores(
                element_scores,
                self.spec.row_tile,
                self.spec.channel_tile,
            )
        key = (self._group_roles[group], step)
        records = self._batched_scores[key]
        records.append((group, scores, rows, width))
        expected = sum(
            role == key[0] for role in self._group_roles.values()
        )
        if len(records) == expected:
            self._finalize_batched_scores(key)
        return None

    def _select_batched_units(
        self,
        flat_scores: torch.Tensor,
        records: list[tuple[str, torch.Tensor, int, int]],
        key: tuple[str, int],
        spec: GranularityReuseSpec,
    ) -> torch.Tensor:
        if spec.granularity != "tile":
            return _exact_top_mask(
                flat_scores,
                spec.keep_count(
                    flat_scores.numel(),
                    key[1] // spec.calls_per_denoising_step,
                ),
            )
        flat_costs = torch.cat(
            [
                _tile_element_count_matrix(
                    tuple(scores.shape),
                    rows,
                    width,
                    spec.row_tile,
                    spec.channel_tile,
                ).reshape(-1)
                for _group, scores, rows, width in records
            ]
        ).to(device=flat_scores.device)
        target_cost = spec.keep_count(
            int(flat_costs.sum().item()),
            key[1] // spec.calls_per_denoising_step,
        )
        order = torch.argsort(
            flat_scores / flat_costs.to(dtype=flat_scores.dtype), descending=True
        )
        cumulative = torch.cumsum(flat_costs[order], dim=0)
        target = torch.tensor(
            target_cost, device=cumulative.device, dtype=cumulative.dtype
        )
        within = torch.searchsorted(cumulative, target, right=True)
        below = torch.where(
            within == 0,
            torch.zeros_like(target),
            cumulative[(within - 1).clamp(min=0)],
        )
        has_above = within < order.numel()
        above = cumulative[within.clamp(max=order.numel() - 1)]
        round_up = has_above & (
            torch.abs(above - target) < torch.abs(target - below)
        )
        choose = within + round_up.to(dtype=within.dtype)
        selected = torch.zeros_like(flat_scores, dtype=torch.bool)
        selected[order] = torch.arange(order.numel(), device=order.device) < choose
        return selected

    def _pack_batched_selection(
        self,
        records: list[tuple[str, torch.Tensor, int, int]],
        selected: torch.Tensor,
        spec: GranularityReuseSpec,
        destination: dict[tuple[str, int], PackedMask],
        step: int,
    ) -> None:
        offset = 0
        selected_by_group = []
        for _group, scores, _rows, _width in records:
            count = scores.numel()
            selected_by_group.append(
                selected[offset : offset + count].reshape_as(scores)
            )
            offset += count
        if spec.granularity == "tile":
            selected_statistics = (
                torch.stack(
                    [
                        torch.stack(
                            (
                                mask.sum(dtype=torch.int64),
                                _tile_selected_element_count(
                                    mask,
                                    rows,
                                    width,
                                    spec.row_tile,
                                    spec.channel_tile,
                                ),
                            )
                        )
                        for (_group, _scores, rows, width), mask in zip(
                            records, selected_by_group
                        )
                    ]
                )
                .to(device="cpu")
                .tolist()
            )
        else:
            selected_statistics = [
                [count, count]
                for count in (
                    torch.stack(
                        [mask.sum(dtype=torch.int64) for mask in selected_by_group]
                    )
                    .to(device="cpu")
                    .tolist()
                )
            ]
        for (
            (group, _scores, rows, width),
            group_selected,
            (selected_units, selected_elements),
        ) in zip(records, selected_by_group, selected_statistics):
            if spec.granularity == "token":
                packed = PackedMask.from_bool(
                    group_selected,
                    selected_elements=selected_units * width,
                    logical_elements=rows * width,
                    selected_units_override=selected_units,
                )
            elif spec.granularity == "element":
                packed = PackedMask.from_bool(
                    group_selected,
                    selected_elements=selected_units,
                    logical_elements=rows * width,
                    keep_on_device=self.keep_masks_on_device,
                    selected_units_override=selected_units,
                )
            else:
                packed = PackedMask.from_bool(
                    group_selected,
                    selected_elements=selected_elements,
                    logical_elements=rows * width,
                    physical_selected_elements=(
                        selected_units * spec.row_tile * spec.channel_tile
                    ),
                    keep_on_device=self.keep_masks_on_device,
                    selected_units_override=selected_units,
                )
            destination[(group, step)] = packed

    def _finalize_batched_scores(self, key: tuple[str, int]) -> None:
        """Select every requested budget from one role-wide score vector."""

        records = self._batched_scores.pop(key)
        flat_scores = torch.cat([record[1].reshape(-1) for record in records])
        for spec, destination in zip(
            self._trace_specs, self._trace_masks_by_spec
        ):
            selected = self._select_batched_units(
                flat_scores, records, key, spec
            )
            self._pack_batched_selection(
                records, selected, spec, destination, key[1]
            )

    def _trace_forward(
        self,
        target: LinearTarget,
        value: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        group = self._group_key(target)
        group_step = (group, step)
        lane = self._guidance_lane(step)
        state_key = (group, lane)
        rows, width = _flat_shape(value)
        if group_step not in self._dense_group_flops:
            self._dense_group_flops[group_step] = (
                2 * rows * width * self._group_out_features[group]
            )
            previous = self._trace_previous.get(state_key)
            if self._logical_step(step) == 0 or previous is None:
                self._trace_previous[state_key] = value.detach()
            else:
                packed = self._score_and_pack(group, step, value, previous)
                if packed is not None:
                    self._trace_masks[group_step] = packed
                self._trace_previous[state_key] = value.detach()
        return F.linear(value, target.module.weight, target.module.bias)

    def finalize_traces(self) -> tuple[GranularityReusePlan, ...]:
        """Finalize all budgets requested from the shared dense trace."""

        if self._batched_scores:
            incomplete = {
                f"{role}:step{step}": len(records)
                for (role, step), records in self._batched_scores.items()
            }
            raise RuntimeError(f"incomplete batched oracle scores: {incomplete}")
        total_calls = (
            self.spec.denoising_steps * self.spec.calls_per_denoising_step
        )
        expected_steps = set(range(total_calls))
        for group in self._group_targets:
            observed = {
                step for candidate, step in self._dense_group_flops if candidate == group
            }
            if observed != expected_steps:
                raise RuntimeError(
                    f"group {group} observed denoising steps {sorted(observed)}, "
                    f"expected {sorted(expected_steps)}"
                )

        if self.spec.granularity == "linear_call":
            for (role, step), values in self._linear_scores.items():
                numeric_scores = (
                    torch.stack([score for _group, score in values])
                    .to(device="cpu")
                    .tolist()
                )
                values = sorted(
                    [
                        (group, float(score))
                        for (group, _tensor), score in zip(
                            values, numeric_scores
                        )
                    ],
                    key=lambda item: (-item[1], item[0]),
                )
                for spec, destination in zip(
                    self._trace_specs, self._trace_masks_by_spec
                ):
                    keep = spec.keep_count(
                        len(values), step // spec.calls_per_denoising_step
                    )
                    selected_groups = {
                        group for group, _score in values[:keep]
                    }
                    for group, _score in values:
                        mask = torch.tensor(
                            [group in selected_groups], dtype=torch.bool
                        )
                        rows_width = self._dense_group_flops[(group, step)] // (
                            2 * self._group_out_features[group]
                        )
                        destination[(group, step)] = PackedMask.from_bool(
                            mask,
                            selected_elements=(
                                rows_width if group in selected_groups else 0
                            ),
                            logical_elements=rows_width,
                        )

        warmup_calls = self.spec.calls_per_denoising_step
        expected_masks = len(self._group_targets) * (total_calls - warmup_calls)
        for index, masks in enumerate(self._trace_masks_by_spec):
            if len(masks) != expected_masks:
                raise RuntimeError(
                    f"trace budget {index} produced {len(masks)} masks, "
                    f"expected {expected_masks}"
                )
        dense_flops = sum(self._dense_group_flops.values())
        warmup_flops = sum(
            self._dense_group_flops[(group, call_index)]
            for group in self._group_targets
            for call_index in range(warmup_calls)
        )
        plans = []
        for spec, masks in zip(self._trace_specs, self._trace_masks_by_spec):
            planned = warmup_flops
            planned_physical = warmup_flops
            for (group, _step), mask in masks.items():
                out_features = self._group_out_features[group]
                planned += 2 * mask.selected_elements * out_features
                planned_physical += (
                    2 * mask.physical_selected_elements * out_features
                )
            plans.append(
                GranularityReusePlan(
                    spec=spec,
                    masks=dict(masks),
                    dense_logical_flops=int(dense_flops),
                    planned_logical_flops=int(planned),
                    planned_physical_flops=int(planned_physical),
                    target_groups=len(self._group_targets),
                    target_modules=len(self.targets),
                )
            )
        self._plan = plans[0]
        self._trace_previous.clear()
        self.mode = "disabled"
        return tuple(plans)

    def finalize_trace(self) -> GranularityReusePlan:
        """Finalize the first budget for backward-compatible callers."""

        return self.finalize_traces()[0]

    def _record_replay(
        self,
        group: str,
        step: int,
        mode: str,
        mask: PackedMask | None,
    ) -> None:
        full_flops = self._dense_group_flops[(group, step)]
        if mask is None:
            logical = full_flops
            physical = full_flops
            selected_units = 1
            unit_count = 1
        else:
            out_features = self._group_out_features[group]
            logical = 2 * mask.selected_elements * out_features
            physical = 2 * mask.physical_selected_elements * out_features
            selected_units = mask.selected_units
            unit_count = mask.unit_count
        self._replay_rows.append(
            {
                "group": group,
                "role": self._group_roles[group],
                "denoise_step": self._logical_step(step),
                "model_call_index": step,
                "guidance_lane": self._guidance_lane(step),
                "mode": mode,
                "granularity": self.spec.granularity,
                "dense_logical_flops": int(full_flops),
                "refreshed_logical_flops": int(logical),
                "refreshed_physical_flops": int(physical),
                "selected_units": int(selected_units),
                "unit_count": int(unit_count),
            }
        )
        self._recorded_replay_keys.add((group, step))

    def _replay_forward(
        self,
        target: LinearTarget,
        value: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        if self._plan is None:
            raise RuntimeError("missing replay plan")
        group = self._group_key(target)
        group_step = (group, step)
        lane = self._guidance_lane(step)
        activation_key = (group, lane)
        output_key = (target.name, lane)
        rows, width = _flat_shape(value)
        activation_state = self._activation_states.get(activation_key)
        output_state = self._output_states.get(output_key)
        if (
            self._logical_step(step) == 0
            or activation_state is None
            or (output_state is None and not self.quality_only_dense_replay)
        ):
            output = F.linear(value, target.module.weight, target.module.bias)
            self._activation_states[activation_key] = (value.detach(), step)
            if not self.quality_only_dense_replay:
                self._output_states[output_key] = (output.detach(), step)
            if group_step not in self._recorded_replay_keys:
                self._record_replay(group, step, "dense_warmup", None)
            return output

        packed = self._plan.masks[group_step]
        shared = self._shared_replay_delta.get(group_step)
        if shared is None:
            cached = activation_state[0].reshape(rows, width)
            if not packed.selected_elements:
                refreshed_delta = None
                approximation = activation_state[0]
                self._activation_states[activation_key] = (approximation, step)
            else:
                delta = value.reshape(rows, width) - cached
                if self.spec.granularity == "linear_call":
                    # The only non-empty Linear-call mask is all ones.
                    refreshed_delta = delta.reshape_as(value)
                else:
                    flat_mask = expand_packed_mask(
                        packed,
                        self.spec.granularity,
                        rows,
                        width,
                        self.spec.row_tile,
                        self.spec.channel_tile,
                        value.device,
                    )
                    refreshed_delta = (delta * flat_mask).reshape_as(value)
                approximation = (
                    cached + refreshed_delta.reshape(rows, width)
                ).reshape_as(value)
                # approximation is a fresh tensor used only as controller
                # state; it is never returned to downstream model code.
                self._activation_states[activation_key] = (
                    approximation.detach(),
                    step,
                )
            self._shared_replay_delta[group_step] = (
                refreshed_delta,
                approximation,
            )
            self._record_replay(group, step, "delta_replay", packed)
        else:
            refreshed_delta, approximation = shared

        if self.quality_only_dense_replay:
            # Quality-only experiments need the exact output induced by the
            # approximated activation, but do not claim sparse wall-clock
            # speedup. Recomputing the dense projection avoids retaining one
            # enormous output cache per Linear target (particularly important
            # for Nano's two CFG lanes) while preserving the same activation
            # approximation and theoretical FLOP accounting.
            output = F.linear(
                approximation,
                target.module.weight,
                target.module.bias,
            )
        elif refreshed_delta is None:
            # When no unit in a whole group is selected, refreshed_delta is
            # identically zero at every granularity. Cached + Linear(0,
            # bias=None) is exactly cached, so avoid a deliberately empty GEMM.
            output = output_state[0]
        else:
            output = output_state[0] + F.linear(
                refreshed_delta,
                target.module.weight,
                bias=None,
            )
        if not self.quality_only_dense_replay:
            if refreshed_delta is None:
                self._output_states[output_key] = (output_state[0], step)
            else:
                self._output_states[output_key] = (output.detach(), step)
        return output

    def _forward(self, target: LinearTarget, value: torch.Tensor) -> torch.Tensor:
        step = self._call_counts[target.name]
        self._call_counts[target.name] += 1
        if self.mode == "trace":
            return self._trace_forward(target, value, step)
        if self.mode == "replay":
            return self._replay_forward(target, value, step)
        return F.linear(value, target.module.weight, target.module.bias)

    def replay_rows(self) -> list[dict]:
        return [dict(row) for row in self._replay_rows]

    def replay_summary(self) -> dict:
        if not self._replay_rows:
            return {"forward_group_count": 0}
        dense = sum(row["dense_logical_flops"] for row in self._replay_rows)
        logical = sum(row["refreshed_logical_flops"] for row in self._replay_rows)
        physical = sum(row["refreshed_physical_flops"] for row in self._replay_rows)
        post_rows = [
            row for row in self._replay_rows if int(row["denoise_step"]) > 0
        ]
        post_dense = sum(row["dense_logical_flops"] for row in post_rows)
        post_logical = sum(row["refreshed_logical_flops"] for row in post_rows)
        post_physical = sum(row["refreshed_physical_flops"] for row in post_rows)
        by_role = {}
        for role in sorted({row["role"] for row in self._replay_rows}):
            rows = [row for row in self._replay_rows if row["role"] == role]
            role_dense = sum(row["dense_logical_flops"] for row in rows)
            role_logical = sum(row["refreshed_logical_flops"] for row in rows)
            by_role[role] = {
                "dense_logical_flops": int(role_dense),
                "refreshed_logical_flops": int(role_logical),
                "compute_ratio": role_logical / role_dense,
            }
        return {
            "forward_group_count": len(self._replay_rows),
            "granularity": self.spec.granularity,
            "budget_mode": self.spec.budget_mode,
            "target_post_warmup_reuse_ratio": (
                self.spec.target_post_warmup_reuse_ratio
            ),
            "target_post_warmup_refresh_ratio": (
                self.spec.target_post_warmup_refresh_ratio
            ),
            "target_full_request_compute_ratio": (
                self.spec.target_full_request_compute_ratio
            ),
            "dense_logical_flops": int(dense),
            "refreshed_logical_flops": int(logical),
            "refreshed_physical_flops": int(physical),
            "actual_logical_compute_ratio": logical / dense,
            "actual_physical_compute_ratio": physical / dense,
            "post_warmup_dense_logical_flops": int(post_dense),
            "post_warmup_refreshed_logical_flops": int(post_logical),
            "post_warmup_refreshed_physical_flops": int(post_physical),
            "actual_post_warmup_logical_reuse_ratio": 1.0
            - post_logical / post_dense,
            "actual_post_warmup_physical_reuse_ratio": 1.0
            - post_physical / post_dense,
            "by_role": by_role,
        }

    def restore(self) -> None:
        for module, original in self._original_forwards.items():
            module.forward = original
        self._original_forwards.clear()
        self._weight_scores.clear()
        self._group_targets.clear()
        self._group_roles.clear()
        self._group_out_features.clear()
        self.end_query()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.restore()


__all__ = [
    "DenseTraceGranularityController",
    "GranularityReusePlan",
    "GranularityReuseSpec",
    "PackedMask",
    "TIME_VARYING_ROLES",
    "expand_packed_mask",
    "post_warmup_scheduled_keep_count",
    "post_warmup_refresh_ratio",
    "scheduled_keep_count",
]
