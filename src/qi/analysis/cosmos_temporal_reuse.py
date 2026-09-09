"""Temporal input-activation reuse oracle for Cosmos Policy Linear layers.

The reference path keeps a cached activation approximation and Linear output
for each module. On later denoising calls it refreshes selected BM x BK input
tiles and applies only their dense mathematical delta. The implementation still
calls dense F.linear on a zero-filled delta tensor; it is a quality oracle and
work-accounting tool, not a sparse-kernel speedup.
"""

from __future__ import annotations

import math
import types
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from qi.analysis.cosmos_activation_tiles import (
    LinearTarget,
    discover_linear_targets,
    role_manifest,
)


TEMPORAL_DELTA_ROLES = {
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
}
EXACT_CONTEXT_ROLES = {"cross_kv"}
TEMPORAL_SUPPORTED_ROLES = TEMPORAL_DELTA_ROLES | EXACT_CONTEXT_ROLES


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class TemporalReuseSpec:
    """Frozen temporal-reuse policy for one Linear role or module.

    reuse_ratio is the target fraction of BM x BK activation tiles kept stale
    after the dense warm-up. step_reuse_ratios optionally overrides calls
    1, 2, ...; call 0 is always dense.
    """

    role: str
    reuse_ratio: float
    row_tile: int = 128
    channel_tile: int = 32
    scorer: str = "weighted_delta_l2"
    mode: str = "delta"
    step_reuse_ratios: tuple[float, ...] = ()

    def validate(self) -> None:
        if self.role not in TEMPORAL_SUPPORTED_ROLES:
            raise ValueError(f"unsupported temporal-reuse role: {self.role}")
        if not 0.0 <= self.reuse_ratio <= 1.0:
            raise ValueError("reuse_ratio must be in [0, 1]")
        if self.row_tile <= 0 or self.channel_tile <= 0:
            raise ValueError("tile dimensions must be positive")
        if self.scorer not in {"delta_l2", "weighted_delta_l2"}:
            raise ValueError(f"unsupported temporal scorer: {self.scorer}")
        if self.mode not in {"dense", "delta", "exact"}:
            raise ValueError(f"unsupported temporal mode: {self.mode}")
        if self.mode == "exact" and self.role not in EXACT_CONTEXT_ROLES:
            raise ValueError("exact mode is only valid for invariant context roles")
        if any(not 0.0 <= ratio <= 1.0 for ratio in self.step_reuse_ratios):
            raise ValueError("step reuse ratios must be in [0, 1]")

    def ratio_for_step(self, step: int) -> float:
        if step <= 0 or self.mode == "dense":
            return 0.0
        if self.mode == "exact":
            return 1.0
        if not self.step_reuse_ratios:
            return self.reuse_ratio
        index = min(step - 1, len(self.step_reuse_ratios) - 1)
        return self.step_reuse_ratios[index]


@dataclass
class TemporalTileResult:
    approximation: torch.Tensor
    refreshed_delta: torch.Tensor
    refresh_mask: torch.Tensor
    target_reuse_ratio: float
    actual_reuse_ratio: float
    delta_l2_coverage: float
    approximation_relative_l2: float
    physical_tiles: int
    refreshed_tiles: int
    padded_elements: int
    logical_elements: int
    bitmask_bytes: int
    active_index_u16_bytes: int

    def metrics(self) -> dict:
        payload = asdict(self)
        for key in ("approximation", "refreshed_delta", "refresh_mask"):
            payload.pop(key)
        return payload


def _weight_channel_scores(weight: torch.Tensor, channel_tile: int) -> torch.Tensor:
    width = weight.shape[1]
    padded_width = _ceil_div(width, channel_tile) * channel_tile
    scores = weight.detach().float().square().sum(dim=0)
    return F.pad(scores, (0, padded_width - width)).reshape(-1, channel_tile).sum(dim=1)


def refresh_temporal_tiles(
    current: torch.Tensor,
    cached: torch.Tensor,
    spec: TemporalReuseSpec,
    weight: torch.Tensor | None = None,
    reuse_ratio: float | None = None,
    weight_scores: torch.Tensor | None = None,
) -> TemporalTileResult:
    """Refresh the highest-delta BM x BK tiles of a cached activation."""

    spec.validate()
    if current.shape != cached.shape:
        raise ValueError("current and cached activation shapes must match")
    if current.ndim < 2:
        raise ValueError("Linear activation must have at least two dimensions")
    ratio = spec.reuse_ratio if reuse_ratio is None else float(reuse_ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")

    shape = current.shape
    width = shape[-1]
    rows = current.numel() // width
    row_groups = _ceil_div(rows, spec.row_tile)
    channel_groups = _ceil_div(width, spec.channel_tile)
    padded_rows = row_groups * spec.row_tile
    padded_width = channel_groups * spec.channel_tile
    logical_elements = current.numel()

    flat_current = current.reshape(rows, width)
    flat_cached = cached.reshape(rows, width)
    delta = flat_current - flat_cached
    padded_delta = F.pad(delta, (0, padded_width - width, 0, padded_rows - rows))
    tiles = (
        padded_delta.reshape(
            row_groups,
            spec.row_tile,
            channel_groups,
            spec.channel_tile,
        )
        .permute(0, 2, 1, 3)
        .reshape(row_groups, channel_groups, -1)
    )
    scores = tiles.float().square().sum(dim=-1)
    if spec.scorer == "weighted_delta_l2":
        if weight_scores is None and weight is None:
            raise ValueError("weighted_delta_l2 requires a Linear weight")
        if weight_scores is None:
            weight_scores = _weight_channel_scores(weight, spec.channel_tile)
        if weight_scores.numel() != channel_groups:
            raise ValueError("weight score size does not match the channel tile count")
        scores = scores * weight_scores.to(device=scores.device).reshape(1, -1)

    refresh_count = max(
        0,
        min(channel_groups, math.ceil(channel_groups * (1.0 - ratio))),
    )
    if refresh_count == 0:
        selected = torch.zeros_like(scores, dtype=torch.bool)
    elif refresh_count == channel_groups:
        selected = torch.ones_like(scores, dtype=torch.bool)
    else:
        indices = torch.topk(scores, refresh_count, dim=1, sorted=False).indices
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(1, indices, True)

    expanded = (
        selected[:, :, None, None]
        .expand(-1, -1, spec.row_tile, spec.channel_tile)
        .permute(0, 2, 1, 3)
        .reshape(padded_rows, padded_width)
    )
    refreshed_delta = (padded_delta * expanded)[:rows, :width].reshape(shape)
    approximation = cached + refreshed_delta
    total_delta_energy = delta.float().square().sum()
    refreshed_energy = refreshed_delta.float().square().sum()
    coverage = (
        float((refreshed_energy / total_delta_energy).item())
        if total_delta_energy.item()
        else 1.0
    )
    denominator = current.float().square().sum().sqrt().clamp_min(1e-12)
    approximation_error = float(
        ((approximation - current).float().square().sum().sqrt() / denominator).item()
    )
    physical_tiles = selected.numel()
    refreshed_tiles = int(selected.sum().item())
    return TemporalTileResult(
        approximation=approximation,
        refreshed_delta=refreshed_delta,
        refresh_mask=selected,
        target_reuse_ratio=ratio,
        actual_reuse_ratio=1.0 - refreshed_tiles / physical_tiles,
        delta_l2_coverage=coverage,
        approximation_relative_l2=approximation_error,
        physical_tiles=physical_tiles,
        refreshed_tiles=refreshed_tiles,
        padded_elements=padded_rows * padded_width - logical_elements,
        logical_elements=logical_elements,
        bitmask_bytes=row_groups * _ceil_div(channel_groups, 8),
        active_index_u16_bytes=refreshed_tiles * 2,
    )


def refresh_temporal_tiles_static(
    current: torch.Tensor,
    cached: torch.Tensor,
    spec: TemporalReuseSpec,
    stable_order: torch.Tensor,
    reuse_ratio: float | None = None,
) -> TemporalTileResult:
    """Refresh tiles selected by a calibration-frozen stable-to-volatile order."""

    spec.validate()
    if current.shape != cached.shape:
        raise ValueError("current and cached activation shapes must match")
    if current.ndim < 2:
        raise ValueError("Linear activation must have at least two dimensions")
    ratio = spec.reuse_ratio if reuse_ratio is None else float(reuse_ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")

    shape = current.shape
    width = shape[-1]
    rows = current.numel() // width
    row_groups = _ceil_div(rows, spec.row_tile)
    channel_groups = _ceil_div(width, spec.channel_tile)
    if tuple(stable_order.shape) != (row_groups, channel_groups):
        raise ValueError("static tile order shape mismatch")
    expected = torch.arange(channel_groups)
    for row in stable_order.detach().cpu().to(torch.long):
        if not torch.equal(torch.sort(row).values, expected):
            raise ValueError("each static tile order row must be a permutation")

    padded_rows = row_groups * spec.row_tile
    padded_width = channel_groups * spec.channel_tile
    logical_elements = current.numel()
    flat_current = current.reshape(rows, width)
    flat_cached = cached.reshape(rows, width)
    delta = flat_current - flat_cached
    padded_delta = F.pad(delta, (0, padded_width - width, 0, padded_rows - rows))

    reuse_count = max(
        0,
        min(channel_groups, math.floor(channel_groups * ratio + 1e-12)),
    )
    selected = torch.ones(
        (row_groups, channel_groups),
        dtype=torch.bool,
        device=current.device,
    )
    if reuse_count:
        stable = stable_order[:, :reuse_count].to(current.device)
        selected.scatter_(1, stable, False)
    expanded = (
        selected[:, :, None, None]
        .expand(-1, -1, spec.row_tile, spec.channel_tile)
        .permute(0, 2, 1, 3)
        .reshape(padded_rows, padded_width)
    )
    refreshed_delta = (padded_delta * expanded)[:rows, :width].reshape(shape)
    approximation = cached + refreshed_delta
    total_delta_energy = delta.float().square().sum()
    refreshed_energy = refreshed_delta.float().square().sum()
    coverage = (
        float((refreshed_energy / total_delta_energy).item())
        if total_delta_energy.item()
        else 1.0
    )
    denominator = current.float().square().sum().sqrt().clamp_min(1e-12)
    approximation_error = float(
        ((approximation - current).float().square().sum().sqrt() / denominator).item()
    )
    physical_tiles = selected.numel()
    refreshed_tiles = int(selected.sum().item())
    return TemporalTileResult(
        approximation=approximation,
        refreshed_delta=refreshed_delta,
        refresh_mask=selected,
        target_reuse_ratio=ratio,
        actual_reuse_ratio=1.0 - refreshed_tiles / physical_tiles,
        delta_l2_coverage=coverage,
        approximation_relative_l2=approximation_error,
        physical_tiles=physical_tiles,
        refreshed_tiles=refreshed_tiles,
        padded_elements=padded_rows * padded_width - logical_elements,
        logical_elements=logical_elements,
        bitmask_bytes=row_groups * _ceil_div(channel_groups, 8),
        active_index_u16_bytes=refreshed_tiles * 2,
    )


def validate_permutation(permutation: torch.Tensor, width: int) -> None:
    if permutation.ndim != 1 or permutation.numel() != width:
        raise ValueError("permutation width mismatch")
    values = permutation.detach().cpu().to(torch.int64)
    if not torch.equal(torch.sort(values).values, torch.arange(width)):
        raise ValueError("permutation must contain each channel exactly once")


def apply_input_permutation(value: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    validate_permutation(permutation, value.shape[-1])
    return value.index_select(-1, permutation.to(value.device))


def permute_weight_columns(weight: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    validate_permutation(permutation, weight.shape[1])
    return weight.index_select(1, permutation.to(weight.device))


def stability_permutation(signature: torch.Tensor) -> torch.Tensor:
    """Pack channels from temporally stable to volatile."""

    if signature.ndim != 2:
        raise ValueError("signature must be [channels, observations]")
    return torch.argsort(signature.float().mean(dim=1), stable=True)


def cochange_permutation(signature: torch.Tensor) -> torch.Tensor:
    """Cluster channels by the transition on which their change is largest."""

    if signature.ndim != 2:
        raise ValueError("signature must be [channels, observations]")
    if signature.shape[1] == 0:
        return torch.arange(signature.shape[0])
    values = signature.float()
    dominant = values.argmax(dim=1)
    mean_change = values.mean(dim=1)
    order = sorted(
        range(signature.shape[0]),
        key=lambda index: (int(dominant[index]), float(mean_change[index]), index),
    )
    return torch.tensor(order, dtype=torch.long)


class TemporalChannelSignatureCollector:
    """Collect compact per-channel temporal-change signatures."""

    def __init__(self, targets: Iterable[LinearTarget], roles: Iterable[str]):
        role_set = set(roles)
        self.targets = [target for target in targets if target.role in role_set]
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._previous: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._observations: defaultdict[str, list[torch.Tensor]] = defaultdict(list)

    def install(self) -> None:
        if self._handles:
            raise RuntimeError("signature collector is already installed")
        for target in self.targets:

            def hook(_module, args, name=target.name):
                value = args[0].detach()
                flat = value.reshape(-1, value.shape[-1]).float()
                mean = flat.mean(dim=0)
                rms = flat.square().mean(dim=0).sqrt()
                previous = self._previous.get(name)
                if previous is not None:
                    change = (mean - previous[0]).abs() + (rms - previous[1]).abs()
                    self._observations[name].append(change.cpu())
                self._previous[name] = (mean, rms)

            self._handles.append(target.module.register_forward_pre_hook(hook))

    def begin_request(self) -> None:
        self._previous.clear()

    def finalize(self) -> dict[str, torch.Tensor]:
        result = {}
        for name, observations in self._observations.items():
            if observations:
                result[name] = torch.stack(observations, dim=1)
        return result

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._previous.clear()

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.remove()


def grouped_permutations(
    targets: Iterable[LinearTarget],
    signatures: Mapping[str, torch.Tensor],
    mode: str,
) -> dict[str, torch.Tensor]:
    """Build module/shared-group permutations from calibration signatures."""

    if mode not in {"none", "stability", "cochange"}:
        raise ValueError(f"unsupported permutation mode: {mode}")
    if mode == "none":
        return {}
    targets = list(targets)
    by_group: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
    for target in targets:
        signature = signatures.get(target.name)
        if signature is not None:
            by_group[target.shared_group or target.name].append(signature)
    result = {}
    builder = stability_permutation if mode == "stability" else cochange_permutation
    for group, values in by_group.items():
        width = values[0].shape[0]
        if any(value.shape[0] != width for value in values):
            raise ValueError(f"shared permutation width mismatch for {group}")
        observations = min(value.shape[1] for value in values)
        merged = torch.stack([value[:, :observations] for value in values]).mean(dim=0)
        result[group] = builder(merged)
    return result


def _tensor_fingerprint(value: torch.Tensor) -> tuple:
    # Inference tensors deliberately do not expose a version counter. Exact
    # request-local caching remains safe for Cosmos cross-attention because the
    # context tensor is immutable within a request. Ordinary tensors retain the
    # version in the key so in-place mutation invalidates the hit.
    try:
        version = int(value._version)
    except RuntimeError:
        version = None
    return (
        value.data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        str(value.dtype),
        str(value.device),
        version,
    )


def _tile_count(value: torch.Tensor, spec: TemporalReuseSpec) -> tuple[int, int]:
    rows = value.numel() // value.shape[-1]
    row_groups = _ceil_div(rows, spec.row_tile)
    channel_groups = _ceil_div(value.shape[-1], spec.channel_tile)
    return row_groups * channel_groups, row_groups * _ceil_div(channel_groups, 8)


class TemporalActivationReuseController:
    """Request-scoped dense oracle for temporal activation reuse."""

    def __init__(
        self,
        role_specs: Mapping[str, TemporalReuseSpec] | None = None,
        module_specs: Mapping[str, TemporalReuseSpec] | None = None,
        permutations: Mapping[str, torch.Tensor] | None = None,
        static_reuse_orders: Mapping[tuple[str, int], torch.Tensor] | None = None,
        collect_local_error: bool = True,
    ):
        self.role_specs = dict(role_specs or {})
        self.module_specs = dict(module_specs or {})
        self.permutations = dict(permutations or {})
        self.static_reuse_orders = dict(static_reuse_orders or {})
        self.collect_local_error = collect_local_error
        self.enabled = True
        self.targets: list[LinearTarget] = []
        self._original_forwards: dict[nn.Linear, Callable] = {}
        self._original_weights: dict[nn.Linear, nn.Parameter] = {}
        self._call_counts: Counter = Counter()
        self._activation_states: dict[str, tuple[torch.Tensor, int]] = {}
        self._output_states: dict[str, tuple[torch.Tensor, int]] = {}
        self._exact_states: dict[str, tuple[tuple, torch.Tensor, int]] = {}
        self._shared_delta_results: dict[tuple[str, int], TemporalTileResult] = {}
        self._gather_cache: dict[tuple, torch.Tensor] = {}
        self._shared_weights: dict[str, torch.Tensor] = {}
        self._shared_weight_scores: dict[str, torch.Tensor] = {}
        self._request_rows: list[dict] = []

    def _spec_for(self, target: LinearTarget) -> TemporalReuseSpec | None:
        return self.module_specs.get(target.name, self.role_specs.get(target.role))

    def _state_key(self, target: LinearTarget) -> str:
        return target.shared_group or target.name

    def _permutation_for(self, target: LinearTarget) -> torch.Tensor | None:
        return self.permutations.get(target.shared_group or target.name)

    def install(self, model: nn.Module) -> dict:
        if self._original_forwards:
            raise RuntimeError("temporal reuse controller is already installed")
        self.targets = discover_linear_targets(model)
        grouped_targets: defaultdict[str, list[LinearTarget]] = defaultdict(list)
        for target in self.targets:
            spec = self._spec_for(target)
            if spec is None:
                continue
            spec.validate()
            grouped_targets[target.shared_group or target.name].append(target)

        for group, targets in grouped_targets.items():
            specs = [self._spec_for(target) for target in targets]
            if len(targets) > 1:
                signatures = {
                    (
                        spec.row_tile,
                        spec.channel_tile,
                        spec.scorer,
                        spec.mode,
                        spec.reuse_ratio,
                        spec.step_reuse_ratios,
                    )
                    for spec in specs
                    if spec is not None
                }
                if len(signatures) != 1:
                    raise ValueError(f"shared group {group} must use one temporal policy")

        for target in self.targets:
            spec = self._spec_for(target)
            if spec is None:
                continue
            module = target.module
            self._original_forwards[module] = module.forward
            permutation = self._permutation_for(target)
            if permutation is not None:
                validate_permutation(permutation, module.in_features)
                old_weight = module.weight
                self._original_weights[module] = old_weight
                module.weight = nn.Parameter(
                    permute_weight_columns(old_weight.detach(), permutation),
                    requires_grad=old_weight.requires_grad,
                )

            def patched(this: nn.Linear, value: torch.Tensor, _target=target):
                return self._forward(_target, value)

            module.forward = types.MethodType(patched, module)

        for group, targets in grouped_targets.items():
            self._shared_weights[group] = torch.cat(
                [target.module.weight.detach() for target in targets], dim=0
            )
            spec = self._spec_for(targets[0])
            if spec is not None and spec.scorer == "weighted_delta_l2":
                self._shared_weight_scores[group] = _weight_channel_scores(
                    self._shared_weights[group],
                    spec.channel_tile,
                )
        return role_manifest(self.targets)

    def begin_request(self) -> None:
        self._call_counts.clear()
        self._activation_states.clear()
        self._output_states.clear()
        self._exact_states.clear()
        self._shared_delta_results.clear()
        self._gather_cache.clear()
        self._request_rows.clear()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _prepare_input(
        self,
        target: LinearTarget,
        value: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, int, bool]:
        permutation = self._permutation_for(target)
        if permutation is None:
            return value, 0, False
        key = (self._state_key(target), step, _tensor_fingerprint(value))
        cached = self._gather_cache.get(key)
        if cached is not None:
            return cached, 0, True
        gathered = apply_input_permutation(value, permutation)
        self._gather_cache[key] = gathered
        traffic = 2 * value.numel() * value.element_size()
        return gathered, traffic, False

    def _dense(
        self,
        target: LinearTarget,
        prepared: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        output = F.linear(prepared, target.module.weight, target.module.bias)
        self._activation_states[self._state_key(target)] = (prepared.detach().clone(), step)
        self._output_states[target.name] = (output.detach().clone(), step)
        return output

    def _record(
        self,
        target: LinearTarget,
        value: torch.Tensor,
        output: torch.Tensor,
        step: int,
        mode: str,
        actual_reuse_ratio: float,
        target_reuse_ratio: float,
        physical_tiles: int,
        refreshed_tiles: int,
        bitmask_bytes: int,
        gather_bytes: int,
        shared_gather_reuse: bool,
        delta_l2_coverage: float = 1.0,
        approximation_relative_l2: float = 0.0,
        output_relative_l2: float = 0.0,
        shared_mask_reuse: bool = False,
    ) -> None:
        rows = value.numel() // value.shape[-1]
        logical_flops = 2 * rows * value.shape[-1] * output.shape[-1]
        input_bytes = value.numel() * value.element_size()
        output_bytes = output.numel() * output.element_size()
        self._request_rows.append(
            {
                "module": target.name,
                "role": target.role,
                "shared_group": target.shared_group,
                "denoise_step": step,
                "mode": mode,
                "input_shape": list(value.shape),
                "target_reuse_ratio": target_reuse_ratio,
                "actual_reuse_ratio": actual_reuse_ratio,
                "physical_tiles": physical_tiles,
                "refreshed_tiles": refreshed_tiles,
                "bitmask_bytes": bitmask_bytes,
                "active_index_u16_bytes": refreshed_tiles * 2,
                "gather_bytes": gather_bytes,
                "shared_gather_reuse": shared_gather_reuse,
                "shared_mask_reuse": shared_mask_reuse,
                "delta_l2_coverage": delta_l2_coverage,
                "approximation_relative_l2": approximation_relative_l2,
                "output_relative_l2": output_relative_l2,
                "logical_flops": int(logical_flops),
                "ideal_saved_flops": float(logical_flops * actual_reuse_ratio),
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
            }
        )

    def _forward_exact(
        self,
        target: LinearTarget,
        value: torch.Tensor,
        spec: TemporalReuseSpec,
        step: int,
    ) -> torch.Tensor:
        fingerprint = _tensor_fingerprint(value)
        state = self._exact_states.get(target.name)
        physical_tiles, bitmask_bytes = _tile_count(value, spec)
        if step > 0 and state is not None and state[0] == fingerprint:
            output = state[1]
            self._exact_states[target.name] = (fingerprint, output, step)
            self._record(
                target,
                value,
                output,
                step,
                "exact_cache_hit",
                1.0,
                1.0,
                physical_tiles,
                0,
                0,
                0,
                True,
            )
            return output

        prepared, gather_bytes, shared_gather = self._prepare_input(target, value, step)
        output = F.linear(prepared, target.module.weight, target.module.bias)
        self._exact_states[target.name] = (fingerprint, output.detach().clone(), step)
        self._record(
            target,
            value,
            output,
            step,
            "exact_cache_warmup" if step == 0 else "exact_cache_miss",
            0.0,
            1.0,
            physical_tiles,
            physical_tiles,
            bitmask_bytes if step > 0 else 0,
            gather_bytes,
            shared_gather,
        )
        return output

    def _forward(self, target: LinearTarget, value: torch.Tensor) -> torch.Tensor:
        spec = self._spec_for(target)
        if spec is None:
            return self._original_forwards[target.module](value)
        step = self._call_counts[target.name]
        self._call_counts[target.name] += 1

        if spec.mode == "exact":
            return self._forward_exact(target, value, spec, step)

        prepared, gather_bytes, shared_gather = self._prepare_input(target, value, step)
        if not self.enabled or spec.mode == "dense":
            output = F.linear(prepared, target.module.weight, target.module.bias)
            physical_tiles, _ = _tile_count(prepared, spec)
            self._record(
                target,
                value,
                output,
                step,
                "dense_disabled" if not self.enabled else "dense",
                0.0,
                0.0,
                physical_tiles,
                physical_tiles,
                0,
                gather_bytes,
                shared_gather,
            )
            return output

        ratio = spec.ratio_for_step(step)
        state_key = self._state_key(target)
        activation_state = self._activation_states.get(state_key)
        output_state = self._output_states.get(target.name)
        if (
            step == 0
            or ratio <= 0.0
            or activation_state is None
            or output_state is None
            or activation_state[0].shape != prepared.shape
            or output_state[1] != step - 1
        ):
            output = self._dense(target, prepared, step)
            physical_tiles, _ = _tile_count(prepared, spec)
            self._record(
                target,
                value,
                output,
                step,
                "dense_warmup" if step == 0 else "dense_refresh",
                0.0,
                ratio,
                physical_tiles,
                physical_tiles,
                0,
                gather_bytes,
                shared_gather,
            )
            return output

        shared_result_key = (state_key, step)
        tile_result = self._shared_delta_results.get(shared_result_key)
        shared_mask_reuse = tile_result is not None
        if tile_result is None:
            static_order = self.static_reuse_orders.get((state_key, step))
            if static_order is None:
                scoring_weight = self._shared_weights.get(
                    state_key,
                    target.module.weight,
                )
                tile_result = refresh_temporal_tiles(
                    prepared,
                    activation_state[0],
                    spec,
                    scoring_weight,
                    ratio,
                    self._shared_weight_scores.get(state_key),
                )
            else:
                tile_result = refresh_temporal_tiles_static(
                    prepared,
                    activation_state[0],
                    spec,
                    static_order,
                    ratio,
                )
            self._shared_delta_results[shared_result_key] = tile_result
            self._activation_states[state_key] = (
                tile_result.approximation.detach().clone(),
                step,
            )

        output = output_state[0] + F.linear(
            tile_result.refreshed_delta,
            target.module.weight,
            bias=None,
        )
        self._output_states[target.name] = (output.detach().clone(), step)
        relative_l2 = 0.0
        if self.collect_local_error:
            dense = F.linear(prepared, target.module.weight, target.module.bias)
            denominator = dense.float().square().sum().sqrt().clamp_min(1e-12)
            relative_l2 = float(
                ((output - dense).float().square().sum().sqrt() / denominator).item()
            )
        self._record(
            target,
            value,
            output,
            step,
            "delta_reuse",
            tile_result.actual_reuse_ratio,
            ratio,
            tile_result.physical_tiles,
            tile_result.refreshed_tiles,
            0 if shared_mask_reuse else tile_result.bitmask_bytes,
            gather_bytes,
            shared_gather,
            tile_result.delta_l2_coverage,
            tile_result.approximation_relative_l2,
            relative_l2,
            shared_mask_reuse,
        )
        return output

    def request_rows(self) -> list[dict]:
        return [dict(row) for row in self._request_rows]

    def cache_bytes(self) -> int:
        activation = sum(
            tensor.numel() * tensor.element_size()
            for tensor, _step in self._activation_states.values()
        )
        outputs = sum(
            tensor.numel() * tensor.element_size()
            for tensor, _step in self._output_states.values()
        )
        exact = sum(
            tensor.numel() * tensor.element_size()
            for _fingerprint, tensor, _step in self._exact_states.values()
        )
        return activation + outputs + exact

    def request_summary(self) -> dict:
        if not self._request_rows:
            return {"forward_count": 0}
        logical = sum(row["logical_flops"] for row in self._request_rows)
        saved = sum(row["ideal_saved_flops"] for row in self._request_rows)
        physical = sum(row["physical_tiles"] for row in self._request_rows)
        reused = sum(
            row["physical_tiles"] - row["refreshed_tiles"]
            for row in self._request_rows
        )
        by_role = {}
        for role in sorted({row["role"] for row in self._request_rows}):
            rows = [row for row in self._request_rows if row["role"] == role]
            role_logical = sum(row["logical_flops"] for row in rows)
            role_saved = sum(row["ideal_saved_flops"] for row in rows)
            role_physical = sum(row["physical_tiles"] for row in rows)
            role_reused = sum(
                row["physical_tiles"] - row["refreshed_tiles"] for row in rows
            )
            by_role[role] = {
                "forward_count": len(rows),
                "logical_flops": role_logical,
                "ideal_saved_flops": role_saved,
                "arithmetic_reuse_ratio": role_saved / role_logical,
                "physical_reuse_ratio": role_reused / role_physical,
                "output_relative_l2_mean": sum(
                    row["output_relative_l2"] for row in rows
                )
                / len(rows),
                "output_relative_l2_max": max(
                    row["output_relative_l2"] for row in rows
                ),
                "delta_l2_coverage_mean": sum(
                    row["delta_l2_coverage"] for row in rows
                )
                / len(rows),
                "exact_cache_hits": sum(
                    row["mode"] == "exact_cache_hit" for row in rows
                ),
                "gather_bytes": sum(row["gather_bytes"] for row in rows),
            }
        return {
            "forward_count": len(self._request_rows),
            "logical_flops": logical,
            "ideal_saved_flops": saved,
            "arithmetic_reuse_ratio": saved / logical,
            "physical_reuse_ratio": reused / physical,
            "physical_tiles": physical,
            "reused_tiles": reused,
            "bitmask_bytes": sum(row["bitmask_bytes"] for row in self._request_rows),
            "active_index_u16_bytes": sum(
                row["active_index_u16_bytes"] for row in self._request_rows
            ),
            "gather_bytes": sum(row["gather_bytes"] for row in self._request_rows),
            "cache_bytes": self.cache_bytes(),
            "by_role": by_role,
        }

    def restore(self) -> None:
        for module, original in self._original_forwards.items():
            module.forward = original
        for module, weight in self._original_weights.items():
            module.weight = weight
        self._original_forwards.clear()
        self._original_weights.clear()
        self._shared_weights.clear()
        self._shared_weight_scores.clear()
        self.begin_request()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.restore()


def five_step_arithmetic_ceiling(
    role_flops_per_request: Mapping[str, float],
    total_request_flops: float,
    role_reuse_ratios: Mapping[str, float],
    denoising_steps: int = 5,
) -> dict:
    """Return the warm-up-adjusted arithmetic ceiling for a role policy."""

    if denoising_steps <= 0:
        raise ValueError("denoising_steps must be positive")
    warmup_factor = (denoising_steps - 1) / denoising_steps
    saved_by_role = {}
    for role, ratio in role_reuse_ratios.items():
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("reuse ratios must be in [0, 1]")
        saved_by_role[role] = (
            float(role_flops_per_request.get(role, 0.0)) * warmup_factor * ratio
        )
    saved = sum(saved_by_role.values())
    return {
        "denoising_steps": denoising_steps,
        "warmup_factor": warmup_factor,
        "saved_flops_by_role": saved_by_role,
        "saved_flops": saved,
        "request_flops": float(total_request_flops),
        "request_arithmetic_ceiling_pct": 100.0 * saved / total_request_flops,
    }
