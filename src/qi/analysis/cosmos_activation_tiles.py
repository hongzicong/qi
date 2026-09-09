"""Reference implementation for input-activation tile sparsity in Cosmos Policy.

This module deliberately computes a dense linear operation after zeroing rejected
activation tiles.  It is an oracle for quality and arithmetic-work accounting,
not a sparse CUDA kernel or a measured speedup implementation.
"""

from __future__ import annotations

import math
import types
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


SPATIAL_ROLES = {
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
    "x_embed",
    "final_linear",
}
LATENT_ROLES = {"adaln_in", "adaln_out", "time_mlp"}
CONTEXT_ROLES = {"cross_kv"}
SUPPORTED_ROLES = SPATIAL_ROLES | LATENT_ROLES | CONTEXT_ROLES


@dataclass(frozen=True)
class ActivationTileSpec:
    role: str
    keep_ratio: float
    channel_tile: int
    scorer: str = "activation_l2"
    spatial_tile: tuple[int, int] = (1, 1)
    spatial_shape: tuple[int, int, int] = (9, 14, 14)
    row_tile: int = 1

    def validate(self) -> None:
        if not 0.0 < self.keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if self.channel_tile <= 0 or self.row_tile <= 0:
            raise ValueError("tile dimensions must be positive")
        if min(self.spatial_tile) <= 0:
            raise ValueError("spatial tile dimensions must be positive")
        if self.scorer not in {"activation_l2", "weighted_l2"}:
            raise ValueError(f"unsupported scorer: {self.scorer}")


@dataclass(frozen=True)
class LinearTarget:
    name: str
    role: str
    module: nn.Linear
    shared_group: str | None


@dataclass
class TileMaskResult:
    masked: torch.Tensor
    active_tile_ratio: float
    element_keep_ratio: float
    activation_l2_coverage: float
    physical_tiles: int
    active_tiles: int
    padded_elements: int
    logical_elements: int
    index_bytes: int
    bitmask_bytes: int
    active_index_u16_bytes: int

    def metrics(self) -> dict:
        payload = asdict(self)
        payload.pop("masked")
        return payload


def classify_linear_role(name: str) -> tuple[str, str | None]:
    """Return the Cosmos role and shared-input group for a Linear module name."""

    if name == "mlp.layer1" or name.endswith(".mlp.layer1"):
        return "ffn_w1", None
    if name == "mlp.layer2" or name.endswith(".mlp.layer2"):
        return "ffn_w2", None
    if ".self_attn." in name:
        prefix, leaf = name.rsplit(".", 1)
        if leaf in {"q_proj", "k_proj", "v_proj"}:
            return "self_qkv", prefix + ".qkv"
        if leaf == "output_proj":
            return "self_o", None
    if ".cross_attn." in name:
        prefix, leaf = name.rsplit(".", 1)
        if leaf == "q_proj":
            return "cross_q", None
        if leaf in {"k_proj", "v_proj"}:
            return "cross_kv", prefix + ".kv"
        if leaf == "output_proj":
            return "cross_o", None
    if ".adaln_modulation_" in name:
        if name.endswith(".1"):
            return "adaln_in", None
        if name.endswith(".2"):
            return "adaln_out", None
    if ".x_embedder." in name and name.endswith(".proj.1"):
        return "x_embed", None
    if name.startswith("t_embedder.") or ".t_embedder." in name:
        return "time_mlp", None
    if ".final_layer." in name:
        if ".adaln_modulation." in name:
            return ("adaln_in" if name.endswith(".1") else "adaln_out"), None
        if name.endswith(".linear"):
            return "final_linear", None
    return "other", None


def discover_linear_targets(model: nn.Module) -> list[LinearTarget]:
    targets: list[LinearTarget] = []
    seen: set[int] = set()
    for name, module in model.named_modules(remove_duplicate=False):
        if not isinstance(module, nn.Linear) or id(module) in seen:
            continue
        seen.add(id(module))
        role, shared_group = classify_linear_role(name)
        targets.append(LinearTarget(name, role, module, shared_group))
    return targets


def role_manifest(targets: Iterable[LinearTarget]) -> dict:
    targets = list(targets)
    return {
        "unique_linear_count": len(targets),
        "role_counts": dict(sorted(Counter(target.role for target in targets).items())),
        "unsupported": [target.name for target in targets if target.role == "other"],
    }


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _weight_channel_scores(weight: torch.Tensor, channel_tile: int) -> torch.Tensor:
    width = weight.shape[1]
    padded = _ceil_div(width, channel_tile) * channel_tile
    scores = weight.detach().float().square().sum(dim=0)
    return F.pad(scores, (0, padded - width)).reshape(-1, channel_tile).sum(dim=1)


def _select_tiles(
    tiles: torch.Tensor,
    keep_ratio: float,
    weight_scores: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # tiles is [row_groups, channel_groups, values_per_tile].
    scores = tiles.float().square().sum(dim=-1)
    if weight_scores is not None:
        if weight_scores.numel() != scores.shape[1]:
            raise ValueError("weight score size does not match channel tile count")
        scores = scores * weight_scores.to(scores.device).reshape(1, -1)
    channel_groups = scores.shape[1]
    keep = min(channel_groups, max(1, math.ceil(channel_groups * keep_ratio)))
    if keep == channel_groups:
        selected = torch.ones_like(scores, dtype=torch.bool)
    else:
        indices = torch.topk(scores, keep, dim=1, sorted=False).indices
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(1, indices, True)
    return selected, scores


def mask_activation_tiles(
    value: torch.Tensor,
    spec: ActivationTileSpec,
    weight: torch.Tensor | None = None,
) -> TileMaskResult:
    """Zero rejected input-activation tiles while preserving the input shape."""

    spec.validate()
    if value.ndim < 2:
        raise ValueError("Linear input must have at least two dimensions")
    if spec.keep_ratio == 1.0:
        return _identity_mask_result(value, spec)
    if spec.role in SPATIAL_ROLES:
        if value.ndim == 5:
            return _mask_spatial(value, spec, weight)
        if value.ndim == 3 and value.shape[-2] == math.prod(spec.spatial_shape):
            batch, _rows, channels = value.shape
            time, height, spatial_width = spec.spatial_shape
            spatial = value.reshape(batch, time, height, spatial_width, channels)
            result = _mask_spatial(spatial, spec, weight)
            result.masked = result.masked.reshape_as(value)
            return result
    return _mask_sequence(value, spec, weight)


def _identity_mask_result(value: torch.Tensor, spec: ActivationTileSpec) -> TileMaskResult:
    logical = value.numel()
    channels = value.shape[-1]
    channel_groups = _ceil_div(channels, spec.channel_tile)
    if spec.role in SPATIAL_ROLES and value.ndim == 5:
        batch, time, height, spatial_width, _channels = value.shape
        tile_h, tile_w = spec.spatial_tile
        h_groups = _ceil_div(height, tile_h)
        w_groups = _ceil_div(spatial_width, tile_w)
        row_groups = batch * time * h_groups * w_groups
        physical_tiles = row_groups * channel_groups
        padded = (
            batch
            * time
            * h_groups
            * tile_h
            * w_groups
            * tile_w
            * channel_groups
            * spec.channel_tile
        )
    elif (
        spec.role in SPATIAL_ROLES
        and value.ndim == 3
        and value.shape[-2] == math.prod(spec.spatial_shape)
    ):
        batch = value.shape[0]
        time, height, spatial_width = spec.spatial_shape
        tile_h, tile_w = spec.spatial_tile
        h_groups = _ceil_div(height, tile_h)
        w_groups = _ceil_div(spatial_width, tile_w)
        row_groups = batch * time * h_groups * w_groups
        physical_tiles = row_groups * channel_groups
        padded = (
            batch
            * time
            * h_groups
            * tile_h
            * w_groups
            * tile_w
            * channel_groups
            * spec.channel_tile
        )
    else:
        rows = logical // channels
        row_groups = _ceil_div(rows, spec.row_tile)
        physical_tiles = row_groups * channel_groups
        padded = row_groups * spec.row_tile * channel_groups * spec.channel_tile
    return TileMaskResult(
        masked=value,
        active_tile_ratio=1.0,
        element_keep_ratio=1.0,
        activation_l2_coverage=1.0,
        physical_tiles=physical_tiles,
        active_tiles=physical_tiles,
        padded_elements=padded - logical,
        logical_elements=logical,
        index_bytes=physical_tiles * 4,
        bitmask_bytes=row_groups * _ceil_div(channel_groups, 8),
        active_index_u16_bytes=physical_tiles * 2,
    )


def _mask_sequence(
    value: torch.Tensor,
    spec: ActivationTileSpec,
    weight: torch.Tensor | None,
) -> TileMaskResult:
    shape = value.shape
    width = shape[-1]
    rows = value.numel() // width
    row_groups = _ceil_div(rows, spec.row_tile)
    channel_groups = _ceil_div(width, spec.channel_tile)
    padded_rows = row_groups * spec.row_tile
    padded_width = channel_groups * spec.channel_tile
    flat = value.reshape(rows, width)
    padded = F.pad(flat, (0, padded_width - width, 0, padded_rows - rows))
    tiles = (
        padded.reshape(row_groups, spec.row_tile, channel_groups, spec.channel_tile)
        .permute(0, 2, 1, 3)
        .reshape(row_groups, channel_groups, -1)
    )
    weight_scores = (
        _weight_channel_scores(weight, spec.channel_tile) if spec.scorer == "weighted_l2" else None
    )
    selected, _ = _select_tiles(tiles, spec.keep_ratio, weight_scores)
    expanded = (
        selected[:, :, None, None]
        .expand(-1, -1, spec.row_tile, spec.channel_tile)
        .permute(0, 2, 1, 3)
        .reshape(padded_rows, padded_width)
    )
    masked = (padded * expanded)[:rows, :width].reshape(shape)
    return _mask_result(value, masked, selected, padded_rows * padded_width)


def _mask_spatial(
    value: torch.Tensor,
    spec: ActivationTileSpec,
    weight: torch.Tensor | None,
) -> TileMaskResult:
    batch, time, height, width_spatial, channels = value.shape
    tile_h, tile_w = spec.spatial_tile
    h_groups = _ceil_div(height, tile_h)
    w_groups = _ceil_div(width_spatial, tile_w)
    c_groups = _ceil_div(channels, spec.channel_tile)
    padded_h = h_groups * tile_h
    padded_w = w_groups * tile_w
    padded_c = c_groups * spec.channel_tile
    padded = F.pad(
        value,
        (0, padded_c - channels, 0, padded_w - width_spatial, 0, padded_h - height),
    )
    tiles = (
        padded.reshape(
            batch,
            time,
            h_groups,
            tile_h,
            w_groups,
            tile_w,
            c_groups,
            spec.channel_tile,
        )
        .permute(0, 1, 2, 4, 6, 3, 5, 7)
        .reshape(batch * time * h_groups * w_groups, c_groups, -1)
    )
    weight_scores = (
        _weight_channel_scores(weight, spec.channel_tile) if spec.scorer == "weighted_l2" else None
    )
    selected, _ = _select_tiles(tiles, spec.keep_ratio, weight_scores)
    expanded = (
        selected.reshape(batch, time, h_groups, w_groups, c_groups, 1, 1, 1)
        .expand(-1, -1, -1, -1, -1, tile_h, tile_w, spec.channel_tile)
        .permute(0, 1, 2, 5, 3, 6, 4, 7)
        .reshape(batch, time, padded_h, padded_w, padded_c)
    )
    masked = (padded * expanded)[:, :, :height, :width_spatial, :channels]
    return _mask_result(value, masked, selected, padded.numel())


def _mask_result(
    value: torch.Tensor,
    masked: torch.Tensor,
    selected: torch.Tensor,
    padded_elements: int,
) -> TileMaskResult:
    logical = value.numel()
    active_energy = masked.float().square().sum()
    total_energy = value.float().square().sum()
    coverage = float((active_energy / total_energy).item()) if total_energy.item() else 1.0
    nonzero = int((masked != 0).sum().item())
    return TileMaskResult(
        masked=masked,
        active_tile_ratio=float(selected.float().mean().item()),
        element_keep_ratio=nonzero / logical,
        activation_l2_coverage=coverage,
        physical_tiles=selected.numel(),
        active_tiles=int(selected.sum().item()),
        padded_elements=padded_elements - logical,
        logical_elements=logical,
        index_bytes=int(selected.numel() * 4),
        bitmask_bytes=int(selected.shape[0] * _ceil_div(selected.shape[1], 8)),
        active_index_u16_bytes=int(selected.sum().item() * 2),
    )


class ActivationTileController:
    """Monkey-patch selected Linear modules with the dense reference oracle."""

    def __init__(
        self,
        role_specs: Mapping[str, ActivationTileSpec],
        collect_local_error: bool = True,
    ):
        self.role_specs = dict(role_specs)
        self.collect_local_error = collect_local_error
        self.enabled = True
        self.targets: list[LinearTarget] = []
        self._original_forwards: dict[nn.Linear, Callable] = {}
        self._request_rows: list[dict] = []
        self._shared_masks: dict[tuple[str, int, tuple[int, ...]], TileMaskResult] = {}
        self._shared_weights: dict[str, torch.Tensor] = {}

    def install(self, model: nn.Module) -> dict:
        self.targets = discover_linear_targets(model)
        grouped_weights: dict[str, list[torch.Tensor]] = defaultdict(list)
        for target in self.targets:
            if target.shared_group and target.role in self.role_specs:
                grouped_weights[target.shared_group].append(target.module.weight)
        for name, weights in grouped_weights.items():
            self._shared_weights[name] = torch.cat([weight.detach() for weight in weights], dim=0)
        for target in self.targets:
            if target.role not in self.role_specs:
                continue
            module = target.module
            original = module.forward
            self._original_forwards[module] = original

            def patched(this: nn.Linear, value: torch.Tensor, _target=target):
                return self._forward(_target, value)

            module.forward = types.MethodType(patched, module)
        return role_manifest(self.targets)

    def begin_request(self) -> None:
        self._request_rows.clear()
        self._shared_masks.clear()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _forward(self, target: LinearTarget, value: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self._original_forwards[target.module](value)
        spec = self.role_specs[target.role]
        scoring_weight = target.module.weight
        cache_key = None
        cached = None
        shared_reuse = False
        if target.shared_group:
            cache_key = (target.shared_group, value.data_ptr(), tuple(value.shape))
            cached = self._shared_masks.get(cache_key)
            if cached is not None:
                result = cached
                shared_reuse = True
            else:
                scoring_weight = self._shared_weights.get(target.shared_group, scoring_weight)
                result = mask_activation_tiles(value, spec, scoring_weight)
                self._shared_masks[cache_key] = result
        else:
            result = mask_activation_tiles(value, spec, scoring_weight)
        output = F.linear(result.masked, target.module.weight, target.module.bias)
        relative_l2 = 0.0
        if self.collect_local_error and spec.keep_ratio < 1.0:
            dense_output = F.linear(value, target.module.weight, target.module.bias)
            denominator = dense_output.float().square().sum().sqrt()
            numerator = (output - dense_output).float().square().sum().sqrt()
            relative_l2 = float((numerator / denominator.clamp_min(1e-12)).item())
        row = {
            "module": target.name,
            "role": target.role,
            "shared_group": target.shared_group,
            "input_shape": list(value.shape),
            **result.metrics(),
            "shared_mask_reuse": shared_reuse,
            "output_relative_l2": relative_l2,
            "logical_flops": int(2 * (value.numel() // value.shape[-1]) * value.shape[-1] * output.shape[-1]),
        }
        if shared_reuse:
            row["index_bytes"] = 0
            row["bitmask_bytes"] = 0
            row["active_index_u16_bytes"] = 0
        self._request_rows.append(row)
        return output

    def request_summary(self) -> dict:
        if not self._request_rows:
            return {"forward_count": 0}
        total_flops = sum(row["logical_flops"] for row in self._request_rows)
        physical = sum(row["physical_tiles"] for row in self._request_rows)
        active = sum(row["active_tiles"] for row in self._request_rows)
        weighted_coverage = sum(
            row["activation_l2_coverage"] * row["logical_elements"] for row in self._request_rows
        ) / sum(row["logical_elements"] for row in self._request_rows)
        by_role = {}
        for role in sorted({row["role"] for row in self._request_rows}):
            rows = [row for row in self._request_rows if row["role"] == role]
            role_flops = sum(row["logical_flops"] for row in rows)
            role_tiles = sum(row["physical_tiles"] for row in rows)
            by_role[role] = {
                "forward_count": len(rows),
                "logical_flops": role_flops,
                "flop_fraction": role_flops / total_flops,
                "active_tile_ratio": sum(row["active_tiles"] for row in rows) / role_tiles,
                "activation_l2_coverage": sum(
                    row["activation_l2_coverage"] * row["logical_elements"] for row in rows
                ) / sum(row["logical_elements"] for row in rows),
                "output_relative_l2_mean": sum(row["output_relative_l2"] for row in rows)
                / len(rows),
                "output_relative_l2_max": max(row["output_relative_l2"] for row in rows),
            }
        return {
            "forward_count": len(self._request_rows),
            "logical_flops": total_flops,
            "active_tile_ratio": active / physical,
            "physical_tile_skip_ratio": 1.0 - active / physical,
            "activation_l2_coverage": weighted_coverage,
            "index_bytes": sum(row["index_bytes"] for row in self._request_rows),
            "bitmask_bytes": sum(row["bitmask_bytes"] for row in self._request_rows),
            "active_index_u16_bytes": sum(
                row["active_index_u16_bytes"] for row in self._request_rows
            ),
            "by_role": by_role,
        }

    def restore(self) -> None:
        for module, original in self._original_forwards.items():
            module.forward = original
        self._original_forwards.clear()
        self._shared_masks.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.restore()


def collect_channel_signatures(
    targets: Iterable[LinearTarget],
    role: str = "ffn_w2",
) -> tuple[dict[str, torch.Tensor], list[torch.utils.hooks.RemovableHandle]]:
    """Install hooks that collect channel hotness and latent-index signatures."""

    class SignatureView(dict):
        pass

    accumulators = SignatureView()
    counts: Counter = Counter()
    handles = []

    for target in targets:
        if target.role != role:
            continue

        def hook(module, args, _output, name=target.name):
            value = args[0].detach().float()
            flat = value.reshape(-1, value.shape[-1])
            if value.ndim == 5:
                signature = value.abs().mean(dim=(0, 2, 3)).transpose(0, 1).contiguous()
            else:
                signature = flat.abs().mean(dim=0, keepdim=True).transpose(0, 1)
            if name not in accumulators:
                accumulators[name] = signature.cpu()
            else:
                accumulators[name].add_(signature.cpu())
            counts[name] += 1

        handles.append(target.module.register_forward_hook(hook))

    accumulators.counts = counts
    return accumulators, handles


def finalize_channel_signatures(signatures: dict) -> dict[str, torch.Tensor]:
    counts = getattr(signatures, "counts", {})
    return {name: value / max(1, counts.get(name, 1)) for name, value in signatures.items()}


def hotness_permutation(signature: torch.Tensor) -> torch.Tensor:
    return torch.argsort(signature.mean(dim=1), descending=True, stable=True)


def balanced_coactivation_permutation(signature: torch.Tensor, tile: int) -> torch.Tensor:
    """Balance latent preferences among contiguous channel tiles.

    Channels are stratified by their strongest latent position and dealt across
    tiles in round-robin order.  This is deterministic and scales linearly in
    the FFN width, unlike a pairwise channel-correlation clustering pass.
    """

    channels = signature.shape[0]
    if tile <= 0 or channels % tile:
        raise ValueError("tile must be positive and exactly divide the channel count")
    groups = channels // tile
    energy = signature.float().square().sum(dim=1)
    bins: list[list[int]] = [[] for _ in range(groups)]
    dominant = signature.float().argmax(dim=1)
    cursor = 0
    for latent in range(signature.shape[1]):
        members = torch.nonzero(dominant == latent, as_tuple=False).flatten()
        if members.numel():
            ranking = torch.argsort(energy[members], descending=True, stable=True)
            for channel in members[ranking].tolist():
                while len(bins[cursor % groups]) >= tile:
                    cursor += 1
                bins[cursor % groups].append(channel)
                cursor += 1
    if sum(map(len, bins)) != channels:
        raise RuntimeError("coactivation permutation did not assign every channel")
    return torch.tensor([channel for group in bins for channel in group], dtype=torch.long)


class FFNWeightPermutation:
    """Apply the algebraically free W1-row/W2-column permutation and restore it."""

    def __init__(self, targets: Iterable[LinearTarget], permutations: Mapping[str, torch.Tensor]):
        by_name = {target.name: target.module for target in targets}
        self.pairs: list[tuple[nn.Linear, nn.Linear, torch.Tensor]] = []
        for w2_name, permutation in permutations.items():
            if not (w2_name == "mlp.layer2" or w2_name.endswith(".mlp.layer2")):
                raise ValueError(f"not an FFN W2 name: {w2_name}")
            w1_name = w2_name[: -len("layer2")] + "layer1"
            self.pairs.append((by_name[w1_name], by_name[w2_name], permutation))
        self._original: list[tuple[nn.Linear, nn.Linear, torch.Tensor, torch.Tensor]] = []

    def apply(self) -> None:
        if self._original:
            raise RuntimeError("permutation is already applied")
        for w1, w2, permutation in self.pairs:
            index = permutation.to(w1.weight.device)
            old_w1, old_w2 = w1.weight, w2.weight
            self._original.append((w1, w2, old_w1, old_w2))
            w1.weight = nn.Parameter(old_w1.detach().index_select(0, index), requires_grad=False)
            w2.weight = nn.Parameter(old_w2.detach().index_select(1, index), requires_grad=False)

    def restore(self) -> None:
        for w1, w2, old_w1, old_w2 in self._original:
            w1.weight, w2.weight = old_w1, old_w2
        self._original.clear()

    def __enter__(self):
        self.apply()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.restore()


def action_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    difference = candidate - reference
    denominator = np.linalg.norm(reference.ravel()) * np.linalg.norm(candidate.ravel())
    cosine = float(np.dot(reference.ravel(), candidate.ravel()) / denominator) if denominator else 1.0
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "cosine": cosine,
        "gripper_sign_agreement": float(
            np.mean(np.sign(candidate[..., -1]) == np.sign(reference[..., -1]))
        ),
    }


def bootstrap_lower_bound(
    values: Iterable[float],
    confidence: float = 0.95,
    seed: int = 195,
    resamples: int = 10000,
) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        raise ValueError("values must not be empty")
    if len(array) == 1:
        return float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 1.0 - confidence))
