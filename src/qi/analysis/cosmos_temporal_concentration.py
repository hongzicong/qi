"""Contribution-aware channel packing for Cosmos temporal activation reuse.

This module is analysis-only. It builds calibration-frozen permutations and
static tile orders; it does not change the default Cosmos inference path.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping

import numpy as np
import torch

from qi.analysis.cosmos_activation_tiles import LinearTarget
from qi.analysis.cosmos_temporal_reuse import (
    TEMPORAL_DELTA_ROLES,
    cochange_permutation,
    validate_permutation,
)


@dataclass(frozen=True)
class ConcentrationCandidate:
    """One fixed channel-layout candidate.

    A microblock of 1 permits arbitrary channel order. Larger values move only
    complete contiguous source microblocks and preserve order inside each
    microblock. A bucket count of 0 means a complete scalar sort. Local
    partitions restrict sorting to equal contiguous ranges of source blocks.
    Prefix selection reuses physical K-prefix tiles after the permutation;
    ranked selection retains the calibration-frozen per-row tile ranking.
    """

    candidate_id: str
    mode: str
    microblock: int = 1
    bucket_count: int = 0
    local_partitions: int = 1
    tile_selection: str = "ranked"

    def validate(self) -> None:
        if self.mode not in {
            "identity",
            "stability",
            "cochange",
            "weighted",
        }:
            raise ValueError(f"unsupported concentration mode: {self.mode}")
        if self.microblock not in {1, 4, 8, 16, 32}:
            raise ValueError("microblock must be 1, 4, 8, 16, or 32")
        if self.bucket_count not in {0, 8, 16, 32}:
            raise ValueError("bucket_count must be 0, 8, 16, or 32")
        if self.local_partitions not in {1, 2, 4, 8}:
            raise ValueError("local_partitions must be 1, 2, 4, or 8")
        if self.tile_selection not in {"ranked", "prefix"}:
            raise ValueError("tile_selection must be ranked or prefix")
        if self.mode != "weighted" and (
            self.microblock != 1
            or self.bucket_count != 0
            or self.local_partitions != 1
            or self.tile_selection != "ranked"
        ):
            raise ValueError("only weighted candidates accept block/bucket options")

    def payload(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class HiddenBasisLinearSpec:
    """Describe how a Linear touches a globally permuted residual basis."""

    input_hidden: bool = False
    output_hidden: bool = False
    output_hidden_chunks: int = 0

    def validate(self) -> None:
        if self.output_hidden and self.output_hidden_chunks:
            raise ValueError(
                "output_hidden and output_hidden_chunks are mutually exclusive"
            )
        if self.output_hidden_chunks < 0:
            raise ValueError("output_hidden_chunks must be non-negative")


def concentration_candidates() -> tuple[ConcentrationCandidate, ...]:
    """Return the preregistered structural-screen candidate grid."""

    values = [
        ConcentrationCandidate("CTC0_identity", "identity"),
        ConcentrationCandidate("CTC1_stability", "stability"),
        ConcentrationCandidate("CTC1_cochange", "cochange"),
        ConcentrationCandidate("CTC1_weighted_fullsort", "weighted"),
    ]
    values.extend(
        ConcentrationCandidate(
            f"CTC2_channel_bucket{buckets}",
            "weighted",
            microblock=1,
            bucket_count=buckets,
        )
        for buckets in (8, 16, 32)
    )
    values.extend(
        ConcentrationCandidate(
            f"CTC2_microblock{microblock}_bucket{buckets}",
            "weighted",
            microblock=microblock,
            bucket_count=buckets,
        )
        for microblock in (4, 8, 16, 32)
        for buckets in (8, 16, 32)
    )
    values.append(
        ConcentrationCandidate(
            "CTC3_local4_channel",
            "weighted",
            local_partitions=4,
        )
    )
    values.append(
        ConcentrationCandidate(
            "CEM_fullsort_prefix",
            "weighted",
            tile_selection="prefix",
        )
    )
    values.extend(
        ConcentrationCandidate(
            f"CEM_local{partitions}_microblock{microblock}_prefix",
            "weighted",
            microblock=microblock,
            local_partitions=partitions,
            tile_selection="prefix",
        )
        for partitions in (2, 4, 8)
        for microblock in (1, 4, 8, 16)
    )
    return tuple(values)


def reuse_tile_count(channel_groups: int, reuse_ratio: float) -> int:
    """Return the exact integer K-tile count selected by a ratio."""

    if channel_groups < 0:
        raise ValueError("channel_groups must be non-negative")
    if not 0.0 <= reuse_ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")
    return min(
        channel_groups,
        math.floor(channel_groups * reuse_ratio + 1e-12),
    )


def actual_channel_reuse(
    width: int,
    channel_tile: int,
    reuse_ratio: float,
) -> float:
    """Return the fraction of real K channels covered by selected tiles."""

    if width <= 0 or channel_tile <= 0:
        raise ValueError("width and channel_tile must be positive")
    channel_groups = math.ceil(width / channel_tile)
    count = reuse_tile_count(channel_groups, reuse_ratio)
    reused_channels = min(width, count * channel_tile)
    return reused_channels / width


def ffn_pair_permuted_parameters(
    first_weight: torch.Tensor,
    second_weight: torch.Tensor,
    permutation: torch.Tensor,
    first_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Prepack an elementwise FFN intermediate layout without activation gather."""

    hidden = first_weight.shape[0]
    if second_weight.shape[1] != hidden:
        raise ValueError("FFN intermediate width mismatch")
    validate_permutation(permutation, hidden)
    index = permutation.to(first_weight.device)
    packed_first = first_weight.index_select(0, index)
    packed_second = second_weight.index_select(
        1,
        permutation.to(second_weight.device),
    )
    packed_bias = (
        None
        if first_bias is None
        else first_bias.index_select(0, permutation.to(first_bias.device))
    )
    return packed_first, packed_second, packed_bias


def validate_head_local_permutation(
    permutation: torch.Tensor,
    heads: int,
    head_dim: int,
) -> None:
    """Require every value-channel permutation to remain in its source head."""

    if heads <= 0 or head_dim <= 0:
        raise ValueError("heads and head_dim must be positive")
    width = heads * head_dim
    validate_permutation(permutation, width)
    target_heads = torch.arange(width) // head_dim
    source_heads = permutation.detach().cpu().to(torch.long) // head_dim
    if not torch.equal(target_heads, source_heads):
        raise ValueError("attention value permutation must remain head-local")


def attention_value_output_permuted_parameters(
    value_weight: torch.Tensor,
    output_weight: torch.Tensor,
    permutation: torch.Tensor,
    heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepack V rows and output-projection columns for a head-local layout."""

    width = heads * head_dim
    if value_weight.shape[0] != width or output_weight.shape[1] != width:
        raise ValueError("attention inner width mismatch")
    validate_head_local_permutation(permutation, heads, head_dim)
    return (
        value_weight.index_select(0, permutation.to(value_weight.device)),
        output_weight.index_select(1, permutation.to(output_weight.device)),
    )


def inverse_permutation(permutation: torch.Tensor) -> torch.Tensor:
    """Return the index that restores tensors packed with ``permutation``."""

    validate_permutation(permutation, permutation.numel())
    inverse = torch.empty_like(permutation, dtype=torch.long)
    inverse[permutation.to(permutation.device, dtype=torch.long)] = torch.arange(
        permutation.numel(), device=permutation.device
    )
    return inverse


def restore_hidden_basis(
    value: torch.Tensor,
    permutation: torch.Tensor,
) -> torch.Tensor:
    """Restore the original trailing-channel order from a packed hidden basis."""

    if value.shape[-1] != permutation.numel():
        raise ValueError("hidden value width mismatch")
    return value.index_select(
        -1,
        inverse_permutation(permutation).to(value.device),
    )


def hidden_basis_affine_parameters(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    permutation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepack LayerNorm/RMSNorm affine parameters into the hidden basis."""

    hidden = permutation.numel()
    if weight.ndim != 1 or weight.numel() != hidden:
        raise ValueError("hidden affine weight width mismatch")
    if bias is not None and (bias.ndim != 1 or bias.numel() != hidden):
        raise ValueError("hidden affine bias width mismatch")
    validate_permutation(permutation, hidden)
    return (
        weight.index_select(0, permutation.to(weight.device)),
        None
        if bias is None
        else bias.index_select(0, permutation.to(bias.device)),
    )


def global_hidden_basis_permuted_parameters(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    permutation: torch.Tensor,
    spec: HiddenBasisLinearSpec,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepack a Linear for a producer-native, globally permuted hidden basis.

    Input-hidden columns consume ``x[..., permutation]`` directly. Output-hidden
    rows produce that same packed basis for residual propagation. Chunked output
    applies the hidden permutation independently to every AdaLN-style chunk.
    Applying this function again with the inverse permutation restores the
    original parameters.
    """

    spec.validate()
    hidden = permutation.numel()
    validate_permutation(permutation, hidden)
    packed_weight = weight
    packed_bias = bias
    if spec.input_hidden:
        if weight.shape[1] != hidden:
            raise ValueError("Linear input hidden width mismatch")
        packed_weight = packed_weight.index_select(
            1, permutation.to(packed_weight.device)
        )
    output_index = None
    if spec.output_hidden:
        if weight.shape[0] != hidden:
            raise ValueError("Linear output hidden width mismatch")
        output_index = permutation
    elif spec.output_hidden_chunks:
        chunks = spec.output_hidden_chunks
        if weight.shape[0] != chunks * hidden:
            raise ValueError("chunked Linear output hidden width mismatch")
        output_index = torch.cat(
            [permutation + chunk * hidden for chunk in range(chunks)]
        )
    if output_index is not None:
        packed_weight = packed_weight.index_select(
            0, output_index.to(packed_weight.device)
        )
        if packed_bias is not None:
            packed_bias = packed_bias.index_select(
                0, output_index.to(packed_bias.device)
            )
    return packed_weight, packed_bias


def group_linear_targets(
    targets: Iterable[LinearTarget],
    roles: Iterable[str] = TEMPORAL_DELTA_ROLES,
) -> dict[str, list[LinearTarget]]:
    """Group Linear targets that consume the same activation."""

    role_set = set(roles)
    grouped: defaultdict[str, list[LinearTarget]] = defaultdict(list)
    for target in targets:
        if target.role in role_set:
            grouped[target.shared_group or target.name].append(target)
    return dict(grouped)


def combined_weight_energy(
    grouped_targets: Mapping[str, Iterable[LinearTarget]],
) -> dict[str, torch.Tensor]:
    """Return sum of squared weight columns for every shared input group."""

    result = {}
    for group, values in grouped_targets.items():
        targets = list(values)
        if not targets:
            continue
        width = targets[0].module.in_features
        if any(target.module.in_features != width for target in targets):
            raise ValueError(f"shared input width mismatch for {group}")
        energy = torch.zeros(
            width,
            dtype=torch.float32,
            device=targets[0].module.weight.device,
        )
        for target in targets:
            energy.add_(target.module.weight.detach().float().square().sum(dim=0))
        result[group] = energy.cpu()
    return result


def _bucketed_block_order(
    signature: torch.Tensor,
    bucket_count: int,
) -> torch.Tensor:
    """Order low-contribution blocks first and co-change within quantile buckets."""

    block_count, observations = signature.shape
    scalar = signature.float().mean(dim=1)
    ranked = torch.argsort(scalar, stable=True)
    if bucket_count <= 0:
        return ranked
    capacity = math.ceil(block_count / bucket_count)
    ordered: list[int] = []
    dominant = (
        signature.float().argmax(dim=1)
        if observations
        else torch.zeros(block_count, dtype=torch.long)
    )
    for start in range(0, block_count, capacity):
        members = ranked[start : start + capacity].tolist()
        members.sort(
            key=lambda index: (
                int(dominant[index]),
                float(scalar[index]),
                int(index),
            )
        )
        ordered.extend(members)
    return torch.tensor(ordered, dtype=torch.long)


def contribution_permutation(
    temporal_delta_energy: torch.Tensor,
    weight_energy: torch.Tensor,
    candidate: ConcentrationCandidate,
) -> torch.Tensor:
    """Build a deterministic calibration-frozen channel permutation."""

    candidate.validate()
    if temporal_delta_energy.ndim != 2:
        raise ValueError("temporal_delta_energy must be [channels, observations]")
    width = temporal_delta_energy.shape[0]
    if weight_energy.ndim != 1 or weight_energy.numel() != width:
        raise ValueError("weight energy width mismatch")
    if torch.any(temporal_delta_energy < 0) or torch.any(weight_energy < 0):
        raise ValueError("contribution inputs must be non-negative")
    if candidate.mode == "identity":
        return torch.arange(width)
    if candidate.mode == "stability":
        return torch.argsort(
            temporal_delta_energy.float().mean(dim=1),
            stable=True,
        )
    if candidate.mode == "cochange":
        return cochange_permutation(temporal_delta_energy)

    microblock = candidate.microblock
    if width % microblock:
        raise ValueError(
            f"width {width} must be divisible by microblock {microblock}"
        )
    contribution = temporal_delta_energy.float() * weight_energy.float()[:, None]
    if microblock == 1:
        block_signature = contribution
    else:
        block_signature = contribution.reshape(
            width // microblock,
            microblock,
            contribution.shape[1],
        ).sum(dim=1)
    if block_signature.shape[0] % candidate.local_partitions:
        raise ValueError(
            f"block count {block_signature.shape[0]} must be divisible by "
            f"local partitions {candidate.local_partitions}"
        )
    if candidate.local_partitions == 1:
        block_order = _bucketed_block_order(
            block_signature,
            candidate.bucket_count,
        )
    else:
        partition_size = block_signature.shape[0] // candidate.local_partitions
        local_orders = []
        for partition in range(candidate.local_partitions):
            start = partition * partition_size
            stop = start + partition_size
            local_orders.append(
                _bucketed_block_order(
                    block_signature[start:stop],
                    candidate.bucket_count,
                )
                + start
            )
        block_order = torch.cat(local_orders)
    if microblock == 1:
        permutation = block_order
    else:
        offsets = torch.arange(microblock, dtype=torch.long)
        permutation = (block_order[:, None] * microblock + offsets).reshape(-1)
    validate_permutation(permutation, width)
    return permutation


def grouped_contribution_permutations(
    temporal_delta_energy: Mapping[str, torch.Tensor],
    weight_energy: Mapping[str, torch.Tensor],
    candidate: ConcentrationCandidate,
) -> dict[str, torch.Tensor]:
    """Build one permutation per shared activation group."""

    result = {}
    for group, signature in temporal_delta_energy.items():
        weights = weight_energy.get(group)
        if weights is None:
            raise KeyError(f"missing weight energy for {group}")
        result[group] = contribution_permutation(signature, weights, candidate)
    return result


class TemporalDeltaStream:
    """Stream exact inter-denoise activation deltas from shared Linear inputs."""

    def __init__(
        self,
        grouped_targets: Mapping[str, Iterable[LinearTarget]],
        callback: Callable[[str, int, torch.Tensor], None],
    ):
        self.grouped_targets = {
            group: list(values) for group, values in grouped_targets.items()
        }
        self.callback = callback
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._previous: dict[str, torch.Tensor] = {}
        self._steps: defaultdict[str, int] = defaultdict(int)

    def install(self) -> None:
        if self._handles:
            raise RuntimeError("delta stream is already installed")
        for group, targets in self.grouped_targets.items():
            if not targets:
                continue

            def hook(_module, args, key=group):
                value = args[0].detach()
                previous = self._previous.get(key)
                step = self._steps[key]
                if previous is not None:
                    self.callback(key, step, value - previous)
                self._previous[key] = value.clone()
                self._steps[key] = step + 1

            self._handles.append(
                targets[0].module.register_forward_pre_hook(hook)
            )

    def begin_request(self) -> None:
        self._previous.clear()
        self._steps.clear()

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


class ContributionSignatureAccumulator:
    """Average exact per-channel delta energy by denoise transition."""

    def __init__(self):
        self._sum: dict[tuple[str, int], torch.Tensor] = {}
        self._count: defaultdict[tuple[str, int], int] = defaultdict(int)

    def observe(self, group: str, step: int, delta: torch.Tensor) -> None:
        flat = delta.reshape(-1, delta.shape[-1]).float()
        energy = flat.square().sum(dim=0).cpu()
        key = (group, step)
        if key not in self._sum:
            self._sum[key] = energy
        else:
            self._sum[key].add_(energy)
        self._count[key] += 1

    def finalize(self) -> dict[str, torch.Tensor]:
        grouped: defaultdict[str, list[tuple[int, torch.Tensor]]] = defaultdict(list)
        for (group, step), total in self._sum.items():
            grouped[group].append((step, total / self._count[(group, step)]))
        return {
            group: torch.stack(
                [value for _step, value in sorted(values)],
                dim=1,
            )
            for group, values in grouped.items()
        }


def row_channel_contribution_energy(
    delta: torch.Tensor,
    weight_energy: torch.Tensor,
    row_tile: int,
) -> torch.Tensor:
    """Reduce an activation delta to weighted energy per BM group/channel."""

    if delta.ndim < 2:
        raise ValueError("delta must have at least two dimensions")
    if row_tile <= 0:
        raise ValueError("row_tile must be positive")
    width = delta.shape[-1]
    if weight_energy.ndim != 1 or weight_energy.numel() != width:
        raise ValueError("weight energy width mismatch")
    rows = delta.numel() // width
    row_groups = math.ceil(rows / row_tile)
    padded_rows = row_groups * row_tile
    flat = delta.reshape(rows, width).float()
    padded = torch.nn.functional.pad(
        flat.square(),
        (0, 0, 0, padded_rows - rows),
    )
    return (
        padded.reshape(row_groups, row_tile, width).sum(dim=1)
        * weight_energy.to(flat.device)[None, :]
    )


def pack_tile_contribution_energy(
    row_channel_energy: torch.Tensor,
    permutation: torch.Tensor,
    channel_tile: int,
) -> torch.Tensor:
    """Pack per-channel energy into reordered BK tiles."""

    if row_channel_energy.ndim != 2:
        raise ValueError("row_channel_energy must be [row_groups, channels]")
    if channel_tile <= 0:
        raise ValueError("channel_tile must be positive")
    width = row_channel_energy.shape[1]
    validate_permutation(permutation, width)
    channel_groups = math.ceil(width / channel_tile)
    padded_width = channel_groups * channel_tile
    per_channel = row_channel_energy.index_select(
        1,
        permutation.to(row_channel_energy.device),
    )
    per_channel = torch.nn.functional.pad(
        per_channel,
        (0, padded_width - width),
    )
    return per_channel.reshape(
        row_channel_energy.shape[0],
        channel_groups,
        channel_tile,
    ).sum(dim=2)


def tile_contribution_energy(
    delta: torch.Tensor,
    weight_energy: torch.Tensor,
    permutation: torch.Tensor,
    row_tile: int,
    channel_tile: int,
) -> torch.Tensor:
    """Return exact proxy energy for every BM x BK activation tile."""

    return pack_tile_contribution_energy(
        row_channel_contribution_energy(delta, weight_energy, row_tile),
        permutation,
        channel_tile,
    )


def static_tile_order(calibration_energy: torch.Tensor) -> torch.Tensor:
    """Freeze stable-to-volatile K-tile order for each BM row group."""

    if calibration_energy.ndim != 2:
        raise ValueError("calibration energy must be [row_groups, channel_groups]")
    return torch.argsort(calibration_energy.float(), dim=1, stable=True)


def reused_energy_fraction(
    heldout_energy: torch.Tensor,
    frozen_order: torch.Tensor,
    reuse_ratio: float,
) -> float:
    """Return held-out contribution energy placed in statically reused tiles."""

    if heldout_energy.shape != frozen_order.shape:
        raise ValueError("energy/order shape mismatch")
    if not 0.0 <= reuse_ratio <= 1.0:
        raise ValueError("reuse_ratio must be in [0, 1]")
    channel_groups = heldout_energy.shape[1]
    reuse_count = reuse_tile_count(channel_groups, reuse_ratio)
    total = heldout_energy.double().sum()
    if total.item() == 0 or reuse_count == 0:
        return 0.0
    indices = frozen_order[:, :reuse_count].to(heldout_energy.device)
    reused = heldout_energy.gather(1, indices).double().sum()
    return float((reused / total).item())


def matched_loss_reuse(
    curve: Mapping[float, float],
    loss_limit: float,
) -> float:
    """Return the largest reuse ratio whose reused-energy loss is admissible."""

    admissible = [
        float(ratio)
        for ratio, loss in curve.items()
        if float(loss) <= float(loss_limit) + 1e-15
    ]
    return max(admissible, default=0.0)


def bootstrap_lower_bound(
    values: Iterable[float],
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 195,
) -> float:
    """Task-bootstrap lower confidence bound of the mean."""

    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot bootstrap an empty sequence")
    if array.size == 1:
        return float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    return float(np.quantile(array[indices].mean(axis=1), 1.0 - confidence))
