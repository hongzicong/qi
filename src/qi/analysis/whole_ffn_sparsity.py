"""Whole-FFN block-sparsity teachers, routers, and reference execution."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .ffn_hotness import (
    LayerKey,
    _DynamicMetricStats,
    _gate_matrix,
    _gate_weighted_column_norm,
    _mask_jaccard,
)

WHOLE_FFN_ORACLE_METHODS = frozenset({
    "activation", "contribution", "residual_greedy", "signed_marginal",
    "residual_drop_greedy",
})
WHOLE_FFN_ROUTER_KINDS = frozenset({"linear", "mlp"})


@dataclass(frozen=True)
class WholeFFNSelectionConfig:
    """Fixed-budget group/block selection contract."""

    method: str
    keep_ratio: float
    token_group_size: int = 32
    neuron_block_size: int = 64
    greedy_batch_ratio: float = 0.01
    swap_refinement_steps: int = 32

    def __post_init__(self) -> None:
        if self.method not in WHOLE_FFN_ORACLE_METHODS:
            raise ValueError(f"Unsupported whole-FFN oracle method {self.method!r}")
        if not 0.0 < float(self.keep_ratio) <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if int(self.token_group_size) <= 0:
            raise ValueError("token_group_size must be positive")
        if int(self.neuron_block_size) <= 0:
            raise ValueError("neuron_block_size must be positive")
        if not 0.0 < float(self.greedy_batch_ratio) <= 1.0:
            raise ValueError("greedy_batch_ratio must be in (0, 1]")
        if int(self.swap_refinement_steps) < 0:
            raise ValueError("swap_refinement_steps must be non-negative")


def _group_ranges(token_count: int, group_size: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + group_size, token_count))
        for start in range(0, token_count, group_size)
    ]


def _block_geometry(
    width: int, block_size: int, keep_ratio: float
) -> tuple[int, int]:
    if width % block_size != 0:
        raise ValueError(
            f"FFN width {width} must be divisible by block size {block_size}"
        )
    block_count = width // block_size
    kept = min(block_count, max(1, math.ceil(block_count * keep_ratio)))
    return block_count, kept


def _expand_block_mask(
    block_mask: torch.Tensor, block_size: int
) -> torch.Tensor:
    return block_mask.repeat_interleave(block_size, dim=-1)


def _validate_block_indices(
    block_indices: torch.Tensor,
    *,
    width: int,
    block_size: int,
) -> torch.Tensor:
    """Validate an exact partition of FFN neurons into equal-sized blocks."""

    value = torch.as_tensor(block_indices, dtype=torch.long)
    expected = (width // block_size, block_size)
    if width % block_size != 0 or tuple(value.shape) != expected:
        raise ValueError(
            f"Expected block indices {expected} for width={width}, "
            f"got {tuple(value.shape)}"
        )
    flattened = value.flatten()
    if not torch.equal(
        torch.sort(flattened).values,
        torch.arange(width, dtype=torch.long),
    ):
        raise ValueError("Block indices must be a permutation of every neuron")
    return value


def execute_selected_full_ffn(
    *,
    ffn_input: torch.Tensor,
    input_linear: nn.Linear,
    activation_fn: nn.Module,
    output_linear: nn.Linear,
    neuron_mask: torch.Tensor,
) -> torch.Tensor:
    """Execute matched W1 rows and W2 columns for shared-mask token groups."""

    if ffn_input.ndim != 3 or ffn_input.shape[0] != 1:
        raise ValueError(
            "Whole-FFN reference execution requires input [1, tokens, hidden]"
        )
    token_count = int(ffn_input.shape[1])
    width = int(input_linear.out_features)
    if neuron_mask.shape != (token_count, width):
        raise ValueError(
            f"Expected mask {(token_count, width)}, got {tuple(neuron_mask.shape)}"
        )
    if output_linear.in_features != width:
        raise ValueError("W1 output width and W2 input width must match")
    if neuron_mask.all():
        return output_linear(activation_fn(input_linear(ffn_input)))

    parts: list[torch.Tensor] = []
    start = 0
    while start < token_count:
        end = start + 1
        while end < token_count and torch.equal(
            neuron_mask[start], neuron_mask[end]
        ):
            end += 1
        indices = torch.nonzero(neuron_mask[start], as_tuple=False).flatten()
        if indices.numel() == 0:
            raise ValueError("Every token group must keep at least one neuron")
        w1 = input_linear.weight.index_select(0, indices)
        b1 = (
            input_linear.bias.index_select(0, indices)
            if input_linear.bias is not None else None
        )
        hidden = activation_fn(F.linear(ffn_input[:, start:end], w1, b1))
        w2 = output_linear.weight.index_select(1, indices)
        parts.append(F.linear(hidden, w2, output_linear.bias))
        start = end
    return torch.cat(parts, dim=1)


def _block_mass_scores(
    token_scores: torch.Tensor,
    *,
    start: int,
    end: int,
    block_count: int,
    block_size: int,
) -> torch.Tensor:
    return token_scores[start:end].reshape(
        end - start, block_count, block_size
    ).sum(dim=(0, 2))


def _arbitrary_block_mass_scores(
    token_scores: torch.Tensor,
    *,
    start: int,
    end: int,
    block_indices: torch.Tensor,
) -> torch.Tensor:
    flat = block_indices.flatten().to(device=token_scores.device)
    selected = token_scores[start:end].index_select(1, flat)
    return selected.reshape(
        end - start,
        block_indices.shape[0],
        block_indices.shape[1],
    ).sum(dim=(0, 2))


def _signed_marginal_block_scores(
    *,
    activation: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    block_indices: torch.Tensor,
    score_chunk_blocks: int = 16,
) -> torch.Tensor:
    """Score blocks by their exact one-block reduction in squared FFN error.

    The computation is chunked over blocks so video FFNs do not materialize a
    [tokens, blocks, hidden] tensor for all 14,336 neurons at once.
    """

    token_count = int(activation.shape[0])
    block_count, block_size = map(int, block_indices.shape)
    hidden = int(weight.shape[0])
    full = (activation @ weight.detach().float().transpose(0, 1)) * gate
    rows: list[torch.Tensor] = []
    weight_t = weight.detach().float().transpose(0, 1)
    for block_start in range(0, block_count, score_chunk_blocks):
        block_end = min(block_start + score_chunk_blocks, block_count)
        current = block_indices[block_start:block_end].flatten().to(
            device=activation.device
        )
        block_chunk = block_end - block_start
        current_activation = activation.index_select(1, current).reshape(
            token_count, block_chunk, block_size
        )
        current_weight = weight_t.index_select(0, current).reshape(
            block_chunk, block_size, hidden
        )
        outputs = torch.einsum(
            "tcb,cbh->tch", current_activation, current_weight
        )
        outputs = outputs * gate[:, None, :]
        rows.append(
            (
                2.0 * (outputs * full[:, None, :]).sum(dim=(0, 2))
                - outputs.square().sum(dim=(0, 2))
            ).detach()
        )
    return torch.cat(rows)


def _residual_greedy_block_scores(
    *,
    activation: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    block_size: int,
    kept_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select blocks by exact reduction of group squared output error."""

    token_count, width = activation.shape
    block_count = width // block_size
    hidden = int(weight.shape[0])
    block_outputs = torch.einsum(
        "gnb,nbh->gnh",
        activation.reshape(token_count, block_count, block_size),
        weight.detach().float().transpose(0, 1).reshape(
            block_count, block_size, hidden
        ),
    )
    block_outputs = block_outputs * gate[:, None, :]
    residual = block_outputs.sum(dim=1)
    selected = torch.zeros(
        block_count, dtype=torch.bool, device=activation.device
    )
    first_scores: torch.Tensor | None = None
    for _ in range(kept_blocks):
        scores = (
            2.0 * (block_outputs * residual[:, None, :]).sum(dim=(0, 2))
            - block_outputs.square().sum(dim=(0, 2))
        )
        if first_scores is None:
            first_scores = scores.detach().clone()
        scores = scores.masked_fill(selected, -torch.inf)
        # Keep the chosen index on-device. Calling .item() here introduces one
        # host/device synchronization per greedy block, layer, and denoising
        # step and makes the oracle almost entirely CPU-latency bound.
        chosen = torch.argmax(scores)
        selected[chosen] = True
        residual = residual - block_outputs[:, chosen, :]
    assert first_scores is not None
    return selected, first_scores


def _materialize_arbitrary_block_outputs(
    *,
    activation: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    block_indices: torch.Tensor,
    max_elements: int = 180_000_000,
) -> torch.Tensor:
    """Materialize gated block outputs for the bounded action-oracle path."""

    token_count = int(activation.shape[0])
    block_count, block_size = map(int, block_indices.shape)
    hidden = int(weight.shape[0])
    elements = token_count * block_count * hidden
    if elements > max_elements:
        raise MemoryError(
            "residual_drop_greedy would materialize "
            f"{elements:,} float elements; use the action expert or a "
            "chunked video-specific oracle"
        )
    flat = block_indices.flatten().to(device=activation.device)
    current_activation = activation.index_select(1, flat).reshape(
        token_count, block_count, block_size
    )
    current_weight = (
        weight.detach()
        .float()
        .transpose(0, 1)
        .index_select(0, flat)
        .reshape(block_count, block_size, hidden)
    )
    outputs = torch.einsum(
        "tcb,cbh->tch", current_activation, current_weight
    )
    return outputs * gate[:, None, :]


def _refine_residual_drop_mask(
    *,
    block_outputs: torch.Tensor,
    dropped: torch.Tensor,
    residual: torch.Tensor,
    block_norms: torch.Tensor,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Improve a fixed-budget cold set with exact one-for-one swaps."""

    if steps <= 0 or not dropped.any() or dropped.all():
        return dropped, residual
    for _ in range(steps):
        inner = (block_outputs * residual[:, None, :]).sum(dim=(0, 2))
        add_back_change = block_norms - 2.0 * inner
        add_back_change = add_back_change.masked_fill(~dropped, torch.inf)
        cold = torch.argmin(add_back_change)
        residual_without = residual - block_outputs[:, cold, :]

        inner_without = (
            block_outputs * residual_without[:, None, :]
        ).sum(dim=(0, 2))
        drop_change = block_norms + 2.0 * inner_without
        drop_change = drop_change.masked_fill(dropped, torch.inf)
        hot = torch.argmin(drop_change)
        total_change = add_back_change[cold] + drop_change[hot]
        tolerance = 1e-8 * max(
            float(residual.square().sum().item()), 1.0
        )
        if float(total_change.item()) >= -tolerance:
            break
        dropped[cold] = False
        dropped[hot] = True
        residual = residual_without + block_outputs[:, hot, :]
    return dropped, residual


def residual_drop_greedy_block_masks(
    *,
    activation: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    block_indices: torch.Tensor,
    kept_blocks: Sequence[int],
    greedy_batch_ratio: float = 0.01,
    swap_refinement_steps: int = 32,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Return fixed-budget masks from one joint residual-drop trajectory.

    The dense FFN state and all block contributions are built once.  Removal
    snapshots are nested before optional fixed-budget swap refinement.
    """

    block_count = int(block_indices.shape[0])
    targets = sorted({int(value) for value in kept_blocks}, reverse=True)
    if not targets or targets[0] > block_count or targets[-1] <= 0:
        raise ValueError("kept_blocks must contain values in [1, block_count]")
    block_outputs = _materialize_arbitrary_block_outputs(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=block_indices,
    )
    block_norms = block_outputs.square().sum(dim=(0, 2))
    dropped = torch.zeros(
        block_count, dtype=torch.bool, device=activation.device
    )
    residual = torch.zeros_like(block_outputs[:, 0, :])
    target_drops = sorted({block_count - value for value in targets})
    snapshots: dict[int, torch.Tensor] = {}
    if 0 in target_drops:
        snapshots[0] = dropped.clone()
    batch_size = max(1, math.ceil(block_count * greedy_batch_ratio))
    dropped_count = 0
    for target_drop in target_drops:
        while dropped_count < target_drop:
            take = min(batch_size, target_drop - dropped_count)
            inner = (block_outputs * residual[:, None, :]).sum(dim=(0, 2))
            delta = block_norms + 2.0 * inner
            delta = delta.masked_fill(dropped, torch.inf)
            indices = torch.topk(
                delta, k=take, largest=False, sorted=False
            ).indices
            dropped[indices] = True
            residual = residual + block_outputs[:, indices, :].sum(dim=1)
            dropped_count += take
        snapshots[target_drop] = dropped.clone()

    masks: dict[int, torch.Tensor] = {}
    for kept in targets:
        current_dropped = snapshots[block_count - kept].clone()
        current_residual = block_outputs[:, current_dropped, :].sum(dim=1)
        current_dropped, _ = _refine_residual_drop_mask(
            block_outputs=block_outputs,
            dropped=current_dropped,
            residual=current_residual,
            block_norms=block_norms,
            steps=swap_refinement_steps,
        )
        masks[kept] = ~current_dropped
    return masks, block_norms.detach()


def _residual_drop_greedy_block_scores(
    *,
    activation: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    block_indices: torch.Tensor,
    kept_blocks: int,
    greedy_batch_ratio: float,
    swap_refinement_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    masks, scores = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=block_indices,
        kept_blocks=(kept_blocks,),
        greedy_batch_ratio=greedy_batch_ratio,
        swap_refinement_steps=swap_refinement_steps,
    )
    return masks[kept_blocks], scores


class WholeFFNOracleController:
    """Dense-state teacher plus exact matched-row/column sparse replay."""

    def __init__(
        self,
        config: WholeFFNSelectionConfig,
        *,
        target_experts: Sequence[str] = ("action",),
        preserve_dense: bool = False,
        collect_metrics: bool = True,
        capture_router_data: bool = False,
        tile_sizes: Sequence[int] = (16, 32, 64, 128),
        block_assignments: Mapping[LayerKey, torch.Tensor] | None = None,
    ) -> None:
        self.config = config
        self.target_experts = frozenset(str(v) for v in target_experts)
        self.preserve_dense = bool(preserve_dense)
        self.collect_metrics = bool(collect_metrics)
        self.capture_router_data = bool(capture_router_data)
        self.tile_sizes = tuple(sorted({int(v) for v in tile_sizes}))
        self.block_assignments = {
            (str(expert), int(layer)): torch.as_tensor(value, dtype=torch.long)
            for (expert, layer), value in (block_assignments or {}).items()
        }
        self.query_id = "unknown"
        self._query_meta: dict[str, Any] | None = None
        self._action_step = -1
        self.last_masks: dict[LayerKey, torch.Tensor] = {}
        self._metrics: dict[LayerKey, _DynamicMetricStats] = {}
        self._previous_masks: dict[LayerKey, torch.Tensor] = {}
        self._tile_sums: dict[LayerKey, dict[int, float]] = {}
        self._call_counts: dict[LayerKey, int] = {}
        self._call_unique_block_sums: dict[LayerKey, float] = {}
        self._call_summed_block_sums: dict[LayerKey, float] = {}
        self._logical_keep_sums: dict[LayerKey, float] = {}
        self._query_unions: dict[LayerKey, torch.Tensor] = {}
        self._query_records: list[dict[str, Any]] = []
        self._router_records: list[dict[str, Any]] = []

    def begin_query(self, query_id: str, **metadata: Any) -> None:
        if self._query_meta is not None:
            raise RuntimeError("Previous whole-FFN query was not ended")
        self.query_id = str(query_id)
        self._query_meta = {"query_id": self.query_id, **metadata}
        self._action_step = -1
        self.last_masks = {}
        self._previous_masks = {}
        self._query_unions = {}

    def end_query(self) -> list[dict[str, Any]]:
        if self._query_meta is None:
            raise RuntimeError("No active whole-FFN query")
        rows = [
            {
                "expert": expert,
                "layer": layer,
                "full_union": float(union.float().mean().item()),
            }
            for (expert, layer), union in sorted(self._query_unions.items())
        ]
        self._query_records.append({"metadata": self._query_meta, "rows": rows})
        self._query_meta = None
        self._previous_masks = {}
        self._query_unions = {}
        return rows

    def _select_mask(
        self,
        *,
        key: LayerKey,
        activation: torch.Tensor,
        contribution: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[tuple[int, int]],
        torch.Tensor,
    ]:
        token_count, width = activation.shape
        default_indices = torch.arange(width, dtype=torch.long).reshape(
            -1, self.config.neuron_block_size
        )
        block_indices = _validate_block_indices(
            self.block_assignments.get(key, default_indices),
            width=width,
            block_size=self.config.neuron_block_size,
        )
        block_count = int(block_indices.shape[0])
        kept_blocks = min(
            block_count,
            max(1, math.ceil(block_count * self.config.keep_ratio)),
        )
        mask = torch.zeros(
            (token_count, width), dtype=torch.bool, device=activation.device
        )
        score_rows: list[torch.Tensor] = []
        block_mask_rows: list[torch.Tensor] = []
        ranges = _group_ranges(token_count, self.config.token_group_size)
        for start, end in ranges:
            if self.config.method == "residual_greedy":
                if key in self.block_assignments:
                    raise ValueError(
                        "Arbitrary blocks require signed_marginal; iterative "
                        "residual_greedy only supports contiguous blocks"
                    )
                chosen, scores = _residual_greedy_block_scores(
                    activation=activation[start:end],
                    gate=gate[start:end],
                    weight=weight,
                    block_size=self.config.neuron_block_size,
                    kept_blocks=kept_blocks,
                )
            elif self.config.method == "residual_drop_greedy":
                chosen, scores = _residual_drop_greedy_block_scores(
                    activation=activation[start:end],
                    gate=gate[start:end],
                    weight=weight,
                    block_indices=block_indices,
                    kept_blocks=kept_blocks,
                    greedy_batch_ratio=self.config.greedy_batch_ratio,
                    swap_refinement_steps=(
                        self.config.swap_refinement_steps
                    ),
                )
            elif self.config.method == "signed_marginal":
                scores = _signed_marginal_block_scores(
                    activation=activation[start:end],
                    gate=gate[start:end],
                    weight=weight,
                    block_indices=block_indices,
                )
                indices = torch.topk(scores, k=kept_blocks).indices
                chosen = torch.zeros(
                    block_count, dtype=torch.bool, device=activation.device
                )
                chosen[indices] = True
            else:
                source = (
                    activation.abs()
                    if self.config.method == "activation"
                    else contribution
                )
                scores = _arbitrary_block_mass_scores(
                    source,
                    start=start,
                    end=end,
                    block_indices=block_indices,
                )
                indices = torch.topk(scores, k=kept_blocks).indices
                chosen = torch.zeros(
                    block_count, dtype=torch.bool, device=activation.device
                )
                chosen[indices] = True
            chosen_neurons = block_indices.to(activation.device)[chosen].flatten()
            mask[start:end, chosen_neurons] = True
            score_rows.append(scores.detach())
            block_mask_rows.append(chosen.detach())
        return mask, score_rows, ranges, torch.stack(block_mask_rows)

    def _record(
        self,
        *,
        key: LayerKey,
        contribution: torch.Tensor,
        mask: torch.Tensor,
        full_gated: torch.Tensor,
        selected_gated: torch.Tensor,
        block_masks: torch.Tensor,
    ) -> None:
        normalized = contribution / contribution.sum(
            dim=-1, keepdim=True
        ).clamp_min_(1e-12)
        coverage = normalized.masked_fill(~mask, 0.0).sum(dim=-1)
        error = torch.linalg.vector_norm(
            selected_gated - full_gated, dim=-1
        ) / torch.linalg.vector_norm(full_gated, dim=-1).clamp_min_(1e-12)
        stats = self._metrics.setdefault(key, _DynamicMetricStats())
        stats.update_values(
            coverage.detach().cpu().numpy(), error.detach().cpu().numpy()
        )
        previous = self._previous_masks.get(key)
        stats.update_structure(
            chunk_union=float(mask.any(dim=0).float().mean().item()),
            position_jaccard=(
                _mask_jaccard(mask[:-1], mask[1:]).detach().cpu().numpy()
                if mask.shape[0] > 1
                else np.empty(0, dtype=np.float32)
            ),
            adjacent_step_jaccard=(
                _mask_jaccard(previous, mask).detach().cpu().numpy()
                if previous is not None and previous.shape == mask.shape
                else None
            ),
        )
        self._previous_masks[key] = mask.detach().clone()
        union = mask.any(dim=0)
        sums = self._tile_sums.setdefault(key, {})
        width = int(mask.shape[1])
        for tile_size in self.tile_sizes:
            if width % tile_size != 0:
                continue
            active = union.reshape(-1, tile_size).any(dim=1)
            sums[tile_size] = sums.get(tile_size, 0.0) + float(
                active.float().mean().item()
            )
        self._call_counts[key] = self._call_counts.get(key, 0) + 1
        self._logical_keep_sums[key] = (
            self._logical_keep_sums.get(key, 0.0)
            + float(mask.float().mean().item())
        )
        self._call_unique_block_sums[key] = (
            self._call_unique_block_sums.get(key, 0.0)
            + float(block_masks.any(dim=0).float().mean().item())
        )
        self._call_summed_block_sums[key] = (
            self._call_summed_block_sums.get(key, 0.0)
            + float(
                block_masks.float().sum().item()
                / max(int(block_masks.shape[1]), 1)
            )
        )

    def _update_query_union(
        self, key: LayerKey, mask: torch.Tensor
    ) -> None:
        """Track the full-query working set independently of metric capture."""

        union = mask.any(dim=0).detach()
        old_union = self._query_unions.get(key)
        self._query_unions[key] = (
            union.clone() if old_union is None else old_union | union
        )

    @torch.inference_mode()
    def process_full_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        input_linear: nn.Linear,
        activation_fn: nn.Module,
        output_linear: nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        dense_activation = activation_fn(input_linear(ffn_input))
        full_output = output_linear(dense_activation)
        if expert_name not in self.target_experts:
            return full_output
        if self._query_meta is None:
            raise RuntimeError("begin_query() must precede whole-FFN execution")
        if ffn_input.shape[0] != 1:
            raise ValueError("Whole-FFN oracle currently requires batch size 1")
        if expert_name == "action" and layer_idx == 0:
            self._action_step += 1

        key = (str(expert_name), int(layer_idx))
        activation = dense_activation[0].detach().float()
        token_count = int(activation.shape[0])
        gate = _gate_matrix(gate_mlp, token_count)
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, token_count
        )
        contribution = (
            activation.abs() * column_norm.unsqueeze(0)
            if column_norm.ndim == 1
            else activation.abs() * column_norm
        )
        mask, block_scores, ranges, block_masks = self._select_mask(
            key=key,
            activation=activation,
            contribution=contribution,
            gate=gate,
            weight=output_linear.weight,
        )
        selected_output = execute_selected_full_ffn(
            ffn_input=ffn_input,
            input_linear=input_linear,
            activation_fn=activation_fn,
            output_linear=output_linear,
            neuron_mask=mask,
        )
        self.last_masks[key] = mask.detach().cpu()
        self._update_query_union(key, mask)
        if self.collect_metrics:
            self._record(
                key=key,
                contribution=contribution,
                mask=mask,
                full_gated=full_output[0].float() * gate,
                selected_gated=selected_output[0].float() * gate,
                block_masks=block_masks,
            )
        if self.capture_router_data:
            block_size = self.config.neuron_block_size
            for scores, (start, end), block_mask in zip(
                block_scores, ranges, block_masks
            ):
                self._router_records.append({
                    "query_id": self.query_id,
                    "expert": str(expert_name),
                    "layer": int(layer_idx),
                    "action_step": int(self._action_step),
                    "group_start": int(start),
                    "group_end": int(end),
                    "pooled_input": ffn_input[0, start:end].mean(dim=0)
                    .detach().to(device="cpu", dtype=torch.float16),
                    "target_blocks": block_mask.detach().cpu(),
                    "target_scores": scores.detach().to(
                        device="cpu", dtype=torch.float32
                    ),
                })
        return full_output if self.preserve_dense else selected_output

    def export(self) -> dict[str, Any]:
        if self._query_meta is not None:
            raise RuntimeError("Cannot export during an active query")
        layers: dict[str, Any] = {}
        for (expert, layer_idx), stats in sorted(self._metrics.items()):
            key = (expert, layer_idx)
            calls = max(self._call_counts.get(key, 0), 1)
            layers[f"{expert}.{layer_idx:02d}"] = {
                "expert": expert,
                "layer_idx": layer_idx,
                **stats.export(),
                "logical_keep_ratio_mean": (
                    self._logical_keep_sums.get(key, 0.0) / calls
                ),
                "tile_active_mean": {
                    str(tile): value / calls
                    for tile, value in self._tile_sums.get(key, {}).items()
                },
                "call_unique_block_ratio_mean": (
                    self._call_unique_block_sums.get(key, 0.0) / calls
                ),
                "call_summed_block_read_ratio_mean": (
                    self._call_summed_block_sums.get(key, 0.0) / calls
                ),
            }
        return {
            "schema": "fastwam_whole_ffn_oracle_v1",
            "config": asdict(self.config),
            "preserve_dense": self.preserve_dense,
            "layers": layers,
            "queries": self._query_records,
            "router_records": self._router_records,
        }


class WholeFFNRouter(nn.Module):
    """Small pre-W1 router returning one logit per neuron block."""

    def __init__(
        self,
        hidden_dim: int,
        block_count: int,
        *,
        kind: str = "mlp",
        router_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if kind not in WHOLE_FFN_ROUTER_KINDS:
            raise ValueError(f"Unsupported router kind {kind!r}")
        self.hidden_dim = int(hidden_dim)
        self.block_count = int(block_count)
        self.kind = str(kind)
        if kind == "linear":
            self.net = nn.Linear(hidden_dim, block_count)
        else:
            self.net = nn.Sequential(
                nn.Linear(hidden_dim, router_hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(router_hidden_dim, block_count),
            )

    def forward(self, pooled_input: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_input)


class WholeFFNRouterController:
    """Route before W1, then execute matched selected W1/W2 weights."""

    def __init__(
        self,
        routers: Mapping[LayerKey, WholeFFNRouter],
        *,
        keep_ratio: float,
        token_group_size: int = 32,
        neuron_block_size: int = 64,
        target_experts: Sequence[str] = ("action",),
    ) -> None:
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        self.routers = dict(routers)
        self.keep_ratio = float(keep_ratio)
        self.token_group_size = int(token_group_size)
        self.neuron_block_size = int(neuron_block_size)
        self.target_experts = frozenset(str(v) for v in target_experts)
        self._query_meta: dict[str, Any] | None = None
        self.last_masks: dict[LayerKey, torch.Tensor] = {}
        self._query_unions: dict[LayerKey, torch.Tensor] = {}
        self._query_records: list[dict[str, Any]] = []

    def begin_query(self, query_id: str, **metadata: Any) -> None:
        if self._query_meta is not None:
            raise RuntimeError("Previous router query was not ended")
        self._query_meta = {"query_id": str(query_id), **metadata}
        self.last_masks = {}
        self._query_unions = {}

    def end_query(self) -> list[dict[str, Any]]:
        if self._query_meta is None:
            raise RuntimeError("No active router query")
        rows = [
            {
                "expert": expert,
                "layer": layer,
                "full_union": float(mask.float().mean().item()),
            }
            for (expert, layer), mask in sorted(self._query_unions.items())
        ]
        self._query_records.append({"metadata": self._query_meta, "rows": rows})
        self._query_meta = None
        self._query_unions = {}
        return rows

    @torch.inference_mode()
    def process_full_ffn(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        ffn_input: torch.Tensor,
        input_linear: nn.Linear,
        activation_fn: nn.Module,
        output_linear: nn.Linear,
        gate_mlp: torch.Tensor,
    ) -> torch.Tensor:
        del gate_mlp
        if expert_name not in self.target_experts:
            return output_linear(activation_fn(input_linear(ffn_input)))
        if self._query_meta is None:
            raise RuntimeError("begin_query() must precede router execution")
        if ffn_input.shape[0] != 1:
            raise ValueError("Whole-FFN router currently requires batch size 1")
        key = (str(expert_name), int(layer_idx))
        router = self.routers.get(key)
        if router is None:
            raise KeyError(f"Missing router for {key}")
        width = int(input_linear.out_features)
        block_count, kept_blocks = _block_geometry(
            width, self.neuron_block_size, self.keep_ratio
        )
        if router.block_count != block_count:
            raise ValueError(
                f"Router has {router.block_count} blocks, expected {block_count}"
            )
        token_count = int(ffn_input.shape[1])
        mask = torch.zeros(
            (token_count, width), dtype=torch.bool, device=ffn_input.device
        )
        router = router.to(device=ffn_input.device, dtype=ffn_input.dtype)
        for start, end in _group_ranges(token_count, self.token_group_size):
            pooled = ffn_input[0, start:end].mean(dim=0, keepdim=True)
            logits = router(pooled)[0]
            indices = torch.topk(logits, k=kept_blocks).indices
            blocks = torch.zeros(
                block_count, dtype=torch.bool, device=ffn_input.device
            )
            blocks[indices] = True
            mask[start:end] = _expand_block_mask(
                blocks.unsqueeze(0), self.neuron_block_size
            )
        output = execute_selected_full_ffn(
            ffn_input=ffn_input,
            input_linear=input_linear,
            activation_fn=activation_fn,
            output_linear=output_linear,
            neuron_mask=mask,
        )
        self.last_masks[key] = mask.detach().cpu()
        union = mask.any(dim=0)
        old_union = self._query_unions.get(key)
        self._query_unions[key] = (
            union.detach().clone() if old_union is None else old_union | union
        )
        return output

    def export(self) -> dict[str, Any]:
        if self._query_meta is not None:
            raise RuntimeError("Cannot export during an active query")
        return {
            "schema": "fastwam_whole_ffn_router_v1",
            "keep_ratio": self.keep_ratio,
            "token_group_size": self.token_group_size,
            "neuron_block_size": self.neuron_block_size,
            "queries": self._query_records,
        }
