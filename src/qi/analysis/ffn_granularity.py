"""Dense-preserving local quality frontier for FastWAM FFN block sizes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .ffn_hotness import _gate_matrix, _gate_weighted_column_norm
from .whole_ffn_sparsity import (
    _signed_marginal_block_scores,
    residual_drop_greedy_block_masks,
)


@dataclass(frozen=True)
class GranularityFrontierConfig:
    block_sizes: tuple[int, ...] = (1, 2, 4, 8, 16)
    keep_ratios: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90)
    sample_layers: tuple[int, ...] = (0, 7, 14, 21, 29)
    sample_steps: tuple[int, ...] = (0, 4, 9)
    greedy_batch_ratio: float = 0.01
    swap_refinement_steps: int = 0
    physical_tile_size: int = 16

    def __post_init__(self) -> None:
        if not self.block_sizes or any(value <= 0 for value in self.block_sizes):
            raise ValueError("block_sizes must be positive")
        if not self.keep_ratios or any(
            value <= 0.0 or value > 1.0 for value in self.keep_ratios
        ):
            raise ValueError("keep_ratios must be in (0, 1]")
        if not 0.0 < self.greedy_batch_ratio <= 1.0:
            raise ValueError("greedy_batch_ratio must be in (0, 1]")
        if self.swap_refinement_steps < 0:
            raise ValueError("swap_refinement_steps must be non-negative")
        if self.physical_tile_size <= 0:
            raise ValueError("physical_tile_size must be positive")


class GranularityFrontierObserver:
    """Evaluate multiple logical blocks/ratios from one dense FFN call."""

    def __init__(self, config: GranularityFrontierConfig) -> None:
        self.config = config
        self._query: dict[str, Any] | None = None
        self._action_step = -1
        self._rows: list[dict[str, Any]] = []
        self._queries: list[dict[str, Any]] = []

    def begin_query(self, query_id: str, **metadata: Any) -> None:
        if self._query is not None:
            raise RuntimeError("Previous frontier query was not ended")
        self._query = {"query_id": str(query_id), **metadata}
        self._action_step = -1

    def end_query(self) -> None:
        if self._query is None:
            raise RuntimeError("No active frontier query")
        self._queries.append(self._query)
        self._query = None

    @staticmethod
    def _neuron_mask(
        block_indices: torch.Tensor, block_mask: torch.Tensor, width: int
    ) -> torch.Tensor:
        mask = torch.zeros(
            width, dtype=torch.bool, device=block_mask.device
        )
        selected = block_indices.to(block_mask.device)[block_mask].flatten()
        mask[selected] = True
        return mask

    def _record_mask(
        self,
        *,
        expert_name: str,
        layer_idx: int,
        method: str,
        ratio: float,
        block_size: int,
        block_mask: torch.Tensor,
        block_indices: torch.Tensor,
        activation: torch.Tensor,
        contribution: torch.Tensor,
        gate: torch.Tensor,
        full_gated: torch.Tensor,
        output_linear: nn.Linear,
    ) -> None:
        width = int(activation.shape[1])
        neuron_mask = self._neuron_mask(block_indices, block_mask, width)
        selected = F.linear(
            activation * neuron_mask.unsqueeze(0),
            output_linear.weight.float(),
            (
                output_linear.bias.float()
                if output_linear.bias is not None
                else None
            ),
        ) * gate
        delta = selected - full_gated
        relative = torch.linalg.vector_norm(delta, dim=-1) / (
            torch.linalg.vector_norm(full_gated, dim=-1).clamp_min(1e-12)
        )
        normalized_contribution = contribution / contribution.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        coverage = normalized_contribution[:, neuron_mask].sum(dim=-1)
        tile_size = self.config.physical_tile_size
        physical = float("nan")
        if width % tile_size == 0:
            physical = float(
                neuron_mask.reshape(-1, tile_size)
                .any(dim=1)
                .float()
                .mean()
                .item()
            )
        cosine = float(
            F.cosine_similarity(
                selected.flatten(), full_gated.flatten(), dim=0
            ).item()
        )
        assert self._query is not None
        self._rows.append({
            **self._query,
            "expert": str(expert_name),
            "layer": int(layer_idx),
            "denoising_step": int(self._action_step),
            "method": str(method),
            "block_size": int(block_size),
            "requested_keep_ratio": float(ratio),
            "logical_keep_ratio": float(neuron_mask.float().mean().item()),
            "physical_tile_active_ratio": physical,
            "call_unique_block_ratio": float(block_mask.float().mean().item()),
            "call_summed_block_read_ratio": float(block_mask.float().mean().item()),
            "coverage_mean": float(coverage.mean().item()),
            "ffn_relative_error_mean": float(relative.mean().item()),
            "ffn_relative_error_p95": float(
                torch.quantile(relative, 0.95).item()
            ),
            "ffn_relative_error_max": float(relative.max().item()),
            "ffn_output_cosine": cosine,
            "ffn_error_sse": float(delta.square().sum().item()),
        })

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
        if expert_name != "action":
            return full_output
        if self._query is None:
            raise RuntimeError("begin_query() must precede frontier capture")
        if layer_idx == 0:
            self._action_step += 1
        if (
            layer_idx not in self.config.sample_layers
            or self._action_step not in self.config.sample_steps
        ):
            return full_output
        if ffn_input.shape[0] != 1:
            raise ValueError("Frontier observer requires batch size 1")

        activation = dense_activation[0].detach().float()
        token_count, width = map(int, activation.shape)
        gate = _gate_matrix(gate_mlp, token_count)
        full_gated = F.linear(
            activation,
            output_linear.weight.float(),
            (
                output_linear.bias.float()
                if output_linear.bias is not None else None
            ),
        ) * gate
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, token_count
        )
        contribution = activation.abs() * (
            column_norm.unsqueeze(0)
            if column_norm.ndim == 1
            else column_norm
        )
        for block_size in self.config.block_sizes:
            if width % block_size != 0:
                raise ValueError(
                    f"FFN width {width} is not divisible by block {block_size}"
                )
            block_indices = torch.arange(width).reshape(-1, block_size)
            block_count = int(block_indices.shape[0])
            kept_by_ratio = {
                ratio: min(
                    block_count,
                    max(1, math.ceil(block_count * ratio)),
                )
                for ratio in self.config.keep_ratios
            }
            residual_masks, _ = residual_drop_greedy_block_masks(
                activation=activation,
                gate=gate,
                weight=output_linear.weight,
                block_indices=block_indices,
                kept_blocks=tuple(kept_by_ratio.values()),
                greedy_batch_ratio=self.config.greedy_batch_ratio,
                swap_refinement_steps=self.config.swap_refinement_steps,
            )
            signed_scores = _signed_marginal_block_scores(
                activation=activation,
                gate=gate,
                weight=output_linear.weight,
                block_indices=block_indices,
            )
            for ratio, kept in kept_by_ratio.items():
                signed_mask = torch.zeros(
                    block_count, dtype=torch.bool, device=activation.device
                )
                signed_mask[torch.topk(signed_scores, k=kept).indices] = True
                for method, block_mask in (
                    ("residual_drop_greedy", residual_masks[kept]),
                    ("signed_marginal", signed_mask),
                ):
                    self._record_mask(
                        expert_name=expert_name,
                        layer_idx=layer_idx,
                        method=method,
                        ratio=ratio,
                        block_size=block_size,
                        block_mask=block_mask,
                        block_indices=block_indices,
                        activation=activation,
                        contribution=contribution,
                        gate=gate,
                        full_gated=full_gated,
                        output_linear=output_linear,
                    )
        return full_output

    def export(self) -> dict[str, Any]:
        if self._query is not None:
            raise RuntimeError("Cannot export during an active query")
        return {
            "schema": "fastwam_ffn_granularity_frontier_v1",
            "config": {
                "block_sizes": list(self.config.block_sizes),
                "keep_ratios": list(self.config.keep_ratios),
                "sample_layers": list(self.config.sample_layers),
                "sample_steps": list(self.config.sample_steps),
                "greedy_batch_ratio": self.config.greedy_batch_ratio,
                "swap_refinement_steps": self.config.swap_refinement_steps,
                "physical_tile_size": self.config.physical_tile_size,
            },
            "rows": self._rows,
            "queries": self._queries,
        }
