"""Calibration signatures and exact neuron-block permutations for FFN v2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .ffn_hotness import LayerKey, _gate_weighted_column_norm
from .whole_ffn_sparsity import _group_ranges, _validate_block_indices


BLOCK_ARTIFACT_SCHEMA = "fastwam_dynamic_ffn_blocks_v2"
SIGNATURE_SCHEMA = "fastwam_dynamic_ffn_signatures_v2"
PERMUTATION_METHODS = ("original", "random", "co_selection", "cancellation")


@dataclass
class _SignatureStats:
    signature: torch.Tensor
    score_sum: torch.Tensor
    top_frequency: torch.Tensor
    output_signature: torch.Tensor
    groups: int = 0
    calls: int = 0


def _output_weight_signature(
    weight: torch.Tensor,
    *,
    sketch_dim: int,
    seed: int,
    row_chunk: int = 512,
) -> torch.Tensor:
    """Return a cheap signed-hash sketch of every W2 column."""

    hidden, width = map(int, weight.shape)
    bucket = torch.arange(hidden, device=weight.device) % sketch_dim
    signs = torch.where(
        ((torch.arange(hidden, device=weight.device) * 1103515245 + seed) & 1)
        == 0,
        1.0,
        -1.0,
    )
    result = torch.zeros(
        width, sketch_dim, dtype=torch.float32, device="cpu"
    )
    weight_t = weight.detach().transpose(0, 1)
    for start in range(0, width, row_chunk):
        end = min(start + row_chunk, width)
        source = weight_t[start:end].float() * signs.unsqueeze(0)
        current = torch.zeros(
            end - start,
            sketch_dim,
            dtype=torch.float32,
            device=weight.device,
        )
        current.scatter_add_(
            1, bucket.unsqueeze(0).expand(end - start, -1), source
        )
        result[start:end] = current.cpu()
    result /= math.sqrt(max(hidden / sketch_dim, 1.0))
    return result


class DynamicFFNSignatureController:
    """Observe dense FFNs and accumulate bounded-memory routing signatures."""

    def __init__(
        self,
        *,
        target_experts: Sequence[str] = ("action",),
        token_group_sizes: Mapping[str, int] | None = None,
        signature_dim: int = 16,
        output_sketch_dim: int = 16,
        max_groups_per_layer: int = 256,
        top_ratio: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.target_experts = frozenset(str(value) for value in target_experts)
        self.token_group_sizes = {
            "action": 32,
            "video": 128,
            **{str(k): int(v) for k, v in (token_group_sizes or {}).items()},
        }
        self.signature_dim = int(signature_dim)
        self.output_sketch_dim = int(output_sketch_dim)
        self.max_groups_per_layer = int(max_groups_per_layer)
        self.top_ratio = float(top_ratio)
        self.seed = int(seed)
        self._stats: dict[LayerKey, _SignatureStats] = {}
        self._query: dict[str, Any] | None = None
        self._queries: list[dict[str, Any]] = []

    def begin_query(self, query_id: str, **metadata: Any) -> None:
        if self._query is not None:
            raise RuntimeError("Previous signature query was not ended")
        self._query = {"query_id": str(query_id), **metadata}

    def end_query(self) -> None:
        if self._query is None:
            raise RuntimeError("No active signature query")
        self._queries.append(self._query)
        self._query = None

    def _new_stats(
        self,
        *,
        key: LayerKey,
        width: int,
        weight: torch.Tensor,
        device: torch.device,
    ) -> _SignatureStats:
        layer_seed = self.seed + 1009 * key[1] + (
            7919 if key[0] == "video" else 0
        )
        return _SignatureStats(
            signature=torch.zeros(
                width, self.signature_dim, dtype=torch.float32, device=device
            ),
            score_sum=torch.zeros(width, dtype=torch.float32, device=device),
            top_frequency=torch.zeros(width, dtype=torch.int32, device=device),
            output_signature=_output_weight_signature(
                weight,
                sketch_dim=self.output_sketch_dim,
                seed=layer_seed,
            ),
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
        activation = activation_fn(input_linear(ffn_input))
        output = output_linear(activation)
        if expert_name not in self.target_experts:
            return output
        if self._query is None:
            raise RuntimeError("begin_query() must precede signature capture")
        if ffn_input.shape[0] != 1:
            raise ValueError("Signature capture currently requires batch size 1")
        key = (str(expert_name), int(layer_idx))
        width = int(activation.shape[-1])
        stats = self._stats.get(key)
        if stats is None:
            stats = self._new_stats(
                key=key,
                width=width,
                weight=output_linear.weight,
                device=activation.device,
            )
            self._stats[key] = stats
        stats.calls += 1
        if stats.groups >= self.max_groups_per_layer:
            return output

        token_count = int(activation.shape[1])
        column_norm = _gate_weighted_column_norm(
            output_linear.weight, gate_mlp, token_count
        )
        score = activation[0].detach().float().abs()
        score = score * (
            column_norm.unsqueeze(0)
            if column_norm.ndim == 1
            else column_norm
        )
        group_size = self.token_group_sizes.get(expert_name, token_count)
        for start, end in _group_ranges(token_count, group_size):
            if stats.groups >= self.max_groups_per_layer:
                break
            value = score[start:end].mean(dim=0)
            value = value / value.mean().clamp_min(1e-12)
            signs = torch.where(
                (
                    torch.arange(
                        self.signature_dim, device=value.device
                    )
                    * 1103515245
                    + (stats.groups + 1) * 12345
                    + self.seed
                )
                & 1
                == 0,
                1.0,
                -1.0,
            )
            stats.signature.add_(value[:, None] * signs[None, :])
            stats.score_sum.add_(value)
            kept = max(1, math.ceil(width * self.top_ratio))
            indices = torch.topk(value, k=kept, sorted=False).indices
            stats.top_frequency[indices] += 1
            stats.groups += 1
        return output

    def export(self) -> dict[str, Any]:
        if self._query is not None:
            raise RuntimeError("Cannot export during an active query")
        layers: dict[str, Any] = {}
        for (expert, layer), stats in sorted(self._stats.items()):
            denom = max(stats.groups, 1)
            layers[f"{expert}.{layer:02d}"] = {
                "expert": expert,
                "layer": layer,
                "groups": stats.groups,
                "calls": stats.calls,
                "activation_signature": (
                    stats.signature / math.sqrt(denom)
                ).to(device="cpu", dtype=torch.float16),
                "score_mean": (stats.score_sum / denom).cpu(),
                "top_frequency": stats.top_frequency.cpu(),
                "output_signature": stats.output_signature.to(torch.float16),
            }
        return {
            "schema": SIGNATURE_SCHEMA,
            "signature_dim": self.signature_dim,
            "output_sketch_dim": self.output_sketch_dim,
            "max_groups_per_layer": self.max_groups_per_layer,
            "top_ratio": self.top_ratio,
            "seed": self.seed,
            "layers": layers,
            "queries": self._queries,
        }


def _canonicalize_sign(features: torch.Tensor) -> torch.Tensor:
    indices = features.abs().argmax(dim=1, keepdim=True)
    orientation = features.gather(1, indices).sign()
    orientation = torch.where(orientation == 0, 1.0, orientation)
    return features * orientation


def _locality_permutation(
    features: torch.Tensor,
    frequency: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    """Produce an exact balanced locality order using deterministic LSH."""

    features = torch.nn.functional.normalize(features.float(), dim=1)
    width, dim = map(int, features.shape)
    bits = min(24, max(12, 2 * math.ceil(math.log2(max(width, 2)))))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    planes = torch.randn(dim, bits, generator=generator)
    projections = features.cpu() @ planes
    bit_weights = (1 << torch.arange(bits, dtype=torch.int64)).unsqueeze(0)
    codes = ((projections > 0).to(torch.int64) * bit_weights).sum(dim=1)
    order = np.lexsort((
        np.arange(width, dtype=np.int64),
        -frequency.float().cpu().numpy(),
        codes.numpy(),
    ))
    return torch.from_numpy(order.astype(np.int64, copy=False))


def build_block_artifact(
    signatures: Mapping[str, Any],
    *,
    block_sizes: Sequence[int] = (16, 32),
    methods: Sequence[str] = PERMUTATION_METHODS,
    seed: int = 42,
) -> dict[str, Any]:
    if signatures.get("schema") != SIGNATURE_SCHEMA:
        raise ValueError("Unsupported dynamic FFN signature schema")
    unknown = set(methods) - set(PERMUTATION_METHODS)
    if unknown:
        raise ValueError(f"Unknown permutation methods: {sorted(unknown)}")
    output: dict[str, Any] = {
        "schema": BLOCK_ARTIFACT_SCHEMA,
        "seed": int(seed),
        "source_schema": signatures["schema"],
        "layers": {},
    }
    for name, layer in signatures["layers"].items():
        activation = layer["activation_signature"].float()
        output_direction = _canonicalize_sign(
            layer["output_signature"].float()
        )
        frequency = layer["top_frequency"].float()
        combined = torch.cat((
            torch.nn.functional.normalize(activation, dim=1),
            torch.nn.functional.normalize(output_direction, dim=1),
        ), dim=1)
        width = int(activation.shape[0])
        layer_output: dict[str, Any] = {}
        for block_size in block_sizes:
            if width % int(block_size) != 0:
                continue
            values: dict[str, torch.Tensor] = {}
            for method in methods:
                method_seed = (
                    seed
                    + int(layer["layer"]) * 1009
                    + int(block_size) * 9176
                    + (7919 if layer["expert"] == "video" else 0)
                )
                if method == "original":
                    permutation = torch.arange(width)
                elif method == "random":
                    generator = torch.Generator().manual_seed(method_seed)
                    permutation = torch.randperm(width, generator=generator)
                elif method == "co_selection":
                    permutation = _locality_permutation(
                        activation,
                        frequency,
                        seed=method_seed,
                    )
                else:
                    permutation = _locality_permutation(
                        combined,
                        frequency,
                        seed=method_seed,
                    )
                values[method] = _validate_block_indices(
                    permutation.reshape(-1, int(block_size)),
                    width=width,
                    block_size=int(block_size),
                )
            layer_output[str(int(block_size))] = values
        output["layers"][name] = {
            "expert": layer["expert"],
            "layer": int(layer["layer"]),
            "width": width,
            "blocks": layer_output,
        }
    return output


def load_block_assignments(
    path: str | Path,
    *,
    method: str,
    block_size: int,
    target_experts: Sequence[str] = ("action",),
) -> dict[LayerKey, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != BLOCK_ARTIFACT_SCHEMA:
        raise ValueError("Unsupported dynamic FFN block artifact")
    experts = frozenset(str(value) for value in target_experts)
    output: dict[LayerKey, torch.Tensor] = {}
    for layer in payload["layers"].values():
        if layer["expert"] not in experts:
            continue
        blocks = layer["blocks"].get(str(int(block_size)))
        if blocks is None or method not in blocks:
            raise KeyError(
                f"Missing {method} block_size={block_size} for "
                f"{layer['expert']}.{layer['layer']:02d}"
            )
        output[(str(layer["expert"]), int(layer["layer"]))] = blocks[method]
    if not output:
        raise ValueError("No matching block assignments found")
    return output
