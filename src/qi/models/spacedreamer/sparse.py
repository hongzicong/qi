"""Four-step, batch-one SpaceDreamer sparse inference.

The Core/Stable selection rule follows Sparse-WAM (OpenMDW-1.1).
All selection tensors stay on device with a fixed-size output per frame.
"""
import math

import torch


def _rank(values, count):
    return values.argsort(dim=-1, descending=True, stable=True)[..., :count]


def selected_positions(profiles, keep):
    """Turn action attention [layers,8,64] into ordered original patch positions."""
    eps = torch.finfo(torch.float32).eps
    mass = profiles.sum(-1)
    prob = profiles / mass.unsqueeze(-1).clamp_min(eps)
    entropy = -(prob * prob.clamp_min(eps).log()).sum(-1) / math.log(64)
    entropy = torch.where(mass > eps, entropy, torch.ones_like(entropy))
    quality = mass.mean(-1) * (1 - entropy.mean(-1)).clamp_min(0)
    top = _rank(quality, 6)
    weights = quality[top]
    weights = torch.where(weights.sum() > eps, weights / weights.sum().clamp_min(eps),
                          torch.full_like(weights, 1 / len(top)))
    core_scores = (profiles[top] * weights[:, None, None]).sum(0)
    weights = torch.where(quality.sum() > eps, quality, torch.ones_like(quality))
    scores = (profiles * (weights / weights.sum())[:, None, None]).sum(0)
    mean = scores.mean(0)
    stable = mean / (1 + scores.std(0, unbiased=False) / mean.clamp_min(eps))

    # Reserve enough positions outside the per-frame core for the shared subset.
    core_count = round(keep * 0.6)
    shared_count = keep - core_count
    pool = _rank(core_scores.amax(0), 64 - shared_count)
    core = pool[_rank(core_scores[:, pool], core_count)]
    used = torch.zeros_like(core_scores, dtype=torch.bool).scatter_(1, core, True)
    shared = _rank(stable.masked_fill(used.any(0), -torch.inf), shared_count)
    future = torch.cat((core, shared.expand(8, -1)), dim=1).sort(dim=1).values
    offsets = torch.arange(1, 9, device=profiles.device)[:, None] * 64
    return torch.cat((torch.arange(64, device=profiles.device), (future + offsets).flatten()))


def action_scores(q, k, heads, weights, mask):
    """Normalize the 32 action queries against all 608 keys before selecting video."""
    width = q.size(-1) // heads
    queries = q[:, -32:].float().view(1, 32, heads, width).transpose(1, 2)
    keys = k.float().view(1, 608, heads, width).transpose(1, 2)
    logits = (queries * width**-0.5) @ keys.transpose(-1, -2)
    if mask is not None:
        logits.masked_fill_(~mask[-32:][None, None], -torch.inf)
    attention = logits.softmax(-1)[0].mean(0)
    video = attention[:, 64:576].reshape(8, 4, 8, 64)
    pairs = video.diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    return (pairs * weights[None, :, None]).sum(1)


class SparseDenoiser:
    """Owned by one serial Qi worker. Each step zero produces a new mask and cache."""

    def __init__(self, policy, keep, *, fused_rope=False, fused_sparse=False, fused_ffn="none"):
        self.model = model = policy.model
        if (model.training or model.cross_modal_attention != "bidirectional"
                or model.video_expert.video_attention_mask_mode != "bidirectional"
                or model.mot.expert_order != ["video", "action"] or model.mot.num_layers != 30):
            raise ValueError("Unexpected SpaceDreamer expert layout")
        self.keep = keep
        self.fused_sparse = fused_sparse
        self.fused_rope = fused_rope or fused_sparse
        self.fused_ffn = fused_ffn
        if fused_ffn != "none":
            from .steerquant import SteerQuantLinear
            for block in model.video_expert.blocks:
                if (block.norm2.elementwise_affine or
                        not all(isinstance(block.ffn[i], SteerQuantLinear) for i in (0, 2))):
                    raise ValueError("Fused FFN needs both native projections in all video blocks")
        if self.fused_rope:
            from qi.kernels.orin import load_w4a8_ops
            load_w4a8_ops()  # The Wan kernels share the SM87 extension.
            self.positions = torch.arange(576, device=policy.device)
        self.weights = torch.tensor([1/6, 1/3, 1/3, 1/6], device=policy.device)
        self.indices = self.velocity = None

    def _operands(self, expert, block, x, freqs, t_mod, joint_slice=None):
        mot = self.model.mot
        if not self.fused_rope:
            return mot._build_expert_attention_io(expert, block, x, freqs, t_mod)
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = mot._split_modulation(block, t_mod)
        inp = block.norm1(x) * (1 + scale) + shift
        attn = block.self_attn
        q = attn.norm_q(attn.q(inp))
        k = attn.norm_k(attn.k(inp))
        v = attn.v(inp)
        if mot.rope_compute_dtype != torch.float64 or x.size(0) != 1:
            raise ValueError("Fused RoPE requires the pinned FP64 rotations and batch one")
        # Compact tokens still rotate at the corresponding original positions.
        length = x.size(1)
        pos = self.positions[:length] if length in (32, 576) else self.indices
        q, k = q.contiguous(), k.contiguous()
        freqs = freqs.to(device=q.device, dtype=torch.complex128).contiguous()
        if q.dtype != torch.bfloat16 or k.dtype != q.dtype or pos.dtype != torch.long or pos.device != q.device:
            raise ValueError(f"Invalid RoPE operands: {q.dtype} {k.dtype} {pos.dtype} {pos.device} {q.device}")
        shape = (length, block.num_heads, -1)
        if joint_slice is not None:
            qout, kout, vout = joint_slice
            torch.ops.qi_wan.gather_rope_out(
                q.view(*shape), k.view(*shape), v.contiguous().view(*shape),
                freqs.view(freqs.size(0), -1), pos, qout.view(*shape), kout.view(*shape), vout.view(*shape),
            )
            v = vout
        else:
            qout, kout = torch.empty_like(q), torch.empty_like(k)
            torch.ops.qi_wan.rope_out(
                q.view(*shape), k.view(*shape), freqs.view(freqs.size(0), -1), pos,
                qout.view(*shape), kout.view(*shape),
            )
        return qout, kout, v, x, gate, ffn_shift, ffn_scale, ffn_gate, False

    def _video_post(self, block, residual, part, gate, shift, scale, mlp_gate, context):
        # Same attention and BF16 residual order as the pinned MoT post-block.
        x = block.gate(residual, gate, block.self_attn.o(part))
        mask = context["mask"]
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)
        x = x + block.cross_attn(block.norm3(x), context["context"], ctx_mask=mask)
        up, activation, down = block.ffn
        if self.fused_ffn in ("adaln", "both"):
            hidden = up.from_adaln(x, scale, shift, block.norm2.eps)
        else:
            hidden = up(block.norm2(x) * (1 + scale) + shift)
        hidden = activation(hidden)
        if self.fused_ffn in ("gate", "both"):
            return down(hidden, gate=mlp_gate, residual=x)
        return block.gate(x, mlp_gate, down(hidden))

    def _joint_step(self, video, action, shared_mask, score):
        mot = self.model.mot
        experts = (self.model.video_expert, self.model.action_expert)
        states = (video, action)
        contexts = [dict(context=s["context"], mask=s["context_mask"]) for s in states]
        hidden = [s["tokens"] for s in states]
        profiles = []
        slices = (None, None)
        if self.fused_sparse:
            split = hidden[0].size(1)
            # Reuse one joint Q/K/V buffer across serial layers in this graph.
            q, k, v = hidden[0].new_empty((3, 1, split + 32, mot.num_heads * 128)).unbind(0)
            slices = tuple(zip(*(t.split((split, 32), dim=1) for t in (q, k, v))))
        for layer in range(mot.num_layers):
            blocks = [expert.blocks[layer] for expert in experts]
            operands = [
                self._operands(expert, block, x, state["freqs"], state["t_mod"], dst)
                for expert, block, x, state, dst in zip(experts, blocks, hidden, states, slices)
            ]
            if not self.fused_sparse:
                q, k, v = [torch.cat((operands[0][i], operands[1][i]), dim=1) for i in range(3)]
            effective = None if mot.omit_all_true_attention_mask else shared_mask
            if score:
                profiles.append(action_scores(q, k, mot.num_heads, self.weights, effective))
            mixed = mot._mixed_attention(q, k, v, shared_mask)
            for j, part in enumerate(mixed.split((video["tokens"].size(1), 32), dim=1)):
                residual, gate, shift, scale, mlp_gate = operands[j][3:8]
                post = self._video_post if j == 0 and self.fused_ffn != "none" else mot._apply_expert_post_block
                hidden[j] = post(
                    blocks[j], residual, part, gate, shift, scale, mlp_gate, contexts[j]
                )
        if score:
            self.indices = selected_positions(torch.stack(profiles), self.keep)
        return hidden

    def predict(self, first, video, vt, context, action, state, at, mask):
        model = self.model
        vp = model.video_expert.pre_dit(
            x=video, timestep=vt, context=context, context_mask=mask, action=None,
            fuse_vae_embedding_in_latents=True,
        )
        if tuple(vp["meta"]["grid_size"]) != (9, 8, 8):
            raise ValueError("Expected nine 8x8 latent grids")
        ap = model.action_expert.pre_dit(
            action_tokens=action, timestep=at, context=context, context_mask=mask
        )
        proprio = model.action_state_encoder(state).unsqueeze(1)
        ap["context"] = torch.cat((ap["context"], proprio), dim=1)
        ap["context_mask"] = torch.cat(
            (ap["context_mask"], torch.ones_like(ap["context_mask"][..., :1])), dim=-1
        )
        if not first and self.keep < 64:
            if self.fused_sparse:
                fields = ("tokens", "t", "t_mod")
                dest = [vp[key].new_empty((1, self.indices.numel(), *vp[key].shape[2:])) for key in fields]
                torch.ops.qi_wan.compact_video_out(
                    *(vp[key][0] for key in fields), self.indices, *(t[0] for t in dest)
                )
                vp.update(zip(fields, dest))
            else:
                for key in ("tokens", "t", "t_mod"):
                    vp[key] = vp[key].index_select(1, self.indices)
            vp["context_mask"] = vp["context_mask"].index_select(1, self.indices)
            if not self.fused_rope:
                vp["freqs"] = vp["freqs"].index_select(0, self.indices)
        shared = model.build_shared_attention_mask(
            video_seq_len=vp["tokens"].size(1), action_seq_len=32,
            video_tokens_per_frame=64, device=video.device,
        )
        if first or self.fused_rope or self.fused_ffn != "none":
            video_out, action_out = self._joint_step(vp, ap, shared, first and self.keep < 64)
        else:
            result = model.mot(
                embeds_all={"video": vp["tokens"], "action": ap["tokens"]},
                attention_mask=shared,
                freqs_all={"video": vp["freqs"], "action": ap["freqs"]},
                context_all={
                    "video": {"context": vp["context"], "mask": vp["context_mask"]},
                    "action": {"context": ap["context"], "mask": ap["context_mask"]},
                },
                t_mod_all={"video": vp["t_mod"], "action": ap["t_mod"]},
            )
            video_out, action_out = result["video"], result["action"]
        patches = model.video_expert.head(video_out, vp["t"])
        if first and self.keep < 64:
            self.velocity = patches
        elif self.fused_sparse:
            merged = patches.new_empty((9, 16, 16, 144))
            torch.ops.qi_wan.scatter_velocity_out(self.velocity[0], patches[0], self.indices, merged)
            return {
                "video": merged.permute(3, 0, 1, 2).unsqueeze(0),
                "action": model.action_expert.post_dit(action_out, ap),
            }
        elif self.keep < 64:
            patches = self.velocity.index_copy(1, self.indices, patches)
        return {
            "video": model.video_expert.unpatchify(patches, vp["meta"]["grid_size"]),
            "action": model.action_expert.post_dit(action_out, ap),
        }
