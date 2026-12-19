"""Four-step port of Jimmy SteerQuant calibration using Qi and the pinned task weights."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from fnmatch import fnmatchcase
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fastwam_steerquant.checkpoint import QuantizedSite
from steerquant.algorithms.wam import build_wam_sensitivity_weights
from steerquant.algorithms.wam_d import WAMDCalibrationConfig, calibrate_wam_d_for_layer
from steerquant.algorithms.wam_gamma import (
    WAMGammaCalibrationConfig,
    calibrate_wam_gamma_for_layer,
)
from steerquant.integrations.linear_sites import (
    symmetric_rtn_per_row,
    symmetric_rtn_per_tensor,
)
from steerquant.wam_cache import WAMActivationCache, WAMCacheConfig
from qi import Observation
from qi.models.spacedreamer.dense import infer_dense, load_policy
from fastwam_steerquant.topology import enumerate_fastwamjoint_linears
from fastwam_steerquant.streams import FastWAMStreamConfig, resolve_stream_layout


def layout(site):
    context = site.stream_kind == "context"
    rows = (
        (128 if site.expert == "video" else 129)
        if context
        else (576 if site.expert == "video" else 32)
    )
    config = FastWAMStreamConfig(
        video_latent_frames=9, action_chunks=8, split_context=site.expert == "action"
    )
    return resolve_stream_layout(site, rows, config)


def capture(upstream, policy, cases, sites, cache):
    records = []
    for obs, path in enumerate(cases):
        trajectory = []
        with ExitStack() as hooks:

            def record(module, args, kwargs, output):
                trajectory.append((args, kwargs, output))

            hooks.callback(
                policy.model.register_forward_hook(record, with_kwargs=True).remove
            )
            for i, site in enumerate(sites):

                def observe(module, args, i=i, site=site):
                    x = args[0]
                    groups = layout(site)
                    groups.validate(x.shape[1])
                    for group, rows in enumerate(x.split(groups.token_counts, dim=1)):
                        cache.add(
                            layer=i,
                            timestep=len(trajectory),
                            stream=group,
                            observation_id=obs,
                            module_name=site.module_name,
                            values=rows,
                        )

                hooks.callback(site.module.register_forward_pre_hook(observe).remove)
            with np.load(path, allow_pickle=False) as data:
                obs_input = Observation(
                    {"head_rgb": data["head_rgb"], "depth_m": data["depth_m"]},
                    data["state"],
                )
                actions = infer_dense(upstream, policy, obs_input, 0)
        if len(trajectory) != 4:
            raise RuntimeError("Expected four denoising steps")
        records.append((trajectory, actions))
    return records


def sensitivity(upstream, policy, records, sites, cache, probes, bits):
    from fastwam.models.wan22.schedulers.scheduler_continuous import (
        WanContinuousFlowMatchScheduler,
    )

    # Reverse-mode replay of one native transition at a time bounds activation memory.
    # The incoming video gradient is zero on the RGB/depth frame-zero overwrite.
    sched = [
        WanContinuousFlowMatchScheduler(
            num_train_timesteps=1000, shift=policy.config[key]
        )
        for key in ("video_shift", "action_shift")
    ]
    dv, da = [
        s.build_inference_schedule(4, policy.device, policy.dtype)[1] for s in sched
    ]
    energy = torch.zeros(len(sites), 4, 9, device=policy.device, dtype=torch.float32)
    mask = torch.zeros_like(energy, dtype=torch.bool)
    qw = [symmetric_rtn_per_row(s.module.weight, bits) for s in sites]
    for obs, (trajectory, physical) in enumerate(records):
        rng = torch.Generator(device=policy.device).manual_seed(195 + obs)
        for probe in range(probes):
            ga = (
                torch.randint(2, (1, 32, 14), device=policy.device, generator=rng).to(
                    policy.dtype
                )
                * 2
                - 1
            )
            gv = torch.zeros_like(trajectory[-1][2]["video"])
            for step in reversed(range(4)):
                args, kwargs, gold = trajectory[step]
                v = args[0].detach().clone().requires_grad_()
                a = kwargs["action_tokens"].detach().clone().requires_grad_()
                kw = {
                    k: val.clone() if torch.is_tensor(val) else val
                    for k, val in kwargs.items()
                }
                kw["action_tokens"] = a
                features = {}
                with ExitStack() as hooks:
                    for i, site in enumerate(sites):

                        def collect(module, inputs, output, i=i):
                            # Constant text K/V may have no grad-producing input.
                            features[i] = (inputs[0].detach(), output.requires_grad_())

                        hooks.callback(
                            site.module.register_forward_hook(collect).remove
                        )
                    out = policy.model(v, *(x.clone() for x in args[1:]), **kw)
                if any(not torch.equal(out[k], gold[k]) for k in ("video", "action")):
                    raise RuntimeError(f"Differentiable replay differs at step {step}")
                next_v = sched[0].step(out["video"], dv[step], v)
                next_a = sched[1].step(out["action"], da[step], a)
                if step == 3:
                    decoded = upstream.denormalize(
                        next_a[0].detach().float().cpu().numpy(), policy.norm["actions"]
                    )
                    if not np.array_equal(decoded, physical):
                        raise RuntimeError(
                            "Differentiable action decode differs from Jimmy"
                        )
                else:
                    expected_args, expected_kw, _ = trajectory[step + 1]
                    if not (
                        torch.equal(next_a, expected_kw["action_tokens"])
                        and torch.equal(
                            next_v[:, :96, 1:], expected_args[0][:, :96, 1:]
                        )
                        and torch.equal(next_v[:, 96:], expected_args[0][:, 96:])
                    ):
                        raise RuntimeError("Scheduler replay differs from Jimmy")
                gv[:, :96, :1] = 0
                layers = [features[i][1] for i in range(len(sites))]
                grads = torch.autograd.grad(
                    (next_v, next_a), (v, a, *layers), (gv, ga), allow_unused=True
                )
                gv, ga = grads[:2]
                with torch.no_grad():
                    for i, (site, grad) in enumerate(zip(sites, grads[2:])):
                        x, y = features[i]
                        groups = layout(site)
                        count = groups.num_streams
                        mask[i, step, :count] = True
                        if grad is None:
                            continue
                        clip = max(
                            cache.channel_absmax(i, step, g).max().item()
                            for g in range(count)
                        )
                        qx = symmetric_rtn_per_tensor(
                            x, 8, clipping_range=max(1e-8, clip)
                        )
                        residual = (
                            torch.nn.functional.linear(
                                qx, qw[i], site.module.bias
                            ).float()
                            - y.float()
                        )
                        projected = grad.float() * residual
                        for g, rows in enumerate(
                            projected.split(groups.token_counts, dim=1)
                        ):
                            energy[i, step, g] += rows.sum().square()
            print(
                f"action probe {probe+1}/{probes}, observation {obs+1}/{len(records)}",
                flush=True,
            )
    values = (energy / (448 * len(records) * probes)).sqrt().cpu()
    return values, build_wam_sensitivity_weights(
        values, rho=0.5, active_stream_mask=mask.cpu()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--site", action="append", required=True, help="Canonical module path or glob"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--bits", choices=(4, 8), type=int, default=4)
    parser.add_argument("--d-epochs", type=int, default=WAMDCalibrationConfig().epochs)
    parser.add_argument(
        "--gamma-epochs", type=int, default=WAMGammaCalibrationConfig().epochs
    )
    parser.add_argument("--probes", type=int, default=8)
    args = parser.parse_args()
    if min(args.probes, args.d_epochs, args.gamma_epochs) < 1 or len(
        set(args.input)
    ) != len(args.input):
        parser.error("Require positive epochs/probes and distinct inputs")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".calibration.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / "calibration.json").exists():
        raise FileExistsError(f"Completed result exists in {args.output}")
    upstream, policy = load_policy(args.weights, "cuda:0")
    policy._load_vae()
    all_sites = {
        site.module_name: site for site in enumerate_fastwamjoint_linears(policy.model)
    }
    for pat in args.site:
        if not any(fnmatchcase(n, pat) for n in all_sites):
            raise ValueError(f"No sites matched {pat}")
    sites = [
        s for n, s in all_sites.items() if any(fnmatchcase(n, p) for p in args.site)
    ]
    cache = WAMActivationCache(
        WAMCacheConfig(len(sites), 4, 9, max_observations=len(args.input))
    )
    config = dict(
        inputs=list(map(str, args.input)),
        weights_sha256=policy.metadata["sha256"],
        task=policy.task_dir.name,
        modules=[site.module_name for site in sites],
        weight_bits=args.bits,
        d_epochs=args.d_epochs,
        gamma_epochs=args.gamma_epochs,
        probes=args.probes,
        seed=0,
        tokens_per_observation=cache.config.tokens_per_observation,
    )
    config["input_sha256"] = [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in args.input
    ]
    marker = args.output / "config.json"
    if marker.exists() and json.loads(marker.read_text()) != config:
        raise ValueError("Output directory contains an incompatible calibration")
    marker.write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"Capturing {len(sites)} linear sites on {len(args.input)} episodes", flush=True
    )
    records = capture(upstream, policy, args.input, sites, cache)
    saved = args.output / "sensitivity.npy"
    if saved.is_file():
        values = torch.from_numpy(np.load(saved, allow_pickle=False))
        mask = torch.zeros_like(values, dtype=torch.bool)
        for i, site in enumerate(sites):
            mask[i, :, : layout(site).num_streams] = True
        weights = build_wam_sensitivity_weights(
            values, rho=0.5, active_stream_mask=mask
        )
    else:
        values, weights = sensitivity(
            upstream, policy, records, sites, cache, args.probes, args.bits
        )
        partial = saved.with_suffix(".tmp.npy")
        np.save(partial, values.numpy(), allow_pickle=False)
        partial.replace(saved)
    del records
    entries = []
    for i, site in enumerate(sites):
        shard = args.output / f"{site.module_name}.pt"
        if shard.is_file():
            entry = QuantizedSite(
                **torch.load(shard, map_location="cpu", weights_only=True)
            )
            entry.validate(4)
            entries.append(asdict(entry))
            cache.release_layer(i)
            continue
        d = calibrate_wam_d_for_layer(
            site.module.weight,
            layer=i,
            cache=cache,
            sensitivity_weights=weights,
            config=WAMDCalibrationConfig(weight_bits=args.bits, epochs=args.d_epochs),
        )
        gamma = calibrate_wam_gamma_for_layer(
            layer=i,
            cache=cache,
            sensitivity_weights=weights,
            d_result=d,
            config=WAMGammaCalibrationConfig(epochs=args.gamma_epochs),
        )
        entry = QuantizedSite(
            site.index,
            site.module_name,
            site.expert,
            site.operation,
            layout(site).names,
            d.quantized_weight.qweight.cpu(),
            d.quantized_weight.scales.cpu(),
            d.input_scale.cpu(),
            gamma.stream_gains,
            gamma.clipping_ranges,
            gamma.token_fractions,
            d.initial_hard_loss,
            d.final_hard_loss,
            gamma.initial_hard_losses,
            gamma.final_hard_losses,
        )
        entry.validate(4)
        entries.append(asdict(entry))
        tmp = shard.with_suffix(".tmp")
        torch.save(entries[-1], tmp)
        tmp.replace(shard)
        cache.release_layer(i)
        print(f"Calibrated {i+1}/{len(sites)} {site.module_name}", flush=True)
    temporary = args.output / "checkpoint.tmp"
    torch.save(
        dict(
            format=f"jimmy_spacedreamer_w{args.bits}a8_v1",
            weights_sha256=policy.metadata["sha256"],
            task=policy.task_dir.name,
            steps=4,
            sites=entries,
        ),
        temporary,
    )
    temporary.replace(args.output / "checkpoint.pt")
    report = dict(
        inputs=list(map(str, args.input)),
        seed=0,
        probes=args.probes,
        d_epochs=args.d_epochs,
        gamma_epochs=args.gamma_epochs,
        weight_bits=args.bits,
        modules=[s.module_name for s in sites],
        weights_sha256=policy.metadata["sha256"],
        action_sensitivity=values.tolist(),
    )
    (args.output / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
