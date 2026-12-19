"""Loopback, prediction-only Qi worker for the SpaceDreamer 5570 bundle protocol."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import socket
import socketserver
import time
import uuid

import numpy as np
import torch

from qi import InferenceRequest, Observation
from qi.configuration import EngineConfig
from spacedreamer_r1 import PROTOCOL_VERSION
from spacedreamer_r1.contract import (
    complete_bundle,
    ContractError,
    finite_actions,
    load_config,
)
from spacedreamer_r1.remote_protocol import (
    bind_response,
    request_binding,
    resolve_staged_rgb,
    stage_rgb,
    validate_infer_binding,
    source_identity,
)
from spacedreamer_r1.server import (
    build_identity,
    error_response,
    positive_episode,
    cuda_metrics,
)
from spacedreamer_r1.wire import receive, send


def serve(profile, contract, warmup, attention, port):
    cfg = EngineConfig.read(profile)
    config = load_config(contract)
    task_dir = Path(cfg.model.checkpoint).parent
    if (
        config["release"]["revision"] != cfg.model.revision
        or task_dir.name != cfg.model.variant
    ):
        raise ValueError(
            "Profile, contract and task directory must describe the same release"
        )
    identity = build_identity(
        task_dir.parent,
        cfg.model.variant,
        json.loads((task_dir / "checkpoint_metadata.json").read_text()),
        config,
    )
    identity.update(
        denoising_steps=4,
        inference_backend=cfg.precision.scheme or "qi_bf16",
        attention=attention,
        dtype="bfloat16",
        remote_request_binding_version=1,
        staged_rgb_version=1,
        staged_rgb_same_connection_version=1,
        server_instance_id=uuid.uuid4().hex,
        remote_sources_sha256=source_identity(),
        strict_checkpoint_load=True,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
    )
    identity["remote_sources_sha256"]["server.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sampler = {"num_inference_steps": 4, "profile_stages": True, "attention": attention}

    def make_request(rgb, depth, state, seed):
        return InferenceRequest(
            Observation({"head_rgb": rgb, "depth_m": depth}, state),
            seed=seed,
            sampler=sampler,
        )

    with ExitStack() as stack:
        engine = stack.enter_context(cfg.load())
        with np.load(warmup, allow_pickle=False) as obs:
            engine.prepare(
                [make_request(obs["head_rgb"], obs["depth_m"], obs["state"], 0)]
            )
        session = stack.enter_context(engine.open_session())
        state = dict(
            episode=0,
            generation=None,
            request_ids=set(),
            last_frame_id=None,
            staged_rgb=None,
        )

        def dispatch(req):
            if req.get("version") != PROTOCOL_VERSION:
                raise ContractError("identity_mismatch", "unsupported protocol version")
            request_binding(req)
            kind = req.get("type")
            if kind == "health":
                return dict(
                    ready=True, identity=identity, last_frame_id=state["last_frame_id"]
                )
            if kind == "reset":
                episode = positive_episode(req.get("episode"))
                if episode <= state["episode"]:
                    raise ContractError("episode_order", "episode must increase")
                session.reset()
                state.update(
                    episode=episode,
                    generation=req["generation"],
                    request_ids=set(),
                    last_frame_id=None,
                    staged_rgb=None,
                )
                return dict(reset=True, episode=episode)
            if kind == "stage_rgb":
                return dict(stage_rgb(req, state, config), identity=identity)
            if kind != "infer_bundle":
                raise ContractError("invalid_schema", "unsupported request type")
            validate_infer_binding(req, state)
            bundle = complete_bundle(resolve_staged_rgb(req, state), config)
            if bundle["episode"] != state["episode"]:
                raise ContractError("episode_identity", "incorrect episode")
            if (
                state["last_frame_id"] is not None
                and bundle["frame_id"] <= state["last_frame_id"]
            ):
                raise ContractError("frame_order", "frame IDs must increase")
            if req.get("instruction") is not None:
                raise ContractError(
                    "custom_instruction_disabled", "use the pinned task prompt"
                )
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic_ns()
            result = session.infer(
                make_request(
                    bundle["rgb"], bundle["depth_m"], bundle["state"], req.get("seed")
                )
            )
            actions = finite_actions(result.actions.values)
            end = time.monotonic_ns()
            state["last_frame_id"] = bundle["frame_id"]
            stages = dict(
                result.cache_stats["stage_timings"],
                total_policy_seconds=(end - start) * 1e-9,
            )
            return dict(
                identity=identity,
                actions=actions,
                stage_timings=stages,
                inference_seconds=stages["total_policy_seconds"],
                policy_received_monotonic_ns=start,
                policy_completed_monotonic_ns=end,
                capture_to_action_seconds=(time.time_ns() - bundle["capture_time_ns"])
                * 1e-9,
                **cuda_metrics(torch),
                **{
                    k: bundle[k]
                    for k in (
                        "episode",
                        "frame_id",
                        "rgb_frame_id",
                        "depth_frame_id",
                        "capture_time_ns",
                        "state_capture_skew_seconds",
                    )
                },
            )

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                deadline = time.monotonic() + config["timing"]["rpc_timeout_seconds"]
                expected = None
                try:
                    while True:
                        req = {}
                        try:
                            req = receive(self.request, deadline)
                            if expected is not None and (
                                req.get("type") != "infer_bundle"
                                or req.get("rgb_token") != expected
                            ):
                                raise ContractError(
                                    "bundle_identity_mismatch",
                                    "expected staged RGB token",
                                )
                            response = dict(dispatch(req), version=PROTOCOL_VERSION)
                        except Exception as error:
                            response = error_response(error)
                        send(
                            self.request, bind_response(response, req, state), deadline
                        )
                        if (
                            expected is not None
                            or "error" in response
                            or req.get("type") != "stage_rgb"
                            or req.get("continue_infer_on_same_socket") is not True
                        ):
                            break
                        expected = state["staged_rgb"]["token"]
                        deadline = min(deadline, state["staged_rgb"]["expires"])
                finally:
                    pending = state["staged_rgb"]
                    if pending is not None and pending["token"] == expected:
                        state["staged_rgb"] = None

        server = stack.enter_context(
            socketserver.TCPServer(("127.0.0.1", port), Handler)
        )
        print(
            json.dumps(
                dict(ready=True, port=server.server_address[1], identity=identity)
            ),
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--warmup", required=True, type=Path)
    parser.add_argument("--attention", choices=("sdpa", "fa2"), default="sdpa")
    parser.add_argument("--port", type=int, default=5570)
    args = parser.parse_args()
    serve(args.profile, args.contract, args.warmup, args.attention, args.port)
