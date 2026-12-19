"""Replay a recorded immutable bundle over the 5570 wire protocol and compare to BF16."""

import argparse
import json
from pathlib import Path
import socket
import time
from uuid import uuid4

import numpy as np

from spacedreamer_r1 import PROTOCOL_VERSION
from spacedreamer_r1.contract import GROUPS
from spacedreamer_r1.remote_protocol import validate_response_binding
from spacedreamer_r1.wire import receive, send


def check(observation, trace, manifest, port):
    generation = uuid4().hex

    def rpc(kind, **fields):
        request = dict(
            type=kind,
            version=PROTOCOL_VERSION,
            generation=generation,
            request_id=uuid4().hex,
            **fields,
        )
        deadline = time.monotonic() + 30
        with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
            send(sock, request, deadline)
            reply = receive(sock, deadline)
        validate_response_binding(reply, request)
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply

    health = rpc("health")
    identity = health["identity"]
    with np.load(trace, allow_pickle=False) as saved:
        gold = saved["action.physical"]
        params = json.loads(str(saved["metadata"]))["identity"]
    import hashlib

    if (
        identity["checkpoint_sha256"] != params["checkpoint"]
        or identity["revision"] != params["revision"]
        or hashlib.sha256(observation.read_bytes()).hexdigest()
        != params["observation_sha256"]
    ):
        raise ValueError("Trace and service input identities differ")
    meta = next(
        r
        for r in json.loads(manifest.read_text())["inputs"]
        if r["input"] == observation.name
    )
    stamp = meta["frame"]["capture_ns"]
    episode = health["episode"] + 1
    rpc("reset", episode=episode)
    with np.load(observation, allow_pickle=False) as obs:
        reply = rpc(
            "infer_bundle",
            episode=episode,
            frame_id=1,
            rgb_frame_id=1,
            depth_frame_id=1,
            rgb=obs["head_rgb"],
            depth_m=obs["depth_m"],
            state=obs["state"],
            seed=params["seed"],
            capture_time_ns=stamp,
            state_source_stamps_ns={
                g: stamp + meta["state_source_offsets_ns"][g] for g in GROUPS
            },
        )
        # Exercise the one-use RGB token on the same connection using an invalid token.
        # This path rejects the request before policy inference.
        stage=dict(type="stage_rgb",version=PROTOCOL_VERSION,generation=generation,
                   request_id=uuid4().hex,episode=episode,frame_id=2,capture_time_ns=stamp,
                   rgb=obs["head_rgb"],state=obs["state"],
                   state_source_stamps_ns={g:stamp+meta["state_source_offsets_ns"][g] for g in GROUPS},
                   remaining_seconds=1.6,continue_infer_on_same_socket=True)
        deadline=time.monotonic()+4
        with socket.create_connection(("127.0.0.1",port),timeout=4) as sock:
            send(sock,stage,deadline)
            staged=receive(sock,deadline)
            validate_response_binding(staged,stage)
            if staged.get("rgb_token")!=stage["request_id"]:
                raise ValueError(f"Stage failed: {staged.get('error')}")
            wrong=dict(type="infer_bundle",version=PROTOCOL_VERSION,generation=generation,
                       request_id=uuid4().hex,episode=episode,frame_id=2,rgb_token="different")
            send(sock,wrong,deadline)
            rejected=receive(sock,deadline)
            validate_response_binding(rejected,wrong)
            if rejected.get("error", {}).get("code")!="bundle_identity_mismatch":
                raise ValueError(f"Incorrect token response: {rejected}")
    actions = np.asarray(reply["actions"])
    if actions.shape != (32, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid service action")
    delta = actions.astype(float) - gold
    return dict(
        identity=identity,
        rejected_wrong_staged_token=True,
        exact=bool(np.array_equal(actions, gold)),
        max_abs=float(np.abs(delta).max()),
        rmse=float(np.sqrt(np.mean(delta**2))),
        stage_timings=reply["stage_timings"],
        inference_seconds=reply["inference_seconds"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--port", type=int, default=5570)
    args = parser.parse_args()
    report = check(
        args.observation,
        args.trace,
        args.observation.parent / "manifest.json",
        args.port,
    )
    print(json.dumps(report, indent=2))
    if (
        report["identity"]["inference_backend"] == "qi_bf16"
        and report["identity"]["attention"] == "sdpa"
    ):
        raise SystemExit(int(not report["exact"]))
