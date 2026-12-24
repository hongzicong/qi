"""Convert reviewed ROS2 MCAPs to time-aligned policy inputs and recorded command targets."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from spacedreamer_r1.contract import (
    GROUPS,
    load_config,
    map_feedback,
    model_rgb,
    training_letterbox_rgb,
)

from audit_spacedreamer_recordings import RGB, TOPICS
from spacedreamer_tasks import active_inventory


def read_episode(path):
    streams = defaultdict(list)
    with path.open("rb") as f:
        reader = make_reader(
            f, validate_crcs=True, decoder_factories=[DecoderFactory()]
        )
        for _, channel, _, msg in reader.iter_decoded_messages(
            topics=TOPICS, log_time_order=True
        ):
            stamp = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
            if stamp <= 0:
                continue
            topic = channel.topic
            if topic == RGB:
                value = bytes(msg.data)
            else:
                index = TOPICS.index(topic) - 1
                group = GROUPS[index % 4]
                names = list(msg.name)
                # Original motion_target JointState commands carry ordered positions with empty names.
                if index >= 4 and not names:
                    names = [group]
                value = map_feedback(names, list(msg.position), group)
            streams[topic].append((stamp, value))
    for rows in streams.values():
        rows.sort(key=lambda r: r[0])
    return streams


def aligned_sample(streams, index):
    stamp = streams[RGB][index][0]
    pieces, offsets = [], []
    for topic in TOPICS[1:5]:
        rows = streams[topic]
        if not rows:
            raise ValueError(f"Missing {topic}")
        i = min(range(len(rows)), key=lambda n: abs(rows[n][0] - stamp))
        offsets.append(rows[i][0] - stamp)
        pieces.append(rows[i][1])
    if max(map(abs, offsets)) > 50_000_000:
        raise ValueError("State is over 50 ms from RGB")
    times = stamp + np.arange(32, dtype=np.int64) * 50_000_000
    actions = np.full((32, 14), np.nan, dtype=np.float32)
    for topic, sl in zip(
        TOPICS[5:], (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 14))
    ):
        rows = streams[topic]
        if rows:
            t = np.array([r[0] for r in rows], dtype=np.int64)
            indices = np.searchsorted(t, times, side="right") - 1
            valid = (indices >= 0) & (times <= streams[RGB][-1][0])
            actions[valid, sl] = np.stack([r[1] for r in rows])[indices[valid]]
    return dict(
        state=np.concatenate(pieces),
        actions=actions,
        action_valid=np.isfinite(actions),
        capture_ns=np.int64(stamp),
        state_offsets_ns=np.array(offsets),
        target_ns=times,
    )


def load_vda(checkpoint):
    import torch
    from video_depth_anything.video_depth_stream import VideoDepthAnything

    model = VideoDepthAnything(
        encoder="vitb", features=128, out_channels=[96, 192, 384, 768]
    )
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return model.cuda().eval().requires_grad_(False)


def prepare(bag, fraction, model, config, out):
    import torch

    streams = read_episode(bag)
    frames = streams[RGB]
    start, end = frames[0][0], frames[-1][0]
    stamp = start + round((end - start) * fraction)
    index = min(range(len(frames)), key=lambda i: abs(frames[i][0] - stamp))
    sample = aligned_sample(streams, index)
    model.transform = None
    model.frame_id_list, model.frame_cache_list, model.id = [], [], -1
    with torch.inference_mode(), redirect_stdout(io.StringIO()):
        for _, jpeg in frames[: index + 1]:
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = model_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), config)
            boxed, _ = training_letterbox_rgb(rgb, config)
            depth = model.infer_video_depth_one(
                boxed, input_size=518, device="cuda", fp32=False
            )
    depth = np.asarray(depth, dtype=np.float32)
    if (
        rgb.shape != (512, 640, 3)
        or depth.shape != (224, 224)
        or not np.isfinite(depth).all()
    ):
        raise ValueError("Invalid generated RGB/depth")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent) as f:
        np.savez_compressed(
            f,
            **sample,
            head_rgb=rgb,
            depth_m=depth,
            frame_index=index,
            episode=bag.stem,
        )
        f.flush()
        os.link(f.name, out)
    return index, int(sample["action_valid"].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "bags", "output", "vda", "contract"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--available-only", action="store_true")
    mode.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the checksum-verified MCAP before converting each episode",
    )
    args = parser.parse_args()
    model = load_vda(args.vda)
    cfg = load_config(args.contract)
    for task in active_inventory(args.inventory):
        for i, e in enumerate(task["episodes"]):
            bag = args.bags / task["task"] / e["episode"] / Path(e["path"]).name
            out = args.output / task["task"] / e["split"] / (e["episode"] + ".npz")
            if out.exists() or (args.available_only and not bag.exists()):
                continue
            if args.wait:
                from time import sleep

                while not bag.is_file():
                    sleep(15)
            print(
                task["task"],
                bag.stem,
                prepare(bag, (0.2, 0.5, 0.8)[i % 3], model, cfg, out),
                flush=True,
            )
