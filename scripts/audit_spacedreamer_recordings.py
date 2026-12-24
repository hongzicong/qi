"""Inspect pinned public ROS bag inventories and select episode-disjoint development splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from spacedreamer_tasks import DEFAULT_BITS

REPOS = {
    "stack_cups": (
        "JimmyH16/galaxea-r1-lite-cup-stacking",
        "a41fd8385ed1d18a94995bb42ab5fea379f621ca",
    ),
    "plug_in_charger": (
        "cdcaffee/galaxea-r1-lite-charger-plug-insertion",
        "23f6d95f0871717cdebfd59e24025a09a5ff7a0f",
    ),
    "zipper_pulling": (
        "cdcaffee/galaxea-r1-lite-zipper-pulling",
        "619588b66485ed19cae4b941029a1556d2c896ef",
    ),
    "tennis_ball_stopping_left_arm": (
        "cdcaffee/galaxea-r1-lite-tennis-ball-stopping-left-arm",
        "5718d40a4ecb4066fcdb0fa4b207e431a2fe51f7",
    ),
    "tennis_ball_stopping_right_arm": (
        "cdcaffee/galaxea-r1-lite-tennis-ball-stopping-right-arm",
        "64b5fa4e439326639088066ba679baefb5f66f8b",
    ),
}
RGB = "/hdas/camera_head/left_raw/image_raw_color/compressed"
GROUPS = ("arm_left", "gripper_left", "arm_right", "gripper_right")
TARGETS = [
    "/motion_target/target_"
    + ("joint_state_" if g.startswith("arm") else "position_")
    + g
    for g in GROUPS
]
TOPICS = [RGB, *["/hdas/feedback_" + g for g in GROUPS], *TARGETS]


def get(url, **kwargs):
    with requests.Session() as client:
        client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=0.5,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        response = client.get(url, timeout=(15, 60), **kwargs)
        response.raise_for_status()
        return response


def inspect_task(task):
    repo, rev = REPOS[task]
    api = get(
        f"https://huggingface.co/api/datasets/{repo}/revision/{rev}",
        params={"blobs": "true"},
    ).json()
    bags = sorted(
        (f for f in api["siblings"] if f["rfilename"].endswith(".mcap")),
        key=lambda f: f["rfilename"],
    )
    if len(bags) < 10:
        raise ValueError(f"{task} contains fewer than ten bags")
    sampled = [bags[round(i * (len(bags) - 1) / 9)] for i in range(10)]

    def metadata(item):
        i, bag = item
        path = Path(bag["rfilename"])
        meta = get(
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path.parent}/metadata.yaml"
        )
        rows = yaml.safe_load(meta.content)["rosbag2_bagfile_information"][
            "topics_with_message_count"
        ]
        channels = {r["topic_metadata"]["name"]: r for r in rows}
        counts = {t: channels.get(t, {}).get("message_count", 0) for t in TOPICS}
        usable = all(counts.values()) and all(
            channels[t]["topic_metadata"]["type"]
            == (
                "sensor_msgs/msg/CompressedImage"
                if t == RGB
                else "sensor_msgs/msg/JointState"
            )
            for t in TOPICS
        )
        return dict(
            episode=path.stem,
            path=str(path),
            bytes=bag["size"],
            sha256=bag["lfs"]["sha256"],
            split="test" if i in (2, 5, 8) else "calibration",
            required_topic_counts=counts,
            compatible_observation=all(counts[t] > 0 for t in TOPICS[:5])
            and all(
                channels[t]["topic_metadata"]["type"]
                == (
                    "sensor_msgs/msg/CompressedImage"
                    if t == RGB
                    else "sensor_msgs/msg/JointState"
                )
                for t in TOPICS[:5]
            ),
            compatible_metadata=usable,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        entries = list(pool.map(metadata, enumerate(sampled)))
    return dict(
        task=task, repo=repo, revision=rev, available_mcaps=len(bags), episodes=entries
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = list(pool.map(inspect_task, DEFAULT_BITS))
    args.output.write_text(json.dumps(tasks, indent=2) + "\n")
    for t in tasks:
        print(
            t["task"],
            t["available_mcaps"],
            sum(e["compatible_metadata"] for e in t["episodes"]),
            "/10",
        )
