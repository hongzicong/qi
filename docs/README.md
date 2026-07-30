# Guides

## 0 Environment Setup

| Guide | Notes |
|-------|-------|
| [RTX 4090](4090.md) | Local workstation; requires NVIDIA Container Toolkit |
| [EPFL RCP](epfl.md) | EPFL cluster; uses RunAI with a private registry |
| [Jetson Orin](jetson.md) | Edge device (ARM64) |

## 1.0 Quick Start

```python
from qi import (
    InferenceMode,
    ObservationBundle,
    WAMRequest,
    create_runner,
)

with create_runner(
    ckpt="checkpoints/weights/step_008140.pt",
    dataset_stats="checkpoints/dataset_stats.json",
) as runner:
    artifacts = runner.infer(
        WAMRequest(
            observation=ObservationBundle(
                cameras={"cam_high": high, "cam_left_wrist": left, "cam_right_wrist": right},
                state=state,
                prompt="clean the table",
            ),
            mode=InferenceMode.ACTION,
        )
    )
```

`runner.capabilities` declares supported inference modes and execution features;
the returned artifacts carry request provenance and model profile information.
See §1.1 for the benchmark-ready example.

## 1.1 Dry-Run Test

Once the container is set up, follow [common.md](common.md) to download the required checkpoints and run the dry-run test.

## 1.2 Dataset Evaluation

| Guide | Notes |
|-------|-------|
| [RoboTwin Evaluation](robotwin.md) | Covers submodule setup, asset preparation, and the benchmark manager workflow |

## 1.3 Real-Robot Deployment

| Guide | Notes |
|-------|-------|
| [Cobot Magic](deploy_real_bot.md) | Physical robot deployment |