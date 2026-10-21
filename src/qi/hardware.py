"""CUDA capability is authoritative; marketing/NVML names are diagnostics only."""
from __future__ import annotations

from dataclasses import dataclass

from qi.specs import DeviceSpec, UnsupportedConfiguration

NVIDIA_TARGETS = ("sm87", "sm89", "sm90", "sm110", "sm120", "sm121")


@dataclass(frozen=True)
class DeviceInfo:
    device: str
    name: str
    target: str
    total_memory: int
    free_memory: int


def probe_device(spec: DeviceSpec) -> DeviceInfo:
    if spec.device == "cpu":
        if spec.target != "cpu":
            raise UnsupportedConfiguration("CPU device requires target='cpu'")
        return DeviceInfo("cpu", "CPU", "cpu", 0, 0)
    if not spec.device.startswith("cuda"):
        raise UnsupportedConfiguration("Only NVIDIA CUDA is implemented")
    import torch

    if not torch.cuda.is_available():
        raise UnsupportedConfiguration("CUDA is unavailable in this Python environment")
    device = torch.device(spec.device)
    index = torch.cuda.current_device() if device.index is None else device.index
    major, minor = torch.cuda.get_device_capability(index)
    target = f"sm{major}{minor}"
    if target != spec.target:
        raise UnsupportedConfiguration(
            f"Requested {spec.target}, CUDA reports {target}; GPU name is not used for dispatch"
        )
    if target not in NVIDIA_TARGETS:
        raise UnsupportedConfiguration(f"{target} is not in the NVIDIA target registry")
    free, total = torch.cuda.mem_get_info(index)
    return DeviceInfo(f"cuda:{index}", torch.cuda.get_device_name(index), target, total, free)


class NvidiaBackend:
    def probe(self, spec):
        return probe_device(spec)

    def capabilities(self):
        from qi.specs import Capability, CapabilityReport
        return CapabilityReport('nvidia', 'cuda', tuple(
            Capability(target, 'implemented' if target=='sm90' else 'unsupported',
                       'CUDA capability dispatch' if target=='sm90' else 'reserved FlashRT-compatible target; kernels not validated')
            for target in NVIDIA_TARGETS))

    def create_context(self, spec):
        self.probe(spec)
        import torch
        return torch.cuda.device(spec.device)
