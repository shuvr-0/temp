"""Pick the device to train on: NVIDIA CUDA, then Intel XPU (Arc), then CPU.

On a machine with both an Intel integrated GPU and an Arc card, the Arc card is
chosen. Override with --device (for example --device cpu or --device xpu:1).
"""
import torch


def xpu_available():
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def pick_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if xpu_available():
        names = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
        arc = [i for i, n in enumerate(names) if "arc" in n.lower()]
        return torch.device("xpu", arc[0] if arc else 0)
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "xpu":
        return torch.xpu.get_device_name(device.index or 0)
    return "CPU"


def synchronize(device):
    """Wait for queued GPU work, so measured training times are real."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)
