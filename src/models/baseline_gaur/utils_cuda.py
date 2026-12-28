"""
CUDA and Hardware Utility Module for PyTorch (machine-agnostic).
Provides device selection, dynamic GPU VRAM logging, tensor helpers,
and runtime metadata collection for Weights & Biases reproducibility.
"""

import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


def _detect_git_commit_sha() -> str:
    """Returns short git commit SHA of the current repository, or 'unknown'."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=5,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except OSError:
        pass
    return "unknown"


def get_torch_device(prefer_cuda: bool = True) -> Any:
    """
    Returns the optimal PyTorch device when installed, otherwise `'cpu'`.
    """
    if not TORCH_AVAILABLE:
        print("[INFO] PyTorch is not installed in the current environment. Using CPU (NumPy/SciPy).")
        return "cpu"

    if prefer_cuda and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        print(f"[GPU ACTIVE] Using: {device_name} | CUDA: {cuda_version}")
        return torch.device("cuda:0")

    print("[CPU ACTIVE] CUDA not available or not preferred. Using CPU.")
    return torch.device("cpu")


def log_vram_usage(prefix: str | None = None) -> None:
    """
    Prints currently allocated and reserved GPU memory in Megabytes using the
    detected GPU name dynamically (no hardcoded device labels).
    """
    if TORCH_AVAILABLE and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        label = prefix if prefix is not None else f"[{device_name} VRAM]"
        allocated = torch.cuda.memory_allocated(0) / (1024**2)
        reserved = torch.cuda.memory_reserved(0) / (1024**2)
        print(f"{label} Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")
    else:
        label = prefix if prefix is not None else "[CPU]"
        print(f"{label} GPU memory stats unavailable (running on CPU).")


def get_runtime_metadata() -> dict[str, Any]:
    """Returns machine-agnostic metadata dictionary suitable for W&B config logging."""
    is_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    default_env = "colab" if is_colab else socket.gethostname()
    env_name = os.environ.get("ENV_NAME", default_env)

    cuda_available = bool(TORCH_AVAILABLE and torch.cuda.is_available())
    device_type = "cuda" if cuda_available else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "none"
    torch_version = str(torch.__version__) if TORCH_AVAILABLE else "not-installed"
    cuda_version = str(torch.version.cuda) if (TORCH_AVAILABLE and torch.version.cuda) else "none"

    return {
        "env_name": env_name,
        "device_type": device_type,
        "gpu_name": gpu_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "git_commit_sha": _detect_git_commit_sha(),
    }


def to_torch_tensor(
    arr: np.ndarray | list[Any],
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """
    Converts a NumPy array or list to a PyTorch tensor on the requested device.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed in the current environment.")

    if dtype is None:
        dtype = torch.float32

    if isinstance(arr, np.ndarray):
        tensor = torch.from_numpy(arr).to(dtype=dtype)
    else:
        tensor = torch.tensor(arr, dtype=dtype)

    if device is not None:
        tensor = tensor.to(device)
    return tensor
