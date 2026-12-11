
"""
Hardware diagnostics for IntelACC.

Provides CPU information and GPU backend detection.
PyTorch is loaded lazily, only when GPU diagnostics are requested.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Hardware information
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GPUDevice:
    """Represents a detected GPU backend."""

    name: str
    backend: str
    index: int
    is_igpu: bool = False
    available: bool = True


def _get_cpu_name() -> str:
    """Retrieve the human-readable CPU model name."""
    system = platform.system()

    # Windows: read brand string from registry (instant, no subprocess needed)
    if system == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                name = str(value).strip()
                if name:
                    return name
        except OSError:
            pass

    # Linux: /proc/cpuinfo
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as file:
                for line in file:
                    lowered = line.lower()
                    if lowered.startswith("model name") or lowered.startswith("hardware"):
                        name = line.split(":", 1)[1].strip()
                        if name:
                            return name
        except OSError:
            pass

    # macOS: sysctl
    elif system == "Darwin":
        try:
            name = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if name:
                return name
        except (OSError, subprocess.SubprocessError):
            pass

    fallback = platform.processor().strip()
    return fallback or "Unknown processor"


def _get_cpu_architecture() -> str:
    """Return normalized CPU architecture (x64, x32, arm64, etc.)."""
    machine = platform.machine().strip().lower()
    mapping = {
        "amd64": "x64",
        "x86_64": "x64",
        "x64": "x64",
        "x86": "x32",
        "i386": "x32",
        "i686": "x32",
        "x32": "x32",
        "arm64": "arm64",
        "aarch64": "arm64",
    }
    if machine in mapping:
        return mapping[machine]
    if machine.startswith("arm"):
        return "arm"
    return platform.machine().strip() or "Unknown"


def _get_cpu_core_count() -> tuple[int | None, int]:
    """Return physical and logical CPU core counts."""

    logical = os.cpu_count() or 1
    physical = None

    # psutil is optional
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        logical = psutil.cpu_count(logical=True) or logical

    except ImportError:
        pass

    return physical, logical


def _get_cpu_frequency() -> float | None:
    """Return the current CPU frequency in MHz, if available."""

    try:
        import psutil

        frequency = psutil.cpu_freq()

        if frequency:
            return frequency.current

    except (ImportError, OSError):
        pass

    return None


def _get_os_name() -> str:
    """Return the operating system name, distinguishing Windows 11 from Windows 10."""
    system = platform.system()
    release = platform.release()

    if system == "Windows" and release == "10":
        get_win_ver = getattr(sys, "getwindowsversion", None)
        if get_win_ver is not None and get_win_ver().build >= 22000:
            return "Windows 11"

    return f"{system} {release}".strip()


# ---------------------------------------------------------------------------
# CPU diagnostics
# ---------------------------------------------------------------------------

def check_cpu() -> int:
    """Display CPU hardware information."""

    print("\nIntelACC - CPU Diagnostics")
    print("=" * 42)

    name = _get_cpu_name()
    architecture = _get_cpu_architecture()
    physical, logical = _get_cpu_core_count()
    frequency = _get_cpu_frequency()

    print(f"Processor       : {name}")
    print(f"Architecture    : {architecture}")

    print(
        f"Physical cores  : {physical if physical is not None else 'Unknown'}"
    )

    print(f"Logical cores   : {logical}")

    if frequency is not None:
        print(f"Current clock   : {frequency:.0f} MHz")
    else:
        print("Current clock   : Unavailable")

    print(f"Operating system: {_get_os_name()}")

    print("=" * 42)

    return 0


# ---------------------------------------------------------------------------
# GPU backend detection
# ---------------------------------------------------------------------------

def _detect_xpu(torch, is_igpu_fn, is_sw_fn) -> list[GPUDevice]:
    """Detect Intel XPU devices through PyTorch."""

    devices = []

    try:
        if not hasattr(torch, "xpu"):
            return devices

        if not torch.xpu.is_available():
            return devices

        for index in range(torch.xpu.device_count()):
            name = str(torch.xpu.get_device_name(index)).strip()
            if is_sw_fn(name):
                continue
            devices.append(
                GPUDevice(
                    name=name,
                    backend="XPU",
                    index=index,
                    is_igpu=is_igpu_fn(name),
                )
            )

    except Exception as exc:
        print(f"[WARNING] XPU detection failed: {exc}")

    return devices


def _detect_directml(is_igpu_fn, is_sw_fn) -> list[GPUDevice]:
    """Detect DirectML devices."""

    devices = []

    try:
        import torch_directml

        count = torch_directml.device_count()

        for index in range(count):
            name = str(torch_directml.device_name(index)).strip()
            if is_sw_fn(name):
                continue

            devices.append(
                GPUDevice(
                    name=name,
                    backend="DirectML",
                    index=index,
                    is_igpu=is_igpu_fn(name),
                )
            )

    except ImportError:
        pass

    except Exception as exc:
        print(f"[WARNING] DirectML detection failed: {exc}")

    return devices


def detect_gpus() -> list[GPUDevice]:
    """
    Detect GPU devices using available computation backends.

    Detection order:
    1. Intel XPU
    2. DirectML

    PyTorch is optional for the CLI itself.
    """

    devices: list[GPUDevice] = []

    if importlib.util.find_spec("torch") is None:
        print(
            "[INFO] PyTorch is not installed. "
            "Framework-based GPU detection is unavailable."
        )
        return devices

    try:
        import torch
        from intelacc.accelerator import _is_igpu_name, _is_software_renderer

    except Exception as exc:
        print(f"[WARNING] PyTorch could not be loaded: {exc}")
        return devices

    devices.extend(_detect_xpu(torch, _is_igpu_name, _is_software_renderer))
    devices.extend(_detect_directml(_is_igpu_name, _is_software_renderer))

    return devices


# ---------------------------------------------------------------------------
# GPU diagnostics
# ---------------------------------------------------------------------------

def check_gpu() -> int:
    """Display all detected GPU devices."""

    print("\nIntelACC - GPU Diagnostics")
    print("=" * 42)

    print("Scanning available GPU backends...\n")

    devices = detect_gpus()

    if not devices:
        print("No compatible GPU backend detected.")
        print("CPU execution remains available.")

        print("=" * 42)
        return 0

    for device in devices:
        kind = "iGPU / APU" if device.is_igpu else "dGPU"
        print(f"[{device.index}] {device.name}")
        print(f"    Backend : {device.backend} ({kind})")
        print(f"    Status  : Available")
        print()

    print(
        f"[IntelACC] {len(devices)} GPU backend device(s) detected."
    )

    print("=" * 42)

    return 0


# ---------------------------------------------------------------------------
# Diagnostic dispatcher
# ---------------------------------------------------------------------------

def run_diagnostics(target: str) -> int:
    """Dispatch hardware diagnostics."""

    if target == "cpu":
        return check_cpu()

    if target == "gpu":
        return check_gpu()

    print(f"[ERROR] Unsupported diagnostic target: {target}")
    return 2
