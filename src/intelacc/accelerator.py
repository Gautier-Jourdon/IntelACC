import contextlib
import os
import re
import sys

# Configure environment before importing PyTorch to isolate the Intel Arc dGPU
os.environ.setdefault("ZE_AFFINITY_MASK", "0")

try:
    import torch
except ImportError:
    print(
        "[IntelAccelerator] Error: PyTorch is not installed in this environment. "
        "Run 'python -m intelacc.deps' to install missing dependencies.",
        file=sys.stderr,
    )
    raise

_SOFTWARE_RENDERER_MARKERS = (
    "microsoft basic render",
    "llvmpipe",
    "swiftshader",
)

_IGPU_MARKERS = (
    "uhd graphics",
    "hd graphics",
    "iris",
    "integrated",
    "igpu",
    "apu",
)

_AMD_IGPU_PATTERN = re.compile(r"\bradeon(?:\(tm\))?\s+(?:graphics|\d{3}m|vega\s*[1-9]\b)", re.IGNORECASE)
_INTEL_ARC_DGPU_PATTERN = re.compile(r"\barc(?:\(tm\))?\s+(?:pro\s+)?[ab]\d{3}\b", re.IGNORECASE)


def _is_software_renderer(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in _SOFTWARE_RENDERER_MARKERS)


def _is_igpu_name(name: str) -> bool:
    """Return True if the adapter name matches a CPU integrated GPU (iGPU / APU)."""
    lowered = name.lower()
    if any(marker in lowered for marker in _IGPU_MARKERS):
        return True
    if _AMD_IGPU_PATTERN.search(name):
        return True
    if "intel" in lowered and "arc" in lowered and not _INTEL_ARC_DGPU_PATTERN.search(name):
        return True
    if re.search(r"\bintel(?:\(r\))?\s+graphics\b", lowered):
        return True
    return False


class IntelAccelerator:
    """Hardware acceleration manager for Intel Arc dGPUs (XPU / DirectML),
    with automatic fallback to CPU iGPU/APU and multi-core CPU."""

    def __init__(self, silent: bool = False):
        self.silent = silent
        self.backend = "cpu"
        self.device_string = "cpu"
        self.device_index = 0
        self.gpu_name = "CPU"
        self.is_ready = False
        self.is_igpu = False
        self.supports_fused_rnn = True
        self.cpu_workers = max(1, (os.cpu_count() or 4) // 2)

        # 1. Native Intel XPU discrete GPU (oneAPI / SYCL)
        if self._init_xpu(igpu_only=False):
            pass

        # 2. Windows DirectML discrete GPU (via torch-directml)
        elif self._init_directml(igpu_only=False):
            pass

        # 3. CPU iGPU / APU fallback (XPU first, then DirectML)
        elif self._init_xpu(igpu_only=True):
            pass

        elif self._init_directml(igpu_only=True):
            pass

        # 4. Multi-threaded CPU fallback
        else:
            self.device = torch.device("cpu")
            torch.set_num_threads(self.cpu_workers)

        if not self.silent:
            print(f"[IntelAccelerator] {self.device_summary()}")

    def _init_xpu(self, igpu_only: bool = False) -> bool:
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return False

        count = torch.xpu.device_count() if hasattr(torch.xpu, "device_count") else 1
        for idx in range(max(1, count)):
            device_string = f"xpu:{idx}"
            device = torch.device(device_string)
            name = str(torch.xpu.get_device_name(device)).strip()
            if _is_software_renderer(name):
                continue
            is_igpu = _is_igpu_name(name)
            if is_igpu != igpu_only:
                continue

            self.backend = "xpu"
            self.device_index = idx
            self.device_string = device_string
            self.device = device
            self.gpu_name = name
            self.is_ready = True
            self.is_igpu = is_igpu
            self.supports_fused_rnn = True
            return True
        return False

    def _init_directml(self, igpu_only: bool = False) -> bool:
        try:
            import torch_directml  # type: ignore[import-not-found]

            count = torch_directml.device_count()
            for idx in range(count):
                name = str(torch_directml.device_name(idx)).strip()
                if _is_software_renderer(name):
                    continue
                is_igpu = _is_igpu_name(name)
                if is_igpu != igpu_only:
                    continue

                self.backend = "directml"
                self.device_index = idx
                self.device = torch_directml.device(idx)
                self.device_string = str(self.device)
                self.gpu_name = name
                self.is_ready = True
                self.is_igpu = is_igpu
                # DirectML does not support aten::_thnn_fused_lstm_cell; use PureLSTM instead
                self.supports_fused_rnn = False
                return True
        except Exception:
            pass
        return False

    def device_summary(self) -> str:
        if self.is_ready:
            label = "iGPU/APU acceleration enabled" if self.is_igpu else "GPU acceleration enabled"
            return (
                f"{label}: {self.gpu_name} "
                f"(backend={self.backend}, device={self.device_string})"
            )
        return f"No GPU detected — falling back to CPU ({self.cpu_workers} threads)"

    def context(self):
        if self.backend == "xpu" and hasattr(torch, "xpu"):
            return torch.xpu.device(self.device_index)
        return contextlib.nullcontext()

    def synchronize(self) -> None:
        if self.backend == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.synchronize()

    def to_device(self, obj):
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.to_device(item) for item in obj)
        try:
            return obj.to(self.device)
        except AttributeError:
            return obj
