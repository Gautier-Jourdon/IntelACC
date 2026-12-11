# IntelACC

**IntelACC** is a lightweight PyTorch hardware acceleration manager and CLI toolkit designed to make using **Intel Arc GPUs** (and CPU integrated GPUs / APUs) straightforward across Windows and Linux, with an automatic multi-threaded CPU fallback.

> [!NOTE]
> **Disclaimer:** IntelACC is an independent open-source project and is **not** affiliated with, endorsed by, or sponsored by Intel Corporation. It is built to help Intel Arc GPU users configure and use PyTorch hardware acceleration more easily. "Intel", "Intel Arc", and "oneAPI" are trademarks of Intel Corporation.

---

## Features

- **Automatic Backend Selection** in priority order:
  1. **Intel XPU (dGPU)** — Native oneAPI / SYCL acceleration via `torch.xpu`
  2. **DirectML (dGPU)** — Windows DirectX 12 acceleration via `torch-directml`
  3. **iGPU / APU Fallback** — Integrated CPU graphics via `XPU` or `DirectML` (software renderers such as *Microsoft Basic Render Driver* are skipped)
  4. **Multi-threaded CPU Fallback** — Automatically configures `torch.set_num_threads(...)` when no hardware GPU is available
- **PyTorch Helpers**:
  - `to_device(obj)` recursively moves tensors, lists, and tuples to the active device
  - `context()` and `synchronize()` abstract backend-specific device contexts and synchronization
  - `supports_fused_rnn` flags backends like DirectML where `aten::_thnn_fused_lstm_cell` is unsupported
- **Built-in CLI (`intelacc`)**:
  - CPU & GPU hardware diagnostics (`--check cpu`, `--check gpu`)
  - Dependency checker and interactive installer for `torch`, `torch-directml`, and `git` (`--deps`)
  - Self-updater via GitHub Releases (`--update`)

---

## Requirements

- **Python** `>= 3.10`
- **PyTorch** (`torch`)
- **Optional (Windows DirectML):** `torch-directml`
- **Optional (Self-updater):** `git` (can be checked and installed via `intelacc --deps --git`)

---

## Installation

### From source

```bash
git clone https://github.com/Gautier-Jourdon/IntelACC.git
cd IntelACC
pip install .
```

With optional DirectML support on Windows:

```bash
pip install ".[directml]"
```

For development (testing and packaging):

```bash
pip install ".[dev]"
```

---

## Python Usage

```python
import torch
from intelacc import IntelAccelerator

acc = IntelAccelerator()
# Example output:
# [IntelAccelerator] GPU acceleration enabled: Intel(R) Arc(TM) B580 Graphics (backend=xpu, device=xpu:0)

model = torch.nn.Linear(128, 64)
x = torch.randn(16, 128)

model, x = acc.to_device([model, x])

with acc.context():
    output = model(x)

acc.synchronize()
```

### Key Attributes & Methods

| Member | Description |
| :--- | :--- |
| `acc.backend` | Active backend (`"xpu"`, `"directml"`, or `"cpu"`) |
| `acc.device` | PyTorch / DirectML device object |
| `acc.device_string` | Device identifier string (e.g. `"xpu:0"`, `"privateuseone:0"`, `"cpu"`) |
| `acc.gpu_name` | Detected GPU name or `"CPU"` |
| `acc.is_ready` | `True` when a hardware GPU/iGPU backend is active |
| `acc.is_igpu` | `True` when running on an integrated GPU / APU |
| `acc.supports_fused_rnn` | `False` on DirectML where fused LSTM cells are unsupported |
| `acc.device_summary()` | Human-readable status string |
| `acc.to_device(obj)` | Moves tensors or nested lists/tuples to `acc.device` |
| `acc.context()` | Returns the active device context manager (or `nullcontext()`) |
| `acc.synchronize()` | Synchronizes execution on XPU |

---

## CLI Usage

```bash
# Show version
intelacc --version

# Run hardware diagnostics
intelacc --check cpu
intelacc --check gpu

# Check and install missing Python dependencies
intelacc --deps
intelacc --deps --optional        # Include torch-directml on Windows
intelacc --deps --git             # Also check/install Git (for --update)
intelacc --deps --check           # Non-interactive status check (exit 1 if missing)
intelacc --deps -y                # Auto-confirm installation

# Check for and install updates from GitHub Releases
intelacc --update

# Downgrade to an earlier release (interactive list or specific version)
intelacc --downgrade
intelacc --downgrade 1.0.0

# Uninstall IntelACC and its CLI
intelacc --uninstall
```

> You can also invoke the dependency manager directly without importing PyTorch:
> `python -m intelacc.deps`

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
