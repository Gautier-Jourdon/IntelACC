"""Unit tests for intelacc.accelerator."""

from __future__ import annotations

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intelacc import accelerator as acc_mod  # noqa: E402
from intelacc.accelerator import IntelAccelerator  # noqa: E402


def _make_fake_torch(
    *,
    xpu_devices: list[str] | None = None,
    cuda_available: bool = False,
) -> types.SimpleNamespace:
    """Build a minimal mock torch module for deterministic backend tests."""
    devices = xpu_devices or []
    fake_torch = types.SimpleNamespace()
    fake_torch.device = lambda s: f"device({s})"
    fake_torch.set_num_threads = mock.MagicMock()

    def _xpu_name(dev: str) -> str:
        idx = int(str(dev).rstrip(")").split(":")[1])
        return devices[idx]

    fake_torch.xpu = types.SimpleNamespace(
        is_available=lambda: len(devices) > 0,
        device_count=lambda: len(devices),
        get_device_name=_xpu_name,
        device=lambda idx: f"xpu_ctx({idx})",
        synchronize=mock.MagicMock(),
    )
    # Kept on mock only to verify IntelAccelerator never falls back to CUDA.
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda _idx: "NVIDIA RTX 4090",
        device=lambda idx: f"cuda_ctx({idx})",
        synchronize=mock.MagicMock(),
    )
    return fake_torch


class TestIntelAccelerator(unittest.TestCase):
    def test_xpu_dgpu_selected_first(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=["Intel(R) Arc(TM) B580 Graphics"])
        with mock.patch.object(acc_mod, "torch", fake_torch):
            acc = IntelAccelerator(silent=True)
            ctx = acc.context()
            acc.synchronize()

        self.assertEqual(acc.backend, "xpu")
        self.assertEqual(acc.device_string, "xpu:0")
        self.assertEqual(acc.gpu_name, "Intel(R) Arc(TM) B580 Graphics")
        self.assertTrue(acc.is_ready)
        self.assertFalse(acc.is_igpu)
        self.assertTrue(acc.supports_fused_rnn)
        self.assertEqual(ctx, "xpu_ctx(0)")
        fake_torch.xpu.synchronize.assert_called_once()

    def test_directml_dgpu_selected_when_no_xpu(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=[])
        dml_names = ["Intel(R) UHD Graphics 770", "Intel(R) Arc(TM) A770 Graphics"]
        fake_dml = types.SimpleNamespace(
            device_count=lambda: len(dml_names),
            device=lambda idx: f"privateuseone:{idx}",
            device_name=lambda idx: dml_names[idx],
        )
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": fake_dml}
        ):
            acc = IntelAccelerator(silent=True)
            ctx = acc.context()
            acc.synchronize()

        self.assertEqual(acc.backend, "directml")
        self.assertEqual(acc.device_index, 1)
        self.assertEqual(acc.device_string, "privateuseone:1")
        self.assertEqual(acc.gpu_name, "Intel(R) Arc(TM) A770 Graphics")
        self.assertTrue(acc.is_ready)
        self.assertFalse(acc.is_igpu)
        self.assertFalse(acc.supports_fused_rnn)
        self.assertIsInstance(ctx, contextlib.nullcontext)
        fake_torch.xpu.synchronize.assert_not_called()

    def test_xpu_igpu_fallback_when_no_dgpu(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=["Intel(R) Arc(TM) Graphics"])
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": None}
        ):
            acc = IntelAccelerator(silent=True)
            ctx = acc.context()

        self.assertEqual(acc.backend, "xpu")
        self.assertEqual(acc.device_string, "xpu:0")
        self.assertEqual(acc.gpu_name, "Intel(R) Arc(TM) Graphics")
        self.assertTrue(acc.is_ready)
        self.assertTrue(acc.is_igpu)
        self.assertEqual(ctx, "xpu_ctx(0)")
        self.assertIn("iGPU/APU acceleration enabled", acc.device_summary())

    def test_directml_apu_fallback_skips_software_renderer(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=[])
        dml_names = ["Microsoft Basic Render Driver", "  AMD Radeon(TM) 780M  "]
        fake_dml = types.SimpleNamespace(
            device_count=lambda: len(dml_names),
            device=lambda idx: f"privateuseone:{idx}",
            device_name=lambda idx: dml_names[idx],
        )
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": fake_dml}
        ):
            acc = IntelAccelerator(silent=True)

        self.assertEqual(acc.backend, "directml")
        self.assertEqual(acc.device_index, 1)
        self.assertEqual(acc.device_string, "privateuseone:1")
        self.assertEqual(acc.gpu_name, "AMD Radeon(TM) 780M")
        self.assertTrue(acc.is_ready)
        self.assertTrue(acc.is_igpu)
        self.assertFalse(acc.supports_fused_rnn)

    def test_cpu_fallback_only_even_if_cuda_available(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=[], cuda_available=True)
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": None}
        ):
            acc = IntelAccelerator(silent=True)

        self.assertEqual(acc.backend, "cpu")
        self.assertEqual(acc.device_string, "cpu")
        self.assertEqual(acc.gpu_name, "CPU")
        self.assertFalse(acc.is_ready)
        self.assertFalse(acc.is_igpu)
        self.assertTrue(acc.supports_fused_rnn)
        fake_torch.set_num_threads.assert_called_once_with(acc.cpu_workers)
        fake_torch.cuda.synchronize.assert_not_called()
        self.assertIsInstance(acc.context(), contextlib.nullcontext)

    def test_device_summary_and_silent_flag(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=[])
        buf = io.StringIO()
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": None}
        ), mock.patch("sys.stdout", buf):
            acc = IntelAccelerator(silent=False)

        output = buf.getvalue()
        self.assertIn("[IntelAccelerator]", output)
        self.assertIn("No GPU detected", output)
        self.assertIn(f"{acc.cpu_workers} threads", output)

        fake_torch_xpu = _make_fake_torch(xpu_devices=["Intel(R) Arc(TM) B580 Graphics"])
        with mock.patch.object(acc_mod, "torch", fake_torch_xpu):
            acc_xpu = IntelAccelerator(silent=True)
        self.assertEqual(
            acc_xpu.device_summary(),
            "GPU acceleration enabled: Intel(R) Arc(TM) B580 Graphics (backend=xpu, device=xpu:0)",
        )

    def test_to_device_handles_tensors_containers_and_primitives(self) -> None:
        fake_torch = _make_fake_torch(xpu_devices=[])
        with mock.patch.object(acc_mod, "torch", fake_torch), mock.patch.dict(
            sys.modules, {"torch_directml": None}
        ):
            acc = IntelAccelerator(silent=True)

        tensor_like = mock.MagicMock()
        tensor_like.to.return_value = "moved"

        self.assertEqual(acc.to_device(tensor_like), "moved")
        tensor_like.to.assert_called_with("device(cpu)")

        nested = [tensor_like, (tensor_like, 42, "keep")]
        result = acc.to_device(nested)
        self.assertEqual(result, ["moved", ("moved", 42, "keep")])
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[1], tuple)


if __name__ == "__main__":
    unittest.main()
