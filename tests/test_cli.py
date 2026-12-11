"""Unit tests for intelacc.cli modules."""

from __future__ import annotations

import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intelacc.cli import diagnostic, main as cli_main, updater  # noqa: E402


class TestCliMain(unittest.TestCase):
    def test_check_cpu_dispatches_to_diagnostics(self) -> None:
        with mock.patch.object(cli_main, "run_diagnostics", return_value=0) as diag_mock:
            code = cli_main.main(["--check", "cpu"])
        self.assertEqual(code, 0)
        diag_mock.assert_called_once_with("cpu")

    def test_deps_dispatches_to_deps_main(self) -> None:
        with mock.patch.object(cli_main, "deps_main", return_value=0) as deps_mock:
            code = cli_main.main(["--deps", "--check"])
        self.assertEqual(code, 0)
        deps_mock.assert_called_once_with(["--check"])

    def test_update_dispatches_to_updater(self) -> None:
        with mock.patch.object(cli_main, "update_package", return_value=0) as upd_mock:
            code = cli_main.main(["--update"])
        self.assertEqual(code, 0)
        upd_mock.assert_called_once_with()

    def test_no_args_prints_help(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            code = cli_main.main([])
        self.assertEqual(code, 0)
        self.assertIn("IntelACC", buf.getvalue())


class TestDiagnostic(unittest.TestCase):
    def test_detect_gpus_xpu_and_directml_skips_software_renderer(self) -> None:
        fake_torch = types.SimpleNamespace(
            xpu=types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda _idx: "Intel(R) Arc(TM) B580 Graphics",
            )
        )
        dml_names = ["Microsoft Basic Render Driver", "AMD Radeon(TM) 780M"]
        fake_dml = types.SimpleNamespace(
            device_count=lambda: len(dml_names),
            device_name=lambda idx: dml_names[idx],
        )

        with mock.patch.object(diagnostic.importlib.util, "find_spec", return_value=object()), mock.patch.dict(
            sys.modules, {"torch": fake_torch, "torch_directml": fake_dml}
        ):
            devices = diagnostic.detect_gpus()

        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0].backend, "XPU")
        self.assertFalse(devices[0].is_igpu)
        self.assertEqual(devices[1].backend, "DirectML")
        self.assertEqual(devices[1].name, "AMD Radeon(TM) 780M")
        self.assertTrue(devices[1].is_igpu)

    def test_check_cpu_returns_zero(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            code = diagnostic.check_cpu()
        self.assertEqual(code, 0)
        self.assertIn("CPU Diagnostics", buf.getvalue())

    def test_get_cpu_architecture_normalization(self) -> None:
        cases = {
            "AMD64": "x64",
            "x86_64": "x64",
            "x86": "x32",
            "i686": "x32",
            "ARM64": "arm64",
            "aarch64": "arm64",
        }
        for raw, expected in cases.items():
            with mock.patch.object(diagnostic.platform, "machine", return_value=raw):
                self.assertEqual(diagnostic._get_cpu_architecture(), expected)


class TestUpdater(unittest.TestCase):
    def test_is_newer_version(self) -> None:
        self.assertTrue(updater.is_newer_version("1.0.0", "1.1.0"))
        self.assertFalse(updater.is_newer_version("1.0.0", "1.0.0"))
        self.assertFalse(updater.is_newer_version("1.2.0", "1.1.9"))

    def test_install_update_aborts_if_git_unavailable(self) -> None:
        with mock.patch.object(updater, "ensure_git", return_value=False), mock.patch.object(
            updater.subprocess, "run"
        ) as run_mock:
            ok = updater.install_update("v1.1.0")
        self.assertFalse(ok)
        run_mock.assert_not_called()

    def test_install_update_runs_pip_when_git_available(self) -> None:
        fake_result = mock.Mock(returncode=0)
        with mock.patch.object(updater, "ensure_git", return_value=True), mock.patch.object(
            updater.subprocess, "run", return_value=fake_result
        ) as run_mock:
            ok = updater.install_update("v1.1.0")
        self.assertTrue(ok)
        run_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
