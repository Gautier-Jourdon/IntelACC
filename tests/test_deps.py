"""Unit tests for intelacc.deps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intelacc import deps  # noqa: E402


class TestDeps(unittest.TestCase):
    def test_get_missing_dependencies_required_only(self) -> None:
        with mock.patch.object(deps, "is_package_installed", side_effect=lambda name: name != "torch"):
            missing = deps.get_missing_dependencies(include_optional=False)
            self.assertEqual([d.package for d in missing], ["torch"])

    def test_get_missing_dependencies_including_optional(self) -> None:
        with mock.patch.object(deps, "is_package_installed", return_value=False):
            missing = deps.get_missing_dependencies(include_optional=True)
            self.assertEqual([d.package for d in missing], ["torch", "torch-directml"])

    def test_install_packages_invokes_pip(self) -> None:
        fake_result = mock.Mock(returncode=0)
        with mock.patch.object(deps.subprocess, "run", return_value=fake_result) as run_mock:
            ok = deps.install_packages(["torch"])
        self.assertTrue(ok)
        run_mock.assert_called_once_with(
            [sys.executable, "-m", "pip", "install", "torch"],
            check=False,
        )

    def test_prompt_install_declined(self) -> None:
        missing = [deps.DEPENDENCIES[0]]
        with mock.patch("builtins.input", return_value="n"), mock.patch.object(
            deps, "install_packages"
        ) as install_mock:
            ok = deps.prompt_install(missing, auto_yes=False)
        self.assertFalse(ok)
        install_mock.assert_not_called()

    def test_prompt_install_accepted(self) -> None:
        missing = [deps.DEPENDENCIES[0]]
        with mock.patch("builtins.input", return_value="y"), mock.patch.object(
            deps, "install_packages", return_value=True
        ) as install_mock, mock.patch.object(
            deps, "is_package_installed", return_value=True
        ):
            ok = deps.prompt_install(missing, auto_yes=False)
        self.assertTrue(ok)
        install_mock.assert_called_once_with(["torch"])

    def test_prompt_install_auto_yes(self) -> None:
        missing = [deps.DEPENDENCIES[0]]
        with mock.patch.object(
            deps, "install_packages", return_value=True
        ) as install_mock, mock.patch.object(
            deps, "is_package_installed", return_value=True
        ):
            ok = deps.prompt_install(missing, auto_yes=True)
        self.assertTrue(ok)
        install_mock.assert_called_once_with(["torch"])

    def test_main_check_returns_nonzero_when_missing(self) -> None:
        with mock.patch.object(deps, "is_package_installed", return_value=False):
            code = deps.main(["--check"])
        self.assertEqual(code, 1)

    def test_main_check_returns_zero_when_installed(self) -> None:
        with mock.patch.object(deps, "is_package_installed", return_value=True):
            code = deps.main(["--check"])
        self.assertEqual(code, 0)

    def test_ensure_git_already_installed(self) -> None:
        with mock.patch.object(deps, "is_git_installed", return_value=True):
            self.assertTrue(deps.ensure_git())

    def test_ensure_git_declined(self) -> None:
        with mock.patch.object(deps, "is_git_installed", return_value=False), mock.patch.object(
            deps, "_get_git_install_command", return_value=["winget", "install", "Git.Git"]
        ), mock.patch("builtins.input", return_value="n"):
            self.assertFalse(deps.ensure_git(auto_yes=False))

    def test_ensure_git_accepted_and_installed(self) -> None:
        fake_result = mock.Mock(returncode=0)
        with mock.patch.object(
            deps, "is_git_installed", side_effect=[False, True]
        ), mock.patch.object(
            deps, "_get_git_install_command", return_value=["winget", "install", "Git.Git"]
        ), mock.patch(
            "builtins.input", return_value="y"
        ), mock.patch.object(
            deps.subprocess, "run", return_value=fake_result
        ) as run_mock:
            self.assertTrue(deps.ensure_git(auto_yes=False))
        run_mock.assert_called_once_with(["winget", "install", "Git.Git"], check=False)

    def test_main_check_git_missing_returns_nonzero(self) -> None:
        with mock.patch.object(deps, "is_package_installed", return_value=True), mock.patch.object(
            deps, "is_git_installed", return_value=False
        ):
            code = deps.main(["--check", "--git"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
