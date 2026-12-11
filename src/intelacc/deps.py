
"""
Dependency checker and interactive installer for IntelACC.

Provides dependency inspection, compatibility checks and installation
through the active Python environment.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys

from dataclasses import dataclass
from typing import Sequence


# ---------------------------------------------------------------------------
# Dependency definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dependency:
    """Describes a Python package dependency."""

    package: str
    import_name: str
    required: bool = True
    description: str = ""
    supported_platforms: tuple[str, ...] = ()


DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency(
        package="torch",
        import_name="torch",
        required=True,
        description="PyTorch core library",
    ),
    Dependency(
        package="torch-directml",
        import_name="torch_directml",
        required=False,
        description="DirectML backend for Intel Arc GPUs on Windows",
        supported_platforms=("Windows",),
    ),
)


# ---------------------------------------------------------------------------
# Dependency inspection
# ---------------------------------------------------------------------------

def is_package_installed(import_name: str) -> bool:
    """Check whether a Python module can be resolved."""

    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def get_installed_version(package: str) -> str | None:
    """Return the installed package version, if available."""

    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def is_platform_supported(dep: Dependency) -> bool:
    """Check whether a dependency supports the current platform."""

    if not dep.supported_platforms:
        return True

    return platform.system() in dep.supported_platforms


def get_missing_dependencies(
    include_optional: bool = False,
) -> list[Dependency]:
    """Return dependencies that are not installed."""

    missing: list[Dependency] = []

    for dep in DEPENDENCIES:

        if not dep.required and not include_optional:
            continue

        if not is_platform_supported(dep):
            continue

        if not is_package_installed(dep.import_name):
            missing.append(dep)

    return missing


def get_installed_dependencies(
    include_optional: bool = False,
) -> list[tuple[Dependency, str | None]]:
    """Return installed dependencies and their versions."""

    installed = []

    for dep in DEPENDENCIES:

        if not dep.required and not include_optional:
            continue

        if not is_platform_supported(dep):
            continue

        if is_package_installed(dep.import_name):
            installed.append(
                (dep, get_installed_version(dep.package))
            )

    return installed


# ---------------------------------------------------------------------------
# Dependency reporting
# ---------------------------------------------------------------------------

def print_dependency_report(
    include_optional: bool = False,
) -> None:
    """Display the dependency status."""

    print("\nIntelACC - Dependency Diagnostics")
    print("=" * 42)

    print(f"Python      : {platform.python_version()}")
    print(f"Platform    : {platform.system()}")
    print(f"Architecture: {platform.machine()}")

    installed = get_installed_dependencies(include_optional)
    missing = get_missing_dependencies(include_optional)

    print("\nInstalled dependencies:")

    if not installed:
        print("  None")

    for dep, version in installed:
        version_text = version or "Unknown version"
        kind = "Required" if dep.required else "Optional"

        print(
            f"  [OK] {dep.package} "
            f"({version_text}) [{kind}]"
        )

    print("\nMissing dependencies:")

    if not missing:
        print("  None")

    for dep in missing:
        kind = "Required" if dep.required else "Optional"

        print(
            f"  [MISSING] {dep.package} [{kind}]"
        )

        if dep.description:
            print(f"            {dep.description}")

    unsupported = [
        dep
        for dep in DEPENDENCIES
        if not dep.required
        and include_optional
        and not is_platform_supported(dep)
    ]

    if unsupported:
        print("\nUnsupported on this platform:")

        for dep in unsupported:
            print(
                f"  [SKIPPED] {dep.package} "
                f"(requires {', '.join(dep.supported_platforms)})"
            )

    print("\nSystem tools:")
    git_status = "[OK] git" if is_git_installed() else "[MISSING] git (required for --update)"
    print(f"  {git_status}")

    print("\n" + "=" * 42)

    if not missing:
        print("All checked dependencies are installed.")
    else:
        print(f"{len(missing)} missing dependency/dependencies detected.")


# ---------------------------------------------------------------------------
# Dependency installation
# ---------------------------------------------------------------------------

def install_packages(
    packages: Sequence[str],
    upgrade: bool = False,
) -> bool:
    """Install packages using pip in the active Python environment."""

    if not packages:
        return True

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
    ]

    if upgrade:
        cmd.append("--upgrade")

    cmd.extend(packages)

    print("\nRunning pip:")
    print(" ".join(cmd))
    print()

    try:
        result = subprocess.run(cmd, check=False)

    except KeyboardInterrupt:
        print("\nInstallation interrupted.")
        return False

    except OSError as exc:
        print(f"\nInstallation error: {exc}")
        return False

    return result.returncode == 0


def prompt_install(
    missing: Sequence[Dependency],
    auto_yes: bool = False,
) -> bool:
    """Prompt the user before installing missing dependencies."""

    if not missing:
        return True

    print("\nMissing dependencies detected:")

    for dep in missing:
        kind = "required" if dep.required else "optional"

        print(f"  - {dep.package} ({kind})")

        if dep.description:
            print(f"      {dep.description}")

    if not auto_yes:

        try:
            answer = input(
                "\nInstall missing dependencies now? [y/N]: "
            ).strip().lower()

        except (EOFError, KeyboardInterrupt):
            print("\nInstallation cancelled.")
            return False

        if answer not in ("y", "yes"):
            print("Installation skipped.")
            return False

    packages = [dep.package for dep in missing]

    success = install_packages(packages)

    if not success:
        print("\nSome dependencies could not be installed.")
        return False

    importlib.invalidate_caches()
    remaining = get_missing_dependencies(
        include_optional=True
    )

    remaining_names = {
        dep.package for dep in remaining
    }

    failed = [
        dep for dep in missing
        if dep.package in remaining_names
    ]

    if failed:
        print("\nInstallation verification failed:")

        for dep in failed:
            print(f"  [ERROR] {dep.package}")

        return False

    print("\nDependencies successfully installed.")

    return True


def ensure_dependencies(
    include_optional: bool = False,
    auto_yes: bool = False,
) -> bool:
    """Check dependencies and optionally install missing packages."""

    missing = get_missing_dependencies(
        include_optional=include_optional
    )

    if not missing:
        return True

    return prompt_install(
        missing,
        auto_yes=auto_yes,
    )


# ---------------------------------------------------------------------------
# System tools (Git)
# ---------------------------------------------------------------------------

def is_git_installed() -> bool:
    """Return True if the git executable is available on PATH."""
    return shutil.which("git") is not None


def _get_git_install_command() -> list[str] | None:
    """Return a platform-appropriate command to install Git, if available."""
    system = platform.system()

    if system == "Windows" and shutil.which("winget"):
        return ["winget", "install", "--id", "Git.Git", "-e", "--source", "winget"]

    if system == "Darwin" and shutil.which("brew"):
        return ["brew", "install", "git"]

    if system == "Linux":
        if shutil.which("apt-get"):
            return ["sudo", "apt-get", "install", "-y", "git"]
        if shutil.which("dnf"):
            return ["sudo", "dnf", "install", "-y", "git"]
        if shutil.which("pacman"):
            return ["sudo", "pacman", "-S", "--noconfirm", "git"]

    return None


def ensure_git(auto_yes: bool = False) -> bool:
    """Check if Git is installed and offer to install it if missing."""
    if is_git_installed():
        return True

    print("\nGit is not installed (required for installing updates from GitHub).")
    cmd = _get_git_install_command()

    if cmd is None:
        print("No supported package manager found. Please install Git manually from https://git-scm.com/")
        return False

    if not auto_yes:
        try:
            answer = input("Install Git now? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nGit installation cancelled.")
            return False

        if answer not in ("y", "yes"):
            print("Git installation skipped.")
            return False

    print("\nRunning:")
    print(" ".join(cmd))
    print()

    try:
        result = subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        print("\nGit installation interrupted.")
        return False
    except OSError as exc:
        print(f"\nGit installation error: {exc}")
        return False

    if result.returncode != 0:
        print("\nGit installation failed.")
        return False

    if not is_git_installed():
        print("\nGit was installed, but 'git' is not yet in PATH. Restart your terminal and try again.")
        return False

    print("\nGit successfully installed.")
    return True


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def _parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        prog="intelacc",
        description="IntelACC dependency manager.",
    )

    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Install missing dependencies without confirmation.",
    )

    parser.add_argument(
        "--optional",
        "--directml",
        action="store_true",
        dest="include_optional",
        help="Include optional dependencies.",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check dependency status without installing.",
    )

    parser.add_argument(
        "--git",
        action="store_true",
        help="Check and install Git if missing (required for --update).",
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Dependency management entry point."""

    args = _parse_args(argv)

    print_dependency_report(
        include_optional=args.include_optional
    )

    missing = get_missing_dependencies(
        include_optional=args.include_optional
    )

    if args.check:
        if missing or (args.git and not is_git_installed()):
            return 1
        return 0

    ok = True
    if missing:
        ok = prompt_install(
            missing,
            auto_yes=args.yes,
        )

    if ok and args.git:
        ok = ensure_git(auto_yes=args.yes)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
