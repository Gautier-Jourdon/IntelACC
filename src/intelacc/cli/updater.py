
"""
IntelACC update manager.

Checks GitHub Releases and installs newer versions
through the active Python environment.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from intelacc import __version__
from intelacc.deps import ensure_git


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GITHUB_REPOSITORY = "Gautier-Jourdon/IntelACC"

GITHUB_API_URL = (
    f"https://api.github.com/repos/{GITHUB_REPOSITORY}/releases/latest"
)

GITHUB_RELEASES_URL = (
    f"https://api.github.com/repos/{GITHUB_REPOSITORY}/releases"
)

GITHUB_INSTALL_URL = (
    f"git+https://github.com/{GITHUB_REPOSITORY}.git"
)


# ---------------------------------------------------------------------------
# Version management
# ---------------------------------------------------------------------------

def _version_tuple(version: str) -> tuple[int, ...] | None:
    """Convert a standard numeric version into a comparable tuple."""

    version = version.strip().lstrip("vV")

    if not re.fullmatch(r"\d+(?:\.\d+)*", version):
        return None

    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


def is_newer_version(
    current: str,
    latest: str,
) -> bool:
    """Check whether the remote version is newer."""

    current_version = _version_tuple(current)
    latest_version = _version_tuple(latest)

    if current_version is None or latest_version is None:
        raise ValueError(
            "Unsupported version format. "
            "Expected a numeric version such as 1.2.0."
        )

    length = max(len(current_version), len(latest_version))

    current_version += (0,) * (length - len(current_version))
    latest_version += (0,) * (length - len(latest_version))

    return latest_version > current_version


# ---------------------------------------------------------------------------
# GitHub API
# ---------------------------------------------------------------------------

def _github_get_json(url: str) -> dict | list | None:
    """Perform a GET request against the GitHub Releases API."""

    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "IntelACC-Updater",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )

    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        print(f"[ERROR] GitHub API returned HTTP {exc.code}.")

    except URLError as exc:
        print(f"[ERROR] Unable to reach GitHub: {exc.reason}")

    except (TimeoutError, OSError) as exc:
        print(f"[ERROR] Network error: {exc}")

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"[ERROR] Invalid GitHub API response: {exc}")

    return None


def get_latest_release() -> dict | None:
    """Retrieve the latest stable GitHub Release."""

    data = _github_get_json(GITHUB_API_URL)
    if not isinstance(data, dict):
        return None

    if data.get("draft") or data.get("prerelease"):
        print("[ERROR] Invalid stable release response.")
        return None

    return data


def get_releases() -> list[dict] | None:
    """Retrieve published stable GitHub Releases."""

    data = _github_get_json(GITHUB_RELEASES_URL)
    if not isinstance(data, list):
        return None

    return [
        rel
        for rel in data
        if isinstance(rel, dict) and not rel.get("draft") and not rel.get("prerelease")
    ]


# ---------------------------------------------------------------------------
# Update installation
# ---------------------------------------------------------------------------

def _run_pip_command(command: list[str], action_label: str) -> bool:
    """Run a pip command, detaching on Windows if invoked via intelacc.exe."""

    # On Windows, running intelacc.exe locks itself while pip tries to replace or remove it.
    # Spawn a detached process that waits briefly for intelacc.exe to exit.
    if os.name == "nt" and Path(sys.argv[0]).stem.lower() == "intelacc":
        helper_code = (
            "import subprocess, sys, time; "
            "time.sleep(1.0); "
            "rc = subprocess.call(sys.argv[1:]); "
            f"print('\\n{action_label} complete.' if rc == 0 else '\\n{action_label} failed.'); "
            "input('Press Enter to close...'); "
            "raise SystemExit(rc)"
        )
        helper_cmd = [sys.executable, "-c", helper_code, *command]
        try:
            creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            subprocess.Popen(helper_cmd, creationflags=creationflags)
        except OSError as exc:
            print(f"[ERROR] Unable to launch detached process: {exc}")
            return False

        print(
            f"{action_label} launched in a new window. Exiting intelacc.exe so the "
            "executable can be modified."
        )
        return True

    try:
        result = subprocess.run(command, check=False)
    except KeyboardInterrupt:
        print(f"\n{action_label} interrupted.")
        return False
    except OSError as exc:
        print(f"[ERROR] Unable to launch pip: {exc}")
        return False

    if result.returncode != 0:
        print(f"\n[ERROR] IntelACC {action_label.lower()} failed.")
        return False

    return True


def install_update(tag: str, upgrade: bool = True) -> bool:
    """Install a specific GitHub release tag using pip."""

    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        print("[ERROR] Invalid GitHub release tag.")
        return False

    if not ensure_git():
        return False

    repository_url = f"{GITHUB_INSTALL_URL}@{tag}"

    command = [sys.executable, "-m", "pip", "install"]
    if upgrade:
        command.append("--upgrade")
    command.append(repository_url)

    action_label = "Update" if upgrade else "Downgrade"
    print(f"\n{'Installing IntelACC update' if upgrade else 'Downgrading IntelACC'}...")
    print(f"Target version: {tag}")
    print()

    if not _run_pip_command(command, action_label):
        return False

    if not (os.name == "nt" and Path(sys.argv[0]).stem.lower() == "intelacc"):
        print(f"\nIntelACC {action_label.lower()} installed successfully.")
        print(
            "Restart your terminal or Python process "
            "if IntelACC is currently loaded."
        )

    return True


# ---------------------------------------------------------------------------
# Update manager
# ---------------------------------------------------------------------------

def update_package() -> int:
    """Check for updates and optionally install them."""

    print("\nIntelACC - Update Manager")
    print("=" * 42)

    current_version = __version__

    print(f"Installed version : {current_version}")
    print("Checking GitHub Releases...\n")

    release = get_latest_release()

    if release is None:
        return 1

    tag = release.get("tag_name", "").strip()

    if not tag:
        print("[ERROR] GitHub Release has no version tag.")
        return 1

    latest_version = tag.lstrip("vV")

    print(f"Latest version    : {latest_version}")

    try:
        newer = is_newer_version(
            current_version,
            latest_version,
        )

    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    if not newer:
        print("\nIntelACC is already up to date.")
        return 0

    print("\nA new IntelACC version is available!")

    release_url = release.get("html_url")

    if release_url:
        print(f"Release notes: {release_url}")

    try:
        answer = input(
            f"\nInstall IntelACC {latest_version}? [y/N]: "
        ).strip().lower()

    except (EOFError, KeyboardInterrupt):
        print("\nUpdate cancelled.")
        return 1

    if answer not in ("y", "yes"):
        print("Update skipped.")
        return 0

    success = install_update(tag)

    return 0 if success else 1


def downgrade_package(
    target_version: str | None = None,
    auto_yes: bool = False,
) -> int:
    """Downgrade IntelACC to an earlier GitHub release."""

    print("\nIntelACC - Downgrade Manager")
    print("=" * 42)

    current_version = __version__
    print(f"Installed version : {current_version}")

    tag: str
    if target_version:
        cleaned = target_version.strip()
        if _version_tuple(cleaned) is None:
            print(
                "[ERROR] Unsupported version format. "
                "Expected a version such as 1.0.0 or v1.0.0."
            )
            return 2

        if not is_newer_version(cleaned, current_version):
            print(
                f"[ERROR] Target version {cleaned} is not older than "
                f"installed version {current_version}."
            )
            return 2

        tag = cleaned if cleaned.startswith(("v", "V")) else f"v{cleaned}"
    else:
        print("Fetching older releases from GitHub...\n")
        releases = get_releases()
        if releases is None:
            return 1

        older: list[tuple[str, str]] = []
        for rel in releases:
            rel_tag = str(rel.get("tag_name", "")).strip()
            if not rel_tag or _version_tuple(rel_tag) is None:
                continue
            if is_newer_version(rel_tag, current_version):
                older.append((rel_tag, rel_tag.lstrip("vV")))

        if not older:
            print("No older release found on GitHub.")
            return 0

        print("Available older releases:")
        for idx, (rel_tag, ver) in enumerate(older, start=1):
            print(f"  {idx}. {ver} ({rel_tag})")

        try:
            choice = input(f"\nSelect release to install [1-{len(older)}] (default 1): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDowngrade cancelled.")
            return 1

        selected_idx = 0
        if choice:
            if not choice.isdigit() or not (1 <= int(choice) <= len(older)):
                print("[ERROR] Invalid selection.")
                return 2
            selected_idx = int(choice) - 1

        tag = older[selected_idx][0]

    if not auto_yes:
        try:
            answer = input(
                f"\nDowngrade IntelACC from {current_version} to {tag}? [y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nDowngrade cancelled.")
            return 1

        if answer not in ("y", "yes"):
            print("Downgrade skipped.")
            return 0

    success = install_update(tag, upgrade=False)
    return 0 if success else 1


def uninstall_package(auto_yes: bool = False) -> int:
    """Uninstall IntelACC and its CLI from the active Python environment."""

    print("\nIntelACC - Uninstall")
    print("=" * 42)
    print(f"Installed version : {__version__}")

    if not auto_yes:
        try:
            answer = input(
                "\nUninstall IntelACC and the 'intelacc' CLI? [y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nUninstall cancelled.")
            return 1

        if answer not in ("y", "yes"):
            print("Uninstall skipped.")
            return 0

    command = [sys.executable, "-m", "pip", "uninstall", "-y", "intelacc"]
    print("\nUninstalling IntelACC...")
    if not _run_pip_command(command, "Uninstall"):
        return 1

    if not (os.name == "nt" and Path(sys.argv[0]).stem.lower() == "intelacc"):
        print("\nIntelACC has been uninstalled.")

    return 0


if __name__ == "__main__":
    raise SystemExit(update_package())
