
"""
IntelACC update manager.

Checks GitHub Releases and installs newer versions
through the active Python environment.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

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

def get_latest_release() -> dict | None:
    """Retrieve the latest stable GitHub Release."""

    request = Request(
        GITHUB_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "IntelACC-Updater",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )

    try:
        with urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

        if data.get("draft") or data.get("prerelease"):
            print("[ERROR] Invalid stable release response.")
            return None

        return data

    except HTTPError as exc:
        print(f"[ERROR] GitHub API returned HTTP {exc.code}.")

    except URLError as exc:
        print(f"[ERROR] Unable to reach GitHub: {exc.reason}")

    except (TimeoutError, OSError) as exc:
        print(f"[ERROR] Network error: {exc}")

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"[ERROR] Invalid GitHub API response: {exc}")

    return None


# ---------------------------------------------------------------------------
# Update installation
# ---------------------------------------------------------------------------

def install_update(tag: str) -> bool:
    """Install a specific GitHub release tag using pip."""

    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        print("[ERROR] Invalid GitHub release tag.")
        return False

    if not ensure_git():
        return False

    repository_url = f"{GITHUB_INSTALL_URL}@{tag}"

    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        repository_url,
    ]

    print("\nInstalling IntelACC update...")
    print(f"Target version: {tag}")
    print()

    try:
        result = subprocess.run(command, check=False)

    except KeyboardInterrupt:
        print("\nUpdate interrupted.")
        return False

    except OSError as exc:
        print(f"[ERROR] Unable to launch pip: {exc}")
        return False

    if result.returncode != 0:
        print("\n[ERROR] IntelACC update failed.")
        return False

    print("\nIntelACC update installed successfully.")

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


if __name__ == "__main__":
    raise SystemExit(update_package())
