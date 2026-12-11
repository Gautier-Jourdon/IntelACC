
"""
IntelACC command-line interface.

Central entry point for hardware diagnostics,
dependency management and package updates.
"""

from __future__ import annotations

import argparse
import sys

from intelacc import __version__
from intelacc.deps import main as deps_main

from .diagnostic import run_diagnostics
from .updater import downgrade_package, uninstall_package, update_package


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def create_parser() -> argparse.ArgumentParser:
    """Create the main IntelACC argument parser."""

    parser = argparse.ArgumentParser(
        prog="intelacc",
        description=(
            "IntelACC - Hardware Acceleration Manager\n"
            "Hardware diagnostics and dependency management."
        ),
        epilog=(
            "Examples:\n"
            "  intelacc --version\n"
            "  intelacc --check cpu\n"
            "  intelacc --check gpu\n"
            "  intelacc --deps\n"
            "  intelacc --deps --optional\n"
            "  intelacc --update\n"
            "  intelacc --downgrade [VERSION]\n"
            "  intelacc --uninstall"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=f"IntelACC v{__version__}",
        help="Display the installed IntelACC version.",
    )

    parser.add_argument(
        "--check",
        choices=["cpu", "gpu"],
        metavar="TARGET",
        help="Run hardware diagnostics (cpu or gpu).",
    )

    parser.add_argument(
        "--deps",
        action="store_true",
        help="Check and manage IntelACC dependencies.",
    )

    parser.add_argument(
        "--update",
        "--upgrade",
        dest="update",
        action="store_true",
        help="Check for and install a newer IntelACC version.",
    )

    parser.add_argument(
        "--downgrade",
        nargs="?",
        const="",
        default=None,
        metavar="VERSION",
        help="Downgrade IntelACC to an earlier release (optionally specify VERSION).",
    )

    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Uninstall IntelACC and the 'intelacc' CLI.",
    )

    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Confirm prompts automatically (for --downgrade or --uninstall).",
    )

    return parser


# ---------------------------------------------------------------------------
# Command dispatcher
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Main IntelACC CLI entry point."""

    arguments = list(sys.argv[1:] if argv is None else argv)

    # Dependency management is delegated to deps.py.
    # This preserves its own arguments:
    # --deps --check
    # --deps --optional
    # --deps -y

    if "--deps" in arguments:
        arguments.remove("--deps")
        return deps_main(arguments)

    parser = create_parser()
    args = parser.parse_args(arguments)

    # Hardware diagnostics
    if args.check:
        return run_diagnostics(args.check)

    # Package update
    if args.update:
        return update_package()

    # Package downgrade
    if args.downgrade is not None:
        return downgrade_package(
            target_version=args.downgrade or None,
            auto_yes=args.yes,
        )

    # Package uninstall
    if args.uninstall:
        return uninstall_package(auto_yes=args.yes)

    # No command supplied
    if not arguments:
        parser.print_help()
        return 0

    return 0


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    raise SystemExit(main())
