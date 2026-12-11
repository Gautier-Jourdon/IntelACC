
"""
IntelACC - Hardware Acceleration Manager.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("intelacc")
except PackageNotFoundError:
    __version__ = "1.0.0"


def __getattr__(name: str):
    """Load hardware acceleration components only when requested."""

    if name == "IntelAccelerator":
        from .accelerator import IntelAccelerator
        return IntelAccelerator

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


__all__ = [
    "__version__",
    "IntelAccelerator",
]
