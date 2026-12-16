"""Path formatting helpers shared by desktop tools."""

from os import PathLike
from pathlib import Path


def native_path_text(path: str | PathLike[str]) -> str:
    """Render a path with native separators without resolving it on disk."""
    return str(Path(path)) if path else ""
