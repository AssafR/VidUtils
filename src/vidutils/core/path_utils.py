"""Path formatting helpers shared by desktop tools."""

import os
from os import PathLike
from pathlib import Path


def publish_file(staged: Path, output: Path, *, overwrite: bool = False) -> None:
    """Publish closed media on the same filesystem, protecting concurrent writers."""
    if overwrite:
        staged.replace(output)
    elif os.name == "nt":
        staged.rename(output)
    else:
        os.link(staged, output)


def native_path_text(path: str | PathLike[str]) -> str:
    """Render a path with native separators without resolving it on disk."""
    return str(Path(path)) if path else ""


def project_data_root() -> Path:
    """Use the checkout for editable installs and the working directory otherwise."""
    package = Path(__file__).resolve().parents[1]
    if package.parent.name == "src":
        checkout = package.parent.parent
        if (checkout / "pyproject.toml").is_file():
            return checkout
    return Path.cwd()
