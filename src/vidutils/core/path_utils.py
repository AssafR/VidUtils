"""Path formatting helpers shared by desktop tools."""

from os import PathLike
from pathlib import Path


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
