"""Path helpers.

Why this exists:
Hard-coded paths such as ``C:\\Users\\...`` break when the project moves to another
computer. These helpers always start from the repository root.
"""

from pathlib import Path


def project_root() -> Path:
    """Return the repository root regardless of the current working directory."""
    return Path(__file__).resolve().parents[3]


def resolve_from_root(path: str | Path) -> Path:
    """Return an absolute path, interpreting relative paths from the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root() / candidate


def ensure_directory(path: str | Path) -> Path:
    """Create a directory when it does not exist and return its absolute path."""
    resolved = resolve_from_root(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
