from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_project_directories(base_dir: str | Path) -> None:
    """Create the standard project folders used by the pipeline."""
    root = Path(base_dir)
    required_directories = [
        root / "data" / "raw",
        root / "notebooks",
        root / "outputs",
        root / "outputs" / "figures",
        root / "outputs" / "samples",
        root / "presentation_content",
        root / "reports",
        root / "src",
    ]

    for directory in required_directories:
        ensure_directory(directory)


def stringify_list(values: Iterable[str], separator: str = " | ") -> str:
    """Convert a list-like collection to a readable string for CSV output."""
    return separator.join(str(value) for value in values)


def save_json(data: Any, output_path: str | Path) -> None:
    """Save a Python object as nicely formatted JSON."""
    path = Path(output_path)
    ensure_directory(path.parent)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def safe_mean(values: Iterable[float]) -> float:
    """Return the mean of an iterable while handling empty inputs safely."""
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))
