"""Пути проекта (корень репозитория)."""

from __future__ import annotations

from pathlib import Path

__all__ = ["project_root", "data_dir", "reports_dir", "scripts_dir"]


def project_root() -> Path:
    """Корень HEMT (где лежит pyproject.toml)."""
    here = Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("pyproject.toml not found above hemt package")


def data_dir() -> Path:
    return project_root() / "data"


def reports_dir() -> Path:
    return project_root() / "reports"


def scripts_dir() -> Path:
    return project_root() / "scripts"
