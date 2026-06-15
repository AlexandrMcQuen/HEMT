"""
Управление библиотекой компактных моделей — глава 5, шаг 4.2.

Каталог ``models/library/``: JSON-параметры + SPICE ``.subckt`` по технологиям.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from hemt import __version__
from hemt.model.netlist import HEMTCompactModel, write_subckt
from hemt.model.validate_dc import export_library_params
from hemt.pipeline.extract_all import (
    ExtractionPipelineConfig,
    ExtractionResult,
    extract_all,
    extraction_to_compact_model,
)
from hemt.validation.devices import (
    DeviceEntry,
    ensure_device_synthetic_data,
    get_device,
    list_device_ids,
    load_device_catalog,
)

__all__ = [
    "LibraryEntry",
    "LibraryIndex",
    "default_library_root",
    "technology_folder",
    "load_library_index",
    "list_library_entries",
    "get_library_entry",
    "resolve_library_path",
    "publish_model",
    "publish_device",
    "build_library",
    "load_library_json",
    "load_library_model_paths",
]


_TECHNOLOGY_MAP = {
    "gan_on_sic": "gan",
    "gaas_phemt": "gaas",
    "inp_hemt": "inp",
}


@dataclass(frozen=True)
class LibraryEntry:
    """Одна запись в библиотеке моделей."""

    id: str
    kit: str
    technology: str
    device_id: str
    json_relpath: str
    subckt_relpath: str
    description: str = ""

    def json_path(self, root: Path | None = None) -> Path:
        return resolve_library_path(self.json_relpath, root)

    def subckt_path(self, root: Path | None = None) -> Path:
        return resolve_library_path(self.subckt_relpath, root)


@dataclass
class LibraryIndex:
    """Индекс ``library.yaml``."""

    version: str
    technologies: dict[str, str]
    entries: tuple[LibraryEntry, ...]
    yaml_path: Path

    def get(self, entry_id: str) -> LibraryEntry:
        for entry in self.entries:
            if entry.id == entry_id:
                return entry
        raise KeyError(f"library entry not found: {entry_id}")

    def ids(self) -> list[str]:
        return [e.id for e in self.entries]


def default_library_root() -> Path:
    """Корень ``models/library``."""
    return Path(__file__).resolve().parents[2] / "models" / "library"


def technology_folder(device_technology: str) -> str:
    """Имя подкаталога библиотеки по технологии прибора."""
    return _TECHNOLOGY_MAP.get(device_technology, device_technology.split("_")[0])


def resolve_library_path(relpath: str, root: Path | None = None) -> Path:
    """Абсолютный путь относительно корня библиотеки."""
    base = root or default_library_root()
    return base / relpath


def load_library_index(path: str | Path | None = None) -> LibraryIndex:
    """Загрузить ``library.yaml``."""
    yaml_path = Path(path) if path else default_library_root() / "library.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    entries: list[LibraryEntry] = []
    for item in raw.get("entries", []):
        entries.append(
            LibraryEntry(
                id=item["id"],
                kit=item["kit"],
                technology=item["technology"],
                device_id=item.get("device_id", item["id"]),
                json_relpath=item["json"],
                subckt_relpath=item["subckt"],
                description=item.get("description", ""),
            )
        )
    return LibraryIndex(
        version=str(raw.get("version", "0.1.0")),
        technologies=dict(raw.get("technologies", {})),
        entries=tuple(entries),
        yaml_path=yaml_path,
    )


def list_library_entries(
    *,
    technology: str | None = None,
    index: LibraryIndex | None = None,
) -> list[LibraryEntry]:
    """Список записей библиотеки, опционально по технологии."""
    cat = index or load_library_index()
    if technology is None:
        return list(cat.entries)
    return [e for e in cat.entries if e.technology == technology]


def get_library_entry(entry_id: str, index: LibraryIndex | None = None) -> LibraryEntry:
    """Получить запись по id."""
    cat = index or load_library_index()
    return cat.get(entry_id)


def load_library_json(entry: LibraryEntry, root: Path | None = None) -> dict[str, Any]:
    """Загрузить JSON-параметры записи."""
    path = entry.json_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"library json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_library_model_paths(
    entry: LibraryEntry,
    root: Path | None = None,
) -> dict[str, Path]:
    """Пути к JSON и subckt для записи."""
    return {
        "json": entry.json_path(root),
        "subckt": entry.subckt_path(root),
    }


def _enrich_library_json(
    json_path: Path,
    *,
    device: DeviceEntry,
    result: ExtractionResult,
) -> None:
    """Добавить метаданные библиотеки в JSON."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["library"] = {
        "device_id": device.id,
        "kit": device.kit,
        "technology": device.technology,
        "toolkit_version": __version__,
        "published_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_stages": [s.value for s in result.stages_completed],
        "source": result.source,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def publish_model(
    model: HEMTCompactModel,
    entry: LibraryEntry,
    *,
    library_root: Path | None = None,
    result: ExtractionResult | None = None,
    device: DeviceEntry | None = None,
) -> dict[str, Path]:
    """
    Записать модель в библиотеку (JSON + subckt).

    Returns:
        Словарь путей json, subckt.
    """
    root = library_root or default_library_root()
    json_path = entry.json_path(root)
    subckt_path = entry.subckt_path(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    subckt_path.parent.mkdir(parents=True, exist_ok=True)

    export_library_params(model, json_path)
    write_subckt(subckt_path, model)

    if result is not None and device is not None:
        _enrich_library_json(json_path, device=device, result=result)

    return {"json": json_path, "subckt": subckt_path}


def publish_device(
    device_id: str,
    *,
    data_root: Path | None = None,
    library_root: Path | None = None,
    ensure_data: bool = True,
) -> dict[str, Path]:
    """
    Экстракция + публикация прибора в библиотеку.

    Args:
        device_id: ID из ``devices.yaml``.
        data_root: Корень synthetic-данных.
        library_root: Корень ``models/library``.
        ensure_data: Сгенерировать недостающие synthetic-файлы.

    Returns:
        Пути json и subckt.
    """
    catalog = load_device_catalog()
    device = get_device(device_id, catalog)
    lib_root = library_root or default_library_root()
    synth_root = data_root or (Path(__file__).resolve().parents[2] / "data" / "synthetic")

    if ensure_data:
        ensure_device_synthetic_data(device, synthetic_root=synth_root, catalog=catalog)

    index = load_library_index(lib_root / "library.yaml")
    try:
        entry = index.get(device_id)
    except KeyError:
        tech = technology_folder(device.technology)
        entry = LibraryEntry(
            id=device.id,
            kit=device.kit,
            technology=tech,
            device_id=device.id,
            json_relpath=f"{tech}/{device.kit}_hemt.json",
            subckt_relpath=f"{tech}/{device.kit}_hemt.subckt",
            description=device.description,
        )

    result = extract_all(device.kit, data_root=synth_root, config=ExtractionPipelineConfig(kit=device.kit))
    model = extraction_to_compact_model(result)
    return publish_model(
        model,
        entry,
        library_root=lib_root,
        result=result,
        device=device,
    )


def build_library(
    device_ids: list[str] | None = None,
    *,
    data_root: Path | None = None,
    library_root: Path | None = None,
) -> list[dict[str, Path]]:
    """
    Собрать все (или выбранные) модели в ``models/library/``.

    Returns:
        Список словарей путей по каждому прибору.
    """
    ids = device_ids or list_device_ids(load_device_catalog())
    written: list[dict[str, Path]] = []
    for device_id in ids:
        written.append(
            publish_device(
                device_id,
                data_root=data_root,
                library_root=library_root,
                ensure_data=True,
            )
        )
    return written


def entry_summary(entry: LibraryEntry, root: Path | None = None) -> dict[str, Any]:
    """Краткая сводка записи для CLI / таблиц."""
    paths = load_library_model_paths(entry, root)
    return {
        "id": entry.id,
        "kit": entry.kit,
        "technology": entry.technology,
        "description": entry.description,
        "json": str(paths["json"]),
        "subckt": str(paths["subckt"]),
        "json_exists": paths["json"].is_file(),
        "subckt_exists": paths["subckt"].is_file(),
    }


def entries_table_rows(index: LibraryIndex | None = None) -> list[dict[str, Any]]:
    """Строки таблицы для всех записей индекса."""
    cat = index or load_library_index()
    return [entry_summary(e) for e in cat.entries]
