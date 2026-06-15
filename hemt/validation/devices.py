"""
Каталог тестовых HEMT для верификации — глава 4, шаг 3.3.

Загрузка ``devices.yaml``, пути к данным, генерация синтетики для новых периферий.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import pandas as pd

from hemt.extraction.test_structures import (
    GateGeometry,
    SubstrateParams,
    Technology,
    create_deembedding_kit,
    total_gate_width_um,
    write_deembedding_kit,
)
from hemt.io.synthetic_sparams import IntrinsicColdFET, PadParasitics, build_synthetic_deembed_set
from hemt.io.touchstone import save_touchstone

__all__ = [
    "DeviceEntry",
    "DeviceCatalog",
    "load_device_catalog",
    "get_device",
    "list_device_ids",
    "device_structures_dir",
    "device_synthetic_paths",
    "ensure_device_structures",
    "ensure_device_synthetic_data",
    "width_scale_factor",
]


@dataclass(frozen=True)
class DeviceEntry:
    """Описание одного HEMT в каталоге верификации."""

    id: str
    kit: str
    technology: str
    description: str
    geometry: GateGeometry
    total_width_um: float
    vth_v: float
    cold_fet_yaml: str
    dut_yaml: str
    structures_dir: str
    data_status: str
    scale_from: str | None = None

    @property
    def width_mm(self) -> float:
        return self.total_width_um * 1e-3


@dataclass
class DeviceCatalog:
    """Каталог приборов."""

    devices: tuple[DeviceEntry, ...]
    yaml_path: Path

    def get(self, device_id: str) -> DeviceEntry:
        for d in self.devices:
            if d.id == device_id:
                return d
        raise KeyError(f"device not found: {device_id}")

    def ids(self) -> list[str]:
        return [d.id for d in self.devices]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_yaml_path() -> Path:
    return Path(__file__).resolve().parent / "devices.yaml"


def _parse_geometry(raw: dict[str, Any]) -> GateGeometry:
    return GateGeometry(
        nf=int(raw["nf"]),
        wf_um=float(raw["wf_um"]),
        lg_um=float(raw["lg_um"]),
    )


def load_device_catalog(path: str | Path | None = None) -> DeviceCatalog:
    """Загрузить каталог из ``devices.yaml``."""
    yaml_path = Path(path) if path else _default_yaml_path()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    devices: list[DeviceEntry] = []
    for item in raw.get("devices", []):
        geom = _parse_geometry(item["geometry"])
        tw = float(item.get("total_width_um", total_gate_width_um(geom)))
        devices.append(
            DeviceEntry(
                id=item["id"],
                kit=item["kit"],
                technology=item["technology"],
                description=item.get("description", ""),
                geometry=geom,
                total_width_um=tw,
                vth_v=float(item["vth_v"]),
                cold_fet_yaml=item["cold_fet_yaml"],
                dut_yaml=item["dut_yaml"],
                structures_dir=item.get("structures_dir", "structures"),
                data_status=item.get("data_status", "unknown"),
                scale_from=item.get("scale_from"),
            )
        )
    return DeviceCatalog(devices=tuple(devices), yaml_path=yaml_path)


def get_device(device_id: str, catalog: DeviceCatalog | None = None) -> DeviceEntry:
    """Получить прибор по id."""
    cat = catalog or load_device_catalog()
    return cat.get(device_id)


def list_device_ids(catalog: DeviceCatalog | None = None) -> list[str]:
    cat = catalog or load_device_catalog()
    return cat.ids()


def device_structures_dir(
    device: DeviceEntry,
    *,
    synthetic_root: Path | None = None,
) -> Path:
    root = synthetic_root or (_project_root() / "data" / "synthetic")
    return root / device.structures_dir


def device_synthetic_paths(
    device: DeviceEntry,
    *,
    synthetic_root: Path | None = None,
) -> dict[str, Path]:
    """Пути к файлам synthetic для kit."""
    root = synthetic_root or (_project_root() / "data" / "synthetic")
    return {
        "open": root / "s_params" / f"{device.kit}_open.s2p",
        "short": root / "s_params" / f"{device.kit}_short.s2p",
        "cold_fet": root / "s_params" / f"{device.kit}_cold_fet.s2p",
        "pulsed_iv": root / "iv" / f"{device.kit}_pulsed_iv.csv",
        "ir_transient": root / "thermal" / f"{device.kit}_ir_transient.csv",
        "pulsed_thermal": root / "thermal" / f"{device.kit}_pulsed_thermal.csv",
        "cold_fet_yaml": device_structures_dir(device, synthetic_root=synthetic_root)
        / device.cold_fet_yaml,
        "dut_yaml": device_structures_dir(device, synthetic_root=synthetic_root)
        / device.dut_yaml,
    }


def width_scale_factor(device: DeviceEntry, reference: DeviceEntry) -> float:
    """Масштаб ширины затвора device / reference."""
    return device.total_width_um / reference.total_width_um


def ensure_device_structures(
    device: DeviceEntry,
    *,
    synthetic_root: Path | None = None,
) -> list[Path]:
    """Создать YAML структур deembedding kit, если отсутствуют."""
    st_dir = device_structures_dir(device, synthetic_root=synthetic_root)
    cold_path = st_dir / device.cold_fet_yaml
    if cold_path.is_file():
        return [cold_path]

    substrate = SubstrateParams(name="SiC", thickness_um=100.0, epsilon_r=9.7)
    tech = Technology(device.technology)
    kit = create_deembedding_kit(
        device.kit,
        tech,
        device.geometry,
        substrate,
        device.vth_v,
    )
    return write_deembedding_kit(st_dir, kit)


def _scale_csv_columns(
    src: Path,
    dst: Path,
    scale: float,
    columns: tuple[str, ...],
) -> Path:
    """Масштабировать числовые столбцы CSV и записать в dst."""
    df = pd.read_csv(src)
    for col in columns:
        if col in df.columns:
            df[col] = df[col] * scale
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    return dst


def _ensure_scaled_measurements(
    device: DeviceEntry,
    ref: DeviceEntry,
    scale: float,
    paths: dict[str, Path],
    root: Path,
) -> dict[str, Path]:
    """Сгенерировать IV / thermal CSV масштабированием от эталона."""
    ref_paths = device_synthetic_paths(ref, synthetic_root=root)
    written: dict[str, Path] = {}

    iv = paths["pulsed_iv"]
    if not iv.is_file() and ref_paths["pulsed_iv"].is_file():
        written["pulsed_iv"] = _scale_csv_columns(
            ref_paths["pulsed_iv"], iv, scale, ("id_a",)
        )

    ir = paths["ir_transient"]
    if not ir.is_file() and ref_paths["ir_transient"].is_file():
        written["ir_transient"] = _scale_csv_columns(
            ref_paths["ir_transient"], ir, scale, ("power_w",)
        )

    pth = paths["pulsed_thermal"]
    if not pth.is_file() and ref_paths["pulsed_thermal"].is_file():
        written["pulsed_thermal"] = _scale_csv_columns(
            ref_paths["pulsed_thermal"],
            pth,
            scale,
            ("id_a", "id_isothermal_a"),
        )

    return written


def ensure_device_synthetic_data(
    device: DeviceEntry,
    *,
    synthetic_root: Path | None = None,
    catalog: DeviceCatalog | None = None,
) -> dict[str, Path]:
    """
    Сгенерировать недостающие synthetic-файлы (S-params, IV, thermal).

    Масштабирование от ``scale_from`` (по умолчанию gan_4x25).

    Returns:
        Словарь созданных/существующих путей.
    """
    root = synthetic_root or (_project_root() / "data" / "synthetic")
    paths = device_synthetic_paths(device, synthetic_root=root)
    ensure_device_structures(device, synthetic_root=root)

    cat = catalog or load_device_catalog()
    ref_id = device.scale_from or "gan_4x25"
    ref = cat.get(ref_id)
    scale = width_scale_factor(device, ref)

    written: dict[str, Path] = {}
    written.update(_ensure_scaled_measurements(device, ref, scale, paths, root))

    s_dir = root / "s_params"
    cold_s2p = paths["cold_fet"]
    if not cold_s2p.is_file():
        pad = PadParasitics(
            cpg_f=80e-15 * scale,
            cpd_f=60e-15 * scale,
            cpgd_f=5e-15 * scale,
            rg_ohm=1.5 / scale,
            rd_ohm=1.2 / scale,
            lg_h=45e-12,
            ld_h=35e-12,
        )
        intrinsic = IntrinsicColdFET(
            cgs_f=230e-15 * scale,
            cgd_f=78e-15 * scale,
            cds_f=42e-15 * scale,
        )
        synth = build_synthetic_deembed_set(pad=pad, intrinsic=intrinsic)
        s_dir.mkdir(parents=True, exist_ok=True)
        for key, net in [
            ("open", synth.open_net),
            ("short", synth.short_net),
            ("cold_fet", synth.cold_fet_net),
        ]:
            out = s_dir / f"{device.kit}_{key}.s2p"
            if not out.is_file():
                save_touchstone(net, out)
            written[key] = out
    else:
        for key in ("open", "short", "cold_fet"):
            written[key] = paths[key]

    for key in ("pulsed_iv", "ir_transient", "pulsed_thermal"):
        if key not in written and paths[key].is_file():
            written[key] = paths[key]

    return written
