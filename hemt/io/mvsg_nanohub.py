"""
Загрузка измерений MVSG-HV из nanoHUB (doi:10.4231/D3086365H).

Архив: data/measurements/variant3_mvsg/10_4231_D3086365H.zip
Внутри: Experimental Data/measurement_data.zip → xlsx IV, Ciss, Crss.
"""

from __future__ import annotations

import io
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from hemt.io.external_data import default_measurements_root

__all__ = [
    "MVSG_NANOHUB_DOI",
    "ensure_mvsg_nanohub_bundle",
    "find_mvsg_nanohub_bundle",
    "mvsg_nanohub_available",
    "load_mvsg_hv_iv_vgs",
    "load_mvsg_hv_iv_vds",
    "load_mvsg_hv_ciss",
    "load_mvsg_hv_crss",
]

MVSG_NANOHUB_DOI = "10.4231/D3086365H"
_BUNDLE_NAMES = (
    "10_4231_D3086365H.zip",
    "mvsg_hv_experimental.zip",
    "MIT Virtual Source GaN HEMT-High Voltage (MVSG-HV) compact model 1.0.0 Experimental Data.zip",
)
_MEAS_ZIP_SUFFIX = "Experimental Data/measurement_data.zip"
_IV_FILES = {
    -20: "measurement_data/device_measurementdata/IV_T=-20degC.xlsx",
    25: "measurement_data/device_measurementdata/IV_T=25degC.xlsx",
    100: "measurement_data/device_measurementdata/IV_T=100degC.xlsx",
}
_CISS_PATH = "measurement_data/device_measurementdata/Ciss_Vgs.xlsx"
_CRSS_PATH = "measurement_data/device_measurementdata/Crss_Vds.xlsx"


def find_mvsg_nanohub_bundle(root: Path | None = None) -> Path | None:
    """Найти полный ZIP nanoHUB MVSG-HV (≥ 1 MB)."""
    base = (root or default_measurements_root()) / "variant3_mvsg"
    for name in _BUNDLE_NAMES:
        p = base / name
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    downloads = Path.home() / "Downloads" / "10_4231_D3086365H.zip"
    if downloads.is_file() and downloads.stat().st_size > 1_000_000:
        return downloads
    return None


def ensure_mvsg_nanohub_bundle(root: Path | None = None) -> Path:
    """Скопировать ZIP из Downloads в variant3_mvsg при отсутствии."""
    base = (root or default_measurements_root()) / "variant3_mvsg"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / "10_4231_D3086365H.zip"
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    found = find_mvsg_nanohub_bundle(root)
    if found is None:
        raise FileNotFoundError(
            "Положите 10_4231_D3086365H.zip в data/measurements/variant3_mvsg/ "
            "(скачать: https://nanohub.org/publications/73/supportingdocs/1)"
        )
    if found.resolve() != dest.resolve():
        shutil.copy2(found, dest)
    return dest


def mvsg_nanohub_available(root: Path | None = None) -> bool:
    return find_mvsg_nanohub_bundle(root) is not None


def _bundle_prefix(zf: zipfile.ZipFile) -> str:
    for name in zf.namelist():
        if name.endswith(_MEAS_ZIP_SUFFIX):
            return name[: -len(_MEAS_ZIP_SUFFIX)]
    raise FileNotFoundError(f"{_MEAS_ZIP_SUFFIX} not in MVSG bundle")


def _read_meas_bytes(bundle: Path) -> bytes:
    with zipfile.ZipFile(bundle, "r") as outer:
        prefix = _bundle_prefix(outer)
        return outer.read(f"{prefix}{_MEAS_ZIP_SUFFIX}")


def _read_xlsx_from_bundle(bundle: Path, inner_path: str) -> pd.ExcelFile:
    meas = zipfile.ZipFile(io.BytesIO(_read_meas_bytes(bundle)))
    candidates = [n for n in meas.namelist() if n.replace("\\", "/").endswith(inner_path.split("/")[-1])]
    if not candidates:
        candidates = [n for n in meas.namelist() if inner_path in n.replace("\\", "/")]
    if not candidates:
        raise FileNotFoundError(f"{inner_path} not in measurement_data.zip")
    path = sorted(candidates, key=len)[0]
    return pd.ExcelFile(io.BytesIO(meas.read(path)))


def _parse_float_label(text: str, *, kind: str) -> float | None:
    if not isinstance(text, str):
        return None
    if kind == "vds" and "Vds" in text:
        m = re.search(r"([-+]?[\d.]+)", text)
        return float(m.group(1)) if m else None
    if kind == "vgs" and "Vgs" in text:
        m = re.search(r"([-+]?[\d.]+)", text)
        return float(m.group(1)) if m else None
    return None


def _parse_id_vgs_sheet(raw: pd.DataFrame, *, temperature_c: float) -> pd.DataFrame:
    """Pivot Id–Vgs (несколько Vds в одном листе) → long format."""
    rows: list[dict[str, float]] = []
    ncol = raw.shape[1]
    c = 0
    while c < ncol - 1:
        vds_label = raw.iloc[1, c]
        vds = _parse_float_label(str(vds_label), kind="vds") if pd.notna(vds_label) else None
        if vds is None:
            c += 1
            continue
        vgs_col, ids_col = c, c + 1
        for r in range(4, raw.shape[0]):
            vgs_val = raw.iloc[r, vgs_col]
            ids_val = raw.iloc[r, ids_col]
            if pd.isna(vgs_val) or pd.isna(ids_val):
                continue
            try:
                vgs_f = float(vgs_val)
                ids_f = float(ids_val)
            except (TypeError, ValueError):
                continue
            rows.append(
                {
                    "temperature_c": temperature_c,
                    "vgs_v": vgs_f,
                    "vds_v": vds,
                    "id_a": ids_f,
                    "pulse_width_s": 0.0,
                }
            )
        c += 3
    if not rows:
        raise ValueError("No Id–Vgs points parsed from MVSG sheet")
    return pd.DataFrame(rows).sort_values(["vds_v", "vgs_v"]).reset_index(drop=True)


def _parse_id_vds_sheet(raw: pd.DataFrame, *, temperature_c: float, positive_vds: bool) -> pd.DataFrame:
    """Pivot Id–Vds (несколько Vgs) → long format."""
    vgs_by_col: dict[int, float] = {}
    for c in range(1, raw.shape[1]):
        vgs = _parse_float_label(str(raw.iloc[2, c]), kind="vgs")
        if vgs is not None:
            vgs_by_col[c] = vgs
    rows: list[dict[str, float]] = []
    for r in range(4, raw.shape[0]):
        vds_val = raw.iloc[r, 0]
        if pd.isna(vds_val):
            continue
        try:
            vds_f = float(vds_val)
        except (TypeError, ValueError):
            continue
        if positive_vds and vds_f < 0:
            continue
        if not positive_vds and vds_f > 0:
            continue
        for c, vgs in vgs_by_col.items():
            ids_val = raw.iloc[r, c]
            if pd.isna(ids_val):
                continue
            try:
                ids_f = float(ids_val)
            except (TypeError, ValueError):
                continue
            rows.append(
                {
                    "temperature_c": temperature_c,
                    "vgs_v": vgs,
                    "vds_v": vds_f,
                    "id_a": ids_f,
                    "pulse_width_s": 0.0,
                }
            )
    if not rows:
        raise ValueError("No Id–Vds points parsed from MVSG sheet")
    return pd.DataFrame(rows).sort_values(["vgs_v", "vds_v"]).reset_index(drop=True)


def _parse_xy_sheet(raw: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    """Простой лист Vgs/Vds vs C (первая строка — заголовки)."""
    if raw.shape[1] < 2:
        raise ValueError("Expected at least two columns")
    hdr = raw.iloc[0].astype(str).str.lower()
    x_idx = next((i for i, h in enumerate(hdr) if x_col.split()[0].lower() in h), 0)
    y_idx = next((i for i, h in enumerate(hdr) if y_col.split()[0].lower() in h), 1)
    out = pd.DataFrame(
        {
            "x": pd.to_numeric(raw.iloc[1:, x_idx], errors="coerce"),
            "y": pd.to_numeric(raw.iloc[1:, y_idx], errors="coerce"),
        }
    ).dropna()
    return out.reset_index(drop=True)


def load_mvsg_hv_iv_vgs(
    *,
    temperature_c: float = 25.0,
    vds_v: float | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    """Id–Vgs из MVSG-HV experimental (nanoHUB)."""
    bundle = ensure_mvsg_nanohub_bundle(root)
    temp_key = int(round(temperature_c))
    if temp_key not in _IV_FILES:
        raise ValueError(f"Temperature {temperature_c}°C not in MVSG bundle (use -20, 25, 100)")
    xl = _read_xlsx_from_bundle(bundle, _IV_FILES[temp_key])
    sheet = "Id-Vgs curve"
    if sheet not in xl.sheet_names:
        raise FileNotFoundError(f"Sheet {sheet!r} missing in IV xlsx")
    raw = xl.parse(sheet, header=None)
    df = _parse_id_vgs_sheet(raw, temperature_c=float(temp_key))
    if vds_v is not None:
        sub = df[np.isclose(df["vds_v"], vds_v, rtol=0, atol=0.05)]
        if sub.empty:
            raise ValueError(f"No MVSG points at Vds={vds_v} V")
        return sub.sort_values("vgs_v").reset_index(drop=True)
    return df


def load_mvsg_hv_iv_vds(
    *,
    temperature_c: float = 25.0,
    positive_vds: bool = True,
    vgs_v: float | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    """Id–Vds (выходные) из MVSG-HV experimental."""
    bundle = ensure_mvsg_nanohub_bundle(root)
    temp_key = int(round(temperature_c))
    if temp_key not in _IV_FILES:
        raise ValueError(f"Temperature {temperature_c}°C not in MVSG bundle")
    xl = _read_xlsx_from_bundle(bundle, _IV_FILES[temp_key])
    sheet = "Id-Vds curve,Vds>0,large Id" if positive_vds else "Id-Vds curve,Vds<0,large Id"
    if sheet not in xl.sheet_names:
        raise FileNotFoundError(f"Sheet {sheet!r} missing")
    raw = xl.parse(sheet, header=None)
    df = _parse_id_vds_sheet(raw, temperature_c=float(temp_key), positive_vds=positive_vds)
    if vgs_v is not None:
        sub = df[np.isclose(df["vgs_v"], vgs_v, rtol=0, atol=0.05)]
        if sub.empty:
            raise ValueError(f"No MVSG points at Vgs={vgs_v} V")
        return sub.sort_values("vds_v").reset_index(drop=True)
    return df


def load_mvsg_hv_ciss(root: Path | None = None) -> pd.DataFrame:
    bundle = ensure_mvsg_nanohub_bundle(root)
    xl = _read_xlsx_from_bundle(bundle, _CISS_PATH)
    raw = xl.parse(xl.sheet_names[0], header=None)
    xy = _parse_xy_sheet(raw, "Vgs", "Ciss")
    return pd.DataFrame({"vgs_v": xy["x"], "ciss_f": xy["y"]})


def load_mvsg_hv_crss(root: Path | None = None) -> pd.DataFrame:
    bundle = ensure_mvsg_nanohub_bundle(root)
    xl = _read_xlsx_from_bundle(bundle, _CRSS_PATH)
    raw = xl.parse(xl.sheet_names[0], header=None)
    xy = _parse_xy_sheet(raw, "Vds", "Crss")
    return pd.DataFrame({"vds_v": xy["x"], "crss_f": xy["y"]})
