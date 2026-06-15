"""
Адаптеры открытых измерений HEMT (интернет / даташиты).

Вариант 1 — S-параметры CGH40010 (Wolfspeed datasheet).
Вариант 2 — I–V Keysight B1505A (Recherche Data Gouv, TLN2/GS65030).
Вариант 3 — Id–Vgs / Id–Vds MVSG-HV nanoHUB (doi:10.4231/D3086365H) или Silvaco fallback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import skrf as rf

from hemt.io.touchstone import network_from_s, save_touchstone

__all__ = [
    "CGH40010_DATASHEET_ROWS",
    "parse_b1505a_iv_csv",
    "load_recherche_iv_vgs",
    "ensure_cgh40010_datasheet_s2p",
    "ensure_silvaco_mvsg_benchmark_csv",
    "ensure_recherche_dataset",
    "download_recherche_zip",
    "default_measurements_root",
    "find_nanohub_mvsg_zip",
    "mvsg_nanohub_available",
]

# Wolfspeed CGH40010F datasheet table: VDS=28 V, IDQ=200 mA (typical package S-params).
CGH40010_DATASHEET_ROWS: tuple[tuple[float, float, float, float, float, float, float, float, float], ...] = (
    (500e6, 0.911, -130.62, 18.41, 105.41, 0.022, 19.44, 0.303, -112.24),
    (600e6, 0.906, -139.65, 15.80, 99.47, 0.023, 14.31, 0.299, -119.83),
    (700e6, 0.902, -146.70, 13.80, 94.50, 0.023, 10.17, 0.298, -125.50),
    (800e6, 0.899, -152.41, 12.22, 90.19, 0.023, 6.77, 0.299, -129.85),
    (900e6, 0.898, -157.17, 10.96, 86.34, 0.024, 3.67, 0.302, -133.28),
    (1.0e9, 0.896, -161.24, 9.92, 82.82, 0.024, 0.99, 0.305, -136.05),
    (1.1e9, 0.896, -164.79, 9.06, 79.56, 0.024, -1.41, 0.309, -138.34),
    (1.2e9, 0.895, -167.95, 8.33, 76.49, 0.024, -3.62, 0.314, -140.30),
    (1.3e9, 0.895, -170.80, 7.70, 73.57, 0.023, -5.66, 0.320, -142.01),
    (1.4e9, 0.895, -173.41, 7.17, 70.78, 0.023, -7.56, 0.326, -143.54),
    (1.5e9, 0.894, -175.82, 6.70, 68.08, 0.023, -9.35, 0.332, -144.94),
    (1.6e9, 0.894, -178.09, 6.28, 65.47, 0.023, -11.05, 0.338, -146.24),
    (1.7e9, 0.894, 179.78, 5.92, 62.92, 0.023, -12.66, 0.345, -147.48),
    (1.8e9, 0.894, 177.75, 5.59, 60.43, 0.023, -14.19, 0.352, -148.68),
    (1.9e9, 0.894, 175.81, 5.30, 57.99, 0.023, -15.65, 0.358, -149.84),
    (2.0e9, 0.894, 173.94, 5.04, 55.59, 0.022, -17.05, 0.365, -150.99),
    (2.5e9, 0.895, 165.30, 4.03, 44.08, 0.021, -23.20, 0.400, -156.69),
    (3.0e9, 0.900, 155.93, 3.39, 33.91, 0.018, -22.52, 0.424, -168.95),
    (3.5e9, 0.898, 146.45, 2.85, 21.17, 0.017, -25.11, 0.454, -175.73),
    (4.0e9, 0.900, 139.94, 2.58, 12.69, 0.017, -25.67, 0.471, 179.30),
    (4.5e9, 0.899, 129.61, 2.29, -0.17, 0.016, -24.85, 0.492, 171.12),
    (5.0e9, 0.896, 122.23, 2.13, -8.94, 0.016, -23.54, 0.503, 165.13),
    (5.5e9, 0.896, 114.36, 1.98, -17.95, 0.017, -22.11, 0.511, 158.66),
    (6.0e9, 0.897, 101.51, 1.86, -32.04, 0.019, -21.04, 0.519, 147.87),
)

# Silvaco Utmost IV opt_ex18 — idvgsat, Vdrain=1 V (public TCAD benchmark for MVSG extraction).
SILVACO_MVSG_IDVGSAT: tuple[tuple[float, float], ...] = (
    (-9.5, 0.0),
    (-8.0, 0.0),
    (-6.5, 0.0),
    (-5.0, 0.0),
    (-3.5, 0.0),
    (-2.5, 1.07e-9),
    (-2.0, 5.19e-4),
    (-1.5, 5.68e-3),
    (-1.0, 2.05e-2),
    (-0.5, 3.29e-2),
    (0.0, 3.86e-2),
    (0.5, 3.99e-2),
    (1.0, 3.99e-2),
)

RECHERCHE_ZIP_URL = "https://entrepot.recherche.data.gouv.fr/api/access/datafile/744699"
NANOHUB_MVSG_ZIP_HINT = "https://nanohub.org/publications/73/supportingdocs/1"
NANOHUB_MVSG_DOI = "10.4231/D3086365H"


def default_measurements_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "measurements"


def _mag_phase_to_complex(mag: float, phase_deg: float) -> complex:
    return mag * np.exp(1j * np.deg2rad(phase_deg))


def network_from_datasheet_rows(
    rows: tuple[tuple[float, float, float, float, float, float, float, float, float], ...],
) -> rf.Network:
    """Touchstone-совместимая сеть из таблицы даташита (MA/deg)."""
    freq = np.array([r[0] for r in rows], dtype=float)
    n = len(freq)
    s = np.zeros((n, 2, 2), dtype=complex)
    for i, row in enumerate(rows):
        _, m11, a11, m21, a21, m12, a12, m22, a22 = row
        s[i, 0, 0] = _mag_phase_to_complex(m11, a11)
        s[i, 1, 0] = _mag_phase_to_complex(m21, a21)
        s[i, 0, 1] = _mag_phase_to_complex(m12, a12)
        s[i, 1, 1] = _mag_phase_to_complex(m22, a22)
    return network_from_s(freq, s, z0=50.0)


def ensure_cgh40010_datasheet_s2p(root: Path | None = None) -> Path:
    """Создать .s2p из таблицы Wolfspeed CGH40010 (если ещё нет)."""
    base = (root or default_measurements_root()) / "variant1_cgh40010"
    base.mkdir(parents=True, exist_ok=True)
    out = base / "cgh40010_datasheet_idq200.s2p"
    if not out.is_file():
        net = network_from_datasheet_rows(CGH40010_DATASHEET_ROWS)
        save_touchstone(net, out)
    return out


def ensure_silvaco_mvsg_benchmark_csv(root: Path | None = None) -> Path:
    """CSV benchmark Id(Vgs) @ Vds=1 V из публичного примера Silvaco MVSG."""
    base = (root or default_measurements_root()) / "variant3_mvsg"
    base.mkdir(parents=True, exist_ok=True)
    out = base / "silvaco_idvgsat_vds1v.csv"
    if not out.is_file():
        df = pd.DataFrame(SILVACO_MVSG_IDVGSAT, columns=["vgs_v", "id_a"])
        df["vds_v"] = 1.0
        df["pulse_width_s"] = 0.0
        df.to_csv(out, index=False)
    return out


def download_recherche_zip(dest: Path) -> Path:
    """Скачать ZIP Recherche Data Gouv (doi:10.57745/IZ6LY2)."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RECHERCHE_ZIP_URL, dest)
    if dest.stat().st_size < 100_000:
        raise RuntimeError(f"Download failed or too small: {dest}")
    return dest


def ensure_recherche_dataset(root: Path | None = None) -> Path:
    """Распаковать датасет Recherche Data Gouv в variant2_recherche/."""
    base = root or default_measurements_root()
    zip_path = base / "recherche_gan_hemt.zip"
    extract_dir = base / "recherche_gan_hemt"
    marker = extract_dir / "Full_HEMT_Characterization_and_Modeling_Process"
    if not marker.is_dir():
        if not zip_path.is_file() or zip_path.stat().st_size < 100_000:
            download_recherche_zip(zip_path)
        import zipfile

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return marker


def parse_b1505a_iv_csv(path: str | Path, *, sweep: str = "vgs") -> pd.DataFrame:
    """
    Keysight B1505A Multi Channel I/V → наш формат IV CSV.

    sweep='vgs': DataValue Igs, Vgs, Ids, Vds
    sweep='vds': DataValue Igs, Vds, Ids, Vgs
    """
    path = Path(path)
    if sweep not in ("vgs", "vds"):
        raise ValueError("sweep must be 'vgs' or 'vds'")
    rows: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("DataValue,"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        if sweep == "vgs":
            vgs, vds, ids = float(parts[2]), float(parts[4]), float(parts[3])
        else:
            vds, vgs, ids = float(parts[2]), float(parts[4]), float(parts[3])
        rows.append(
            {
                "pulse_width_s": 0.0,
                "vgs_v": vgs,
                "vds_v": vds,
                "id_a": ids,
            }
        )
    if not rows:
        raise ValueError(f"No DataValue rows in {path}")
    return pd.DataFrame(rows)


def load_recherche_iv_vgs(
    device: str = "TLN2",
    *,
    vds_v: float | None = None,
    continuous: bool = True,
    root: Path | None = None,
) -> pd.DataFrame:
    """I–Vgs из Recherche Data Gouv для TLN2 или GS65030."""
    data_root = ensure_recherche_dataset(root)
    dev_dir = data_root / "Data" / device
    if not dev_dir.is_dir():
        raise FileNotFoundError(f"Device folder not found: {dev_dir}")
    pattern = "Ids-Vgs continu" if continuous else "Ids-Vgs pulse"
    matches = [p for p in dev_dir.iterdir() if p.suffix.lower() == ".csv" and pattern in p.name]
    if not matches:
        raise FileNotFoundError(f"No Ids-Vgs file for {device} in {dev_dir}")
    df = parse_b1505a_iv_csv(matches[0], sweep="vgs")
    if vds_v is not None:
        sub = df[np.isclose(df["vds_v"], vds_v, rtol=0, atol=0.05)]
        if sub.empty:
            raise ValueError(f"No points at Vds={vds_v} V in {matches[0].name}")
        return sub.sort_values("vgs_v").reset_index(drop=True)
    return df.sort_values(["vds_v", "vgs_v"]).reset_index(drop=True)


def load_recherche_iv_vds(
    device: str = "TLN2",
    *,
    vgs_v: float | None = None,
    continuous: bool = True,
    root: Path | None = None,
) -> pd.DataFrame:
    """I–Vds (выходные характеристики) из Recherche Data Gouv."""
    data_root = ensure_recherche_dataset(root)
    dev_dir = data_root / "Data" / device
    pattern = "Ids-Vds continu" if continuous else "Ids-Vds pulse"
    matches = [p for p in dev_dir.iterdir() if p.suffix.lower() == ".csv" and pattern in p.name]
    if not matches:
        raise FileNotFoundError(f"No Ids-Vds file for {device} in {dev_dir}")
    df = parse_b1505a_iv_csv(matches[0], sweep="vds")
    if vgs_v is not None:
        sub = df[np.isclose(df["vgs_v"], vgs_v, rtol=0, atol=0.01)]
        if sub.empty:
            raise ValueError(f"No points at Vgs={vgs_v} V in {matches[0].name}")
        return sub.sort_values("vds_v").reset_index(drop=True)
    return df.sort_values(["vgs_v", "vds_v"]).reset_index(drop=True)


def find_nanohub_mvsg_zip(root: Path | None = None) -> Path | None:
    """Полный ZIP nanoHUB MVSG-HV (doi:10.4231/D3086365H)."""
    from hemt.io.mvsg_nanohub import find_mvsg_nanohub_bundle

    return find_mvsg_nanohub_bundle(root)


def mvsg_nanohub_available(root: Path | None = None) -> bool:
    from hemt.io.mvsg_nanohub import mvsg_nanohub_available as _avail

    return _avail(root)


def try_load_nanohub_idvg_csv(root: Path | None = None) -> pd.DataFrame | None:
    """Id–Vgs @ Vds=1 V из nanoHUB MVSG-HV (если архив в variant3_mvsg/)."""
    if not mvsg_nanohub_available(root):
        return None
    from hemt.io.mvsg_nanohub import load_mvsg_hv_iv_vgs

    try:
        return load_mvsg_hv_iv_vgs(vds_v=1.0, root=root)
    except (FileNotFoundError, ValueError, OSError):
        return None
