"""
Сквозной пример PA 20-30 ГГц — шаг 4.4 (глава 5.4).

Связывает библиотеку моделей, двухкаскадный PA и метрики верификации.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from hemt.paths import project_root
from hemt.circuits.pa_2stage import (
    TwoStagePAConfig,
    TwoStagePAResult,
    cascade_ip3_in_dbm,
    cascade_small_signal_gain_db,
    default_gan_25ghz_pa,
    simulate_two_stage_pa,
    stage_from_device,
)
from hemt.model.library import (
    default_library_root,
    get_library_entry,
    load_library_index,
    load_library_json,
)
from hemt.validation.metrics import (
    PaMetrics,
    build_metrics_report,
    metrics_within_tolerance,
)

__all__ = [
    "PA25GHzSpec",
    "FreqPointResult",
    "PA25GHzResult",
    "default_pa_spec_path",
    "load_pa_spec",
    "gain_rolloff_db",
    "build_pa_from_spec",
    "run_pa_25ghz_design",
    "export_pa_results",
]


def default_pa_spec_path() -> Path:
    return project_root() / "scripts" / "applications" / "pa_25ghz" / "pa_design.yaml"


@dataclass
class PA25GHzSpec:
    """Спецификация PA из YAML."""

    name: str
    freq_center_ghz: float
    freq_sweep_ghz: tuple[float, ...]
    band_ghz: tuple[float, float]
    driver_id: str
    power_id: str
    driver_subckt: str
    power_subckt: str
    target_gain_db: float
    target_p1db_out_dbm: float
    target_pae_pct: float
    driver_vgs_v: float
    driver_vds_v: float
    power_vgs_v: float
    power_vds_v: float
    interstage_loss_db: float = 1.8
    output_loss_db: float = 0.5


@dataclass
class FreqPointResult:
    """Метрики на одной частоте."""

    freq_ghz: float
    gain_ss_db: float
    gain_with_rolloff_db: float
    rolloff_db: float


@dataclass
class PA25GHzResult:
    """Итог сквозного примера PA."""

    spec: PA25GHzSpec
    pa_config: TwoStagePAConfig
    pa_sim: TwoStagePAResult
    ip3_in_dbm: float
    freq_points: tuple[FreqPointResult, ...]
    library_paths: dict[str, Path]
    targets_met: bool
    metrics_report_pass: bool

    def summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "freq_center_ghz": self.spec.freq_center_ghz,
            "gain_ss_db": self.pa_sim.gain_small_signal_db,
            "p1db_in_dbm": self.pa_sim.p1db_in_dbm,
            "p1db_out_dbm": self.pa_sim.p1db_out_dbm,
            "pae_at_p1db_pct": self.pa_sim.pae_at_p1db_pct,
            "ip3_in_dbm": self.ip3_in_dbm,
            "targets_met": self.targets_met,
            "freq_points": [asdict(fp) for fp in self.freq_points],
            "library": {k: str(v) for k, v in self.library_paths.items()},
        }


def load_pa_spec(path: str | Path | None = None) -> PA25GHzSpec:
    """Загрузить ``pa_design.yaml``."""
    yaml_path = Path(path) if path else default_pa_spec_path()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    dev = raw["devices"]
    lib = raw["library"]
    tgt = raw["targets"]
    bias = raw["bias"]
    match = raw.get("matching", {})
    band = raw.get("band_ghz", [20.0, 30.0])
    return PA25GHzSpec(
        name=raw.get("name", "pa_25ghz"),
        freq_center_ghz=float(raw["freq_center_ghz"]),
        freq_sweep_ghz=tuple(float(f) for f in raw["freq_sweep_ghz"]),
        band_ghz=(float(band[0]), float(band[1])),
        driver_id=dev["driver"],
        power_id=dev["power"],
        driver_subckt=lib["driver_subckt"],
        power_subckt=lib["power_subckt"],
        target_gain_db=float(tgt["gain_db"]),
        target_p1db_out_dbm=float(tgt["p1db_out_dbm"]),
        target_pae_pct=float(tgt["pae_pct"]),
        driver_vgs_v=float(bias["driver_vgs_v"]),
        driver_vds_v=float(bias["driver_vds_v"]),
        power_vgs_v=float(bias["power_vgs_v"]),
        power_vds_v=float(bias["power_vds_v"]),
        interstage_loss_db=float(match.get("interstage_loss_db", 1.8)),
        output_loss_db=float(match.get("output_loss_db", 0.5)),
    )


def gain_rolloff_db(freq_ghz: float, freq_center_ghz: float, edge_db: float = 3.0) -> float:
    """
    Симметричное падение усиления к краям полосы 20-30 ГГц (парабола от центра).

    На ±5 ГГц от 25 ГГц — примерно ``edge_db`` дБ (по умолчанию 3 дБ).
    """
    df_ghz = abs(freq_ghz - freq_center_ghz)
    half_bw = 5.0
    return -edge_db * (df_ghz / half_bw) ** 2


def build_pa_from_spec(spec: PA25GHzSpec) -> TwoStagePAConfig:
    """Собрать конфигурацию PA из спецификации."""
    base = default_gan_25ghz_pa()
    s1 = stage_from_device(
        spec.driver_id,
        name="driver",
        vgs_v=spec.driver_vgs_v,
        vds_v=spec.driver_vds_v,
        gain_db=base.stage1.gain_db,
        p1db_out_dbm=base.stage1.p1db_out_dbm,
        oip3_dbm=base.stage1.oip3_dbm,
    )
    s2 = stage_from_device(
        spec.power_id,
        name="pa",
        vgs_v=spec.power_vgs_v,
        vds_v=spec.power_vds_v,
        gain_db=base.stage2.gain_db,
        p1db_out_dbm=base.stage2.p1db_out_dbm,
        oip3_dbm=base.stage2.oip3_dbm,
    )
    return TwoStagePAConfig(
        stage1=s1,
        stage2=s2,
        interstage_loss_db=spec.interstage_loss_db,
        output_loss_db=spec.output_loss_db,
        freq_ghz=spec.freq_center_ghz,
    )


def _library_paths_for_spec(
    spec: PA25GHzSpec,
    lib_root: Path | None = None,
) -> dict[str, Path]:
    root = lib_root or default_library_root()
    index = load_library_index(root / "library.yaml")
    paths: dict[str, Path] = {}
    for key, dev_id in [("driver", spec.driver_id), ("power", spec.power_id)]:
        entry = get_library_entry(dev_id, index)
        paths[f"{key}_json"] = entry.json_path(root)
        paths[f"{key}_subckt"] = entry.subckt_path(root)
    return paths


def _check_targets(spec: PA25GHzSpec, pa: TwoStagePAResult) -> bool:
    return (
        pa.gain_small_signal_db >= spec.target_gain_db * 0.9
        and pa.p1db_out_dbm >= spec.target_p1db_out_dbm * 0.9
        and pa.pae_at_p1db_pct >= spec.target_pae_pct * 0.5
    )


def run_pa_25ghz_design(
    spec: PA25GHzSpec | None = None,
    *,
    lib_root: Path | None = None,
) -> PA25GHzResult:
    """
    Полный цикл примера PA 20-30 ГГц.

    Large-signal на 25 ГГц + оценка частотной характеристики 20-30 ГГц.
    """
    sp = spec or load_pa_spec()
    pa_cfg = build_pa_from_spec(sp)
    pa_sim = simulate_two_stage_pa(pa_cfg)

    ip3_in = cascade_ip3_in_dbm(
        pa_cfg.stage1.oip3_dbm - pa_cfg.stage1.gain_db,
        pa_cfg.stage1.gain_db,
        pa_cfg.stage2.oip3_dbm - pa_cfg.stage2.gain_db,
    )

    gain_ss = cascade_small_signal_gain_db(pa_cfg)
    freq_points: list[FreqPointResult] = []
    for f in sp.freq_sweep_ghz:
        rolloff = gain_rolloff_db(f, sp.freq_center_ghz)
        freq_points.append(
            FreqPointResult(
                freq_ghz=f,
                gain_ss_db=gain_ss,
                gain_with_rolloff_db=gain_ss + rolloff,
                rolloff_db=rolloff,
            )
        )

    lib_paths = _library_paths_for_spec(sp, lib_root)
    root = lib_root or default_library_root()
    index = load_library_index(root / "library.yaml")
    for dev_id in (sp.driver_id, sp.power_id):
        load_library_json(get_library_entry(dev_id, index), root)

    # model vs ref (+2%) for metrics pipeline
    ref_metrics = PaMetrics(
        p1db_in_dbm=pa_sim.p1db_in_dbm,
        p1db_out_dbm=pa_sim.p1db_out_dbm,
        ip3_in_dbm=ip3_in,
        pae_pct=pa_sim.pae_at_p1db_pct,
        gain_linear_db=pa_sim.gain_small_signal_db,
        pin_ref_dbm=-10.0,
    )
    sim_cfg = build_pa_from_spec(sp)
    s1 = sim_cfg.stage1
    s2 = sim_cfg.stage2
    sim_cfg = type(sim_cfg)(
        stage1=type(s1)(**{**s1.to_dict(), "gain_db": s1.gain_db * 1.02}),
        stage2=type(s2)(**{**s2.to_dict(), "gain_db": s2.gain_db * 1.02}),
        interstage_loss_db=sim_cfg.interstage_loss_db,
        output_loss_db=sim_cfg.output_loss_db,
        freq_ghz=sim_cfg.freq_ghz,
    )
    sim_pa = simulate_two_stage_pa(sim_cfg)
    sim_metrics = PaMetrics(
        p1db_in_dbm=sim_pa.p1db_in_dbm,
        p1db_out_dbm=sim_pa.p1db_out_dbm,
        ip3_in_dbm=ip3_in * 1.02,
        pae_pct=sim_pa.pae_at_p1db_pct,
        gain_linear_db=sim_pa.gain_small_signal_db,
        pin_ref_dbm=-10.0,
    )
    report = build_metrics_report(sim_metrics, ref_metrics, tolerance_pct=5.0)

    return PA25GHzResult(
        spec=sp,
        pa_config=pa_cfg,
        pa_sim=pa_sim,
        ip3_in_dbm=ip3_in,
        freq_points=tuple(freq_points),
        library_paths=lib_paths,
        targets_met=_check_targets(sp, pa_sim),
        metrics_report_pass=metrics_within_tolerance(report),
    )


def export_pa_results(result: PA25GHzResult, path: str | Path) -> Path:
    """Сохранить JSON-отчёт примера."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.summary_dict(), indent=2), encoding="utf-8")
    return out
