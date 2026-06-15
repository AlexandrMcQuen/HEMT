"""
Сквозной pipeline экстракции главы 2 на синтетических данных.

Шаг 1.7 — демонстрация и сводная таблица параметров.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hemt.extraction.capacitance import (
    caps_from_charge_derivatives,
    extract_capacitances_from_cold,
    harmonic_cap_extraction,
    LinearChargeModel,
)
from hemt.extraction.deembedding import cold_fet_deembed
from hemt.extraction.parasitic_rlc import extract_parasitic_from_networks
from hemt.extraction.test_structures import load_structure_config
from hemt.extraction.thermal import extract_thermal_combined
from hemt.extraction.traps import TrapParams, fit_trap_params
from hemt.io.synthetic_harmonic import synthesize_linear_harmonic_tones
from hemt.io.synthetic_iv import PulsedIVSyntheticConfig, build_synthetic_pulsed_iv
from hemt.io.synthetic_sparams import IntrinsicColdFET, PadParasitics, build_synthetic_deembed_set
from hemt.io.synthetic_thermal import (
    ThermalParams,
    build_synthetic_pulsed_iv_thermal,
    build_synthetic_thermal_transient,
)
from hemt.io.touchstone import load_touchstone, save_touchstone

__all__ = ["Chapter2PipelineResult", "run_synthetic_chapter2_pipeline"]


@dataclass
class Chapter2PipelineResult:
    """Сводный результат pipeline главы 2."""

    structure_name: str
    parasitic: dict[str, float]
    capacitance_y: dict[str, float]
    capacitance_hb: dict[str, float]
    trap: dict[str, float]
    thermal: dict[str, float]
    figures_dir: Path | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Таблица параметров для ноутбука / диссертации."""
        rows: list[dict[str, Any]] = []
        for group, data in [
            ("parasitic", self.parasitic),
            ("capacitance_y", self.capacitance_y),
            ("capacitance_hb", self.capacitance_hb),
            ("trap", self.trap),
            ("thermal", self.thermal),
        ]:
            for key, val in data.items():
                rows.append({"group": group, "parameter": key, "value": val})
        return pd.DataFrame(rows)


def run_synthetic_chapter2_pipeline(
    root: str | Path | None = None,
    *,
    ensure_touchstone: bool = True,
) -> Chapter2PipelineResult:
    """
    Выполнить шаги 1.1–1.6 на синтетике GaN 4×25 µm.

    Args:
        root: Корень проекта HEMT.
        ensure_touchstone: Сохранить .s2p если отсутствуют.

    Returns:
        Chapter2PipelineResult со всеми извлечёнными параметрами.
    """
    project = Path(root) if root else Path(__file__).resolve().parents[2]
    structures_dir = project / "data" / "synthetic" / "structures"
    s_dir = project / "data" / "synthetic" / "s_params"

    pad = PadParasitics()
    intrinsic = IntrinsicColdFET(cgs_f=230e-15, cgd_f=78e-15, cds_f=42e-15)
    synth = build_synthetic_deembed_set(pad=pad, intrinsic=intrinsic)

    if ensure_touchstone:
        s_dir.mkdir(parents=True, exist_ok=True)
        for name, net in [
            ("gan_4x25_open", synth.open_net),
            ("gan_4x25_short", synth.short_net),
            ("gan_4x25_cold_fet", synth.cold_fet_net),
        ]:
            path = s_dir / f"{name}.s2p"
            if not path.is_file():
                save_touchstone(net, path)

    cold_cfg = load_structure_config(structures_dir / "gan_4x25_cold_fet.yaml")
    cold_net = load_touchstone(s_dir / "gan_4x25_cold_fet.s2p")
    open_net = load_touchstone(s_dir / "gan_4x25_open.s2p")
    short_net = load_touchstone(s_dir / "gan_4x25_short.s2p")

    # 1.2 деэмбеддинг
    deembed = cold_fet_deembed(cold_net, cold_cfg, s_dir)

    # 1.3 паразиты
    para = extract_parasitic_from_networks(open_net, short_net, cold_net)
    pe = para.elements

    # 1.4 ёмкости
    caps_y = extract_capacitances_from_cold(deembed.intrinsic, vgs_v=-3.3, vds_v=0.0)
    model = LinearChargeModel(
        cgs_f=intrinsic.cgs_f, cgd_f=intrinsic.cgd_f, cds_f=intrinsic.cds_f
    )
    caps_q = caps_from_charge_derivatives(
        model.qgs, model.qgd, model.qds, vgs_v=-3.3, vds_v=0.0
    )
    tones = synthesize_linear_harmonic_tones(
        model,
        freqs_hz=(2e9, 15e9),
        vgs_ac=(0.05 + 0j, 0.04 + 0.03j),
        vds_ac=(0.01 + 0j, 0.02 - 0.01j),
    )
    caps_hb = harmonic_cap_extraction(tones, vgs_v=-3.3, vds_v=0.0)

    # 1.5 ловушки
    trap_true = TrapParams(ec_ev=0.32, nt_m3=7e21, sigma_m2=1.2e-20)

    pulse_t = np.logspace(-7, -4.3, 25)
    trap_df = build_synthetic_pulsed_iv(
        pulse_t,
        PulsedIVSyntheticConfig(trap=trap_true, gm_max_s=0.26, gm_min_s=0.17),
    )
    trap_res = fit_trap_params(
        trap_df, sigma_m2=trap_true.sigma_m2, nt_m3=trap_true.nt_m3
    )

    # 1.6 тепло
    thermal_true = ThermalParams(rth_k_per_w=8.5, cth_j_per_k=2.0e-7)

    t_ir = np.linspace(0, 5 * thermal_true.tau_s, 30)
    ir_df = build_synthetic_thermal_transient(thermal_true, 0.8, t_ir)
    pulsed_th = build_synthetic_pulsed_iv_thermal(
        thermal_true, np.logspace(-6, -3, 20), vds_v=4.0, id_isothermal_a=0.2
    )
    thermal_res = extract_thermal_combined(pulsed_iv=pulsed_th, ir_data=ir_df)

    return Chapter2PipelineResult(
        structure_name=cold_cfg.name,
        parasitic={
            "rg_ohm": pe.rg_ohm,
            "rd_ohm": pe.rd_ohm,
            "cpg_fF": pe.cpg_f * 1e15,
            "cpd_fF": pe.cpd_f * 1e15,
            "lg_ext_pH": pe.lg_ext_h * 1e12,
            "lg_int_pH": pe.lg_int_h * 1e12,
        },
        capacitance_y={
            "cgs_fF": caps_y.cgs_f * 1e15,
            "cgd_fF": caps_y.cgd_f * 1e15,
            "cds_fF": caps_y.cds_f * 1e15,
        },
        capacitance_hb={
            "cgs_fF": caps_hb.cgs_f * 1e15,
            "cgd_fF": caps_hb.cgd_f * 1e15,
            "cds_fF": caps_hb.cds_f * 1e15,
        },
        trap={
            "ec_ev": trap_res.params.ec_ev,
            "tau_us": trap_res.tau_s * 1e6,
            "nt_m3": trap_res.params.nt_m3,
        },
        thermal={
            "rth_K_per_W": thermal_res.params.rth_k_per_w,
            "cth_uJ_per_K": thermal_res.params.cth_j_per_k * 1e6,
            "tau_us": thermal_res.params.tau_s * 1e6,
        },
    )
