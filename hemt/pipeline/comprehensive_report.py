"""
Максимально подробный отчёт: все доступные данные vs модель.

Секции:
    01 — синтетика gan_4x25: экстракция, DC (Vgs и Vds), S-params, ловушки, тепло
    02–05 — открытые данные (S-params, IV Vgs/Vds, MVSG)
    06 — PA 25 ГГц (Pin–Pout, метрики)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skrf as rf

from hemt.io.external_data import (
    default_measurements_root,
    load_recherche_iv_vds,
    load_recherche_iv_vgs,
)
from hemt.paths import project_root
from hemt.io.synthetic_sparams import IntrinsicColdFET, PadParasitics, build_synthetic_deembed_set
from hemt.io.touchstone import load_touchstone
from hemt.model.dc_ids import IdsModel, ids_dc
from hemt.model.netlist import default_gan_4x25_compact_model, netlist_param_table, python_dc_reference
from hemt.model.validate_dc import (
    compact_model_for_dc_validation,
    evaluate_netlist_ids,
    validate_dc_sweep,
)
from hemt.pipeline.external_validation import (
    run_variant1_sparams,
    run_variant2_recherche_iv,
    run_variant3_mvsg_iv,
)
from hemt.pipeline.extract_all import ExtractionPipelineConfig, extract_all, extraction_to_compact_model
from hemt.pipeline.validation_report import (
    _dataframe_to_markdown,
    _plot_dc_errors,
    _plot_dc_validation,
    _plot_extraction_errors,
    build_extraction_comparison_table,
    gan_4x25_synthetic_reference,
)
from hemt.validation.metrics import s_param_error_from_networks

__all__ = [
    "ComprehensiveReport",
    "generate_comprehensive_report",
    "build_dc_vds_family_table",
    "compare_iv_family_to_model",
]


@dataclass
class ComprehensiveReport:
    """Сводный подробный отчёт."""

    output_dir: Path
    sections: dict[str, Any]
    figure_paths: tuple[Path, ...] = field(default_factory=tuple)

    def summary_dict(self) -> dict[str, Any]:
        return {"output_dir": str(self.output_dir), "sections": self.sections}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _align_networks(net_a: rf.Network, net_b: rf.Network) -> tuple[rf.Network, rf.Network]:
    """Интерполяция net_b на частоты net_a."""
    if net_a.frequency.npoints == net_b.frequency.npoints and np.allclose(
        net_a.frequency.f, net_b.frequency.f
    ):
        return net_a, net_b
    b_on_a = net_b.interpolate(net_a.frequency)
    return net_a, b_on_a


def build_dc_vds_family_table(
    model,
    *,
    vgs_list: tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5),
    vds_v: np.ndarray | None = None,
    label: str = "python",
) -> pd.DataFrame:
    """Таблица Id(Vds) для нескольких Vgs."""
    if vds_v is None:
        vds_v = np.linspace(0.0, 8.0, 41)
    val = compact_model_for_dc_validation(model)
    table = netlist_param_table(val)
    rows: list[dict[str, float]] = []
    for vgs in vgs_list:
        for vds in vds_v:
            py = python_dc_reference(val, float(vgs), float(vds))
            nl = float(evaluate_netlist_ids(float(vgs), float(vds), table))
            rows.append(
                {
                    "source": label,
                    "vgs_v": float(vgs),
                    "vds_v": float(vds),
                    "ids_python_a": py["ids_a"],
                    "ids_netlist_a": nl,
                    "ids_rel_err": abs(nl - py["ids_a"]) / (abs(py["ids_a"]) + 1e-12),
                }
            )
    return pd.DataFrame(rows)


def compare_iv_family_to_model(
    meas: pd.DataFrame,
    params,
    *,
    x_col: str,
    fixed_col: str,
    fixed_val: float,
    vds_for_ids: float,
) -> pd.DataFrame:
    """Сравнение измеренного IV с ids_dc (подогнанные или из модели)."""
    sub = meas[np.isclose(meas[fixed_col], fixed_val, atol=0.05)]
    rows = []
    for _, r in sub.iterrows():
        vgs = float(r["vgs_v"])
        vds = float(r["vds_v"])
        ids_m = float(r["id_a"])
        ids_s = float(ids_dc(vgs, vds, params))
        rows.append(
            {
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
                "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
            }
        )
    return pd.DataFrame(rows)


def _plot_iv_vds_family(df: pd.DataFrame, out: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for vgs in sorted(df["vgs_v"].unique()):
        sub = df[df["vgs_v"] == vgs]
        ax.plot(sub["vds_v"], sub["ids_python_a"] * 1e3, "-", label=f"Py Vgs={vgs:.1f}V")
        ax.plot(sub["vds_v"], sub["ids_netlist_a"] * 1e3, "--", alpha=0.7)
    ax.set_xlabel("Vds, V")
    ax.set_ylabel("Ids, mA")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_iv_vds_meas_model(df: pd.DataFrame, out: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for vgs in sorted(df["vgs_v"].unique()):
        sub = df[df["vgs_v"] == vgs]
        ax.plot(sub["vds_v"], sub["ids_meas_a"] * 1e3, "o-", ms=3, label=f"Meas Vgs={vgs:.0f}V")
        ax.plot(sub["vds_v"], sub["ids_model_a"] * 1e3, "--", label=f"Model Vgs={vgs:.0f}V")
    ax.set_xlabel("Vds, V")
    ax.set_ylabel("Ids, mA")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_traps_thermal(
    pulsed_iv: pd.DataFrame,
    gm_model: np.ndarray,
    thermal_df: pd.DataFrame,
    id_th_model: np.ndarray,
    out_iv: Path,
    out_th: Path,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(7, 4))
    if "gm_s" in pulsed_iv.columns:
        ax.semilogx(pulsed_iv["pulse_width_s"], pulsed_iv["gm_s"] * 1e3, "o", label="Synthetic meas gm")
    ax.semilogx(pulsed_iv["pulse_width_s"], gm_model * 1e3, "-", label="Trap model gm")
    ax.set_xlabel("Pulse width, s")
    ax.set_ylabel("gm, mS")
    ax.set_title("Trap dispersion: data vs model")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_iv, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogx(thermal_df["pulse_width_s"], thermal_df["id_a"] * 1e3, "o", label="Meas Id")
    axes[0].semilogx(thermal_df["pulse_width_s"], id_th_model * 1e3, "-", label="Thermal model Id")
    axes[0].set_xlabel("Pulse width, s")
    axes[0].set_ylabel("Ids, mA")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    if "delta_t_c" in thermal_df.columns:
        axes[1].semilogx(thermal_df["pulse_width_s"], thermal_df["delta_t_c"], "o", label="Meas ΔT")
    axes[1].set_xlabel("Pulse width, s")
    axes[1].set_ylabel("ΔT, K")
    axes[1].set_title("Thermal pulsed IV")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_th, dpi=150)
    plt.close(fig)
    return out_iv, out_th


def _plot_sparams_cold(net_meas: rf.Network, net_sim: rf.Network, out: Path, title: str) -> Path:
    net_meas, net_sim = _align_networks(net_meas, net_sim)
    freq_ghz = net_meas.frequency.f / 1e9
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (i, j, lab) in zip(
        axes.ravel(),
        [(0, 0, "S11"), (1, 0, "S21"), (0, 1, "S12"), (1, 1, "S22")],
        strict=True,
    ):
        m = 20 * np.log10(np.maximum(np.abs(net_meas.s[:, i, j]), 1e-12))
        s = 20 * np.log10(np.maximum(np.abs(net_sim.s[:, i, j]), 1e-12))
        ax.plot(freq_ghz, m, label="Meas/synthetic")
        ax.plot(freq_ghz, s, "--", label="Model from extract")
        ax.set_ylabel(f"|{lab}|, dB")
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Frequency, GHz")
    axes[1, 1].set_xlabel("Frequency, GHz")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_pa_pin_pout(sweep, targets: dict[str, float], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep.pin_dbm, sweep.pout_dbm, "o-", ms=3, label="PA cascade")
    if "p1db_in_dbm" in targets:
        ax.axvline(targets["p1db_in_dbm"], color="gray", linestyle="--", label="Target P1dB in")
    ax.set_xlabel("Pin, dBm")
    ax.set_ylabel("Pout, dBm")
    ax.set_title("Two-stage PA 25 GHz — Pin vs Pout")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _section_synthetic(root: Path, kit: str, synth_root: Path) -> tuple[dict[str, Any], list[Path]]:
    out = root / "01_synthetic_gan_4x25"
    out.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    result = extract_all(kit, data_root=synth_root, config=ExtractionPipelineConfig(kit=kit))
    ref = gan_4x25_synthetic_reference()
    ext_df = build_extraction_comparison_table(result, ref)
    ext_df.to_csv(out / "extraction_comparison.csv", index=False)
    (out / "extraction_comparison.md").write_text(
        "# Extraction vs reference\n\n" + _dataframe_to_markdown(ext_df), encoding="utf-8"
    )
    figures.append(_plot_extraction_errors(ext_df, out / "fig_extraction_errors.png"))

    model = extraction_to_compact_model(result)
    val_model = compact_model_for_dc_validation(model)
    ref_model = compact_model_for_dc_validation(default_gan_4x25_compact_model())

    # Id(Vgs) @ несколько Vds
    vds_list = (2.0, 4.0, 6.0, 8.0)
    vgs = np.linspace(-3.5, 0.0, 25)
    vgs_rows: list[dict[str, float]] = []
    for vds in vds_list:
        dc = validate_dc_sweep(val_model, vgs, vds_v=vds, rtol=0.01)
        for _, row in dc.table.iterrows():
            vgs_rows.append({**row.to_dict(), "vds_v": vds})
    vgs_df = pd.DataFrame(vgs_rows)
    vgs_df.to_csv(out / "dc_vgs_sweep_multi_vds.csv", index=False)
    for vds in vds_list:
        sub = vgs_df[np.isclose(vgs_df["vds_v"], vds)]
        figures.append(_plot_dc_validation(sub, out / f"fig_dc_vgs_vds{vds:.0f}.png", vds_v=vds))
    figures.append(_plot_dc_errors(vgs_df[vgs_df["vds_v"] == 4.0], out / "fig_dc_errors_vgs.png"))

    # Id(Vds) @ несколько Vgs — extracted vs netlist + vs эталонная модель
    vgs_family = (-2.0, -1.5, -1.0, -0.5)
    vds_arr = np.linspace(0.0, 8.0, 41)
    vds_df = build_dc_vds_family_table(val_model, vgs_list=vgs_family, vds_v=vds_arr)
    ref_vds = build_dc_vds_family_table(ref_model, vgs_list=vgs_family, vds_v=vds_arr, label="reference")
    vds_df = pd.concat([vds_df, ref_vds], ignore_index=True)
    vds_df.to_csv(out / "dc_vds_family.csv", index=False)
    plot_df = vds_df[vds_df["source"] == "python"].copy()
    figures.append(_plot_iv_vds_family(plot_df, out / "fig_dc_vds_family.png", "Ids(Vds) — Python vs Netlist"))

    # S-params cold
    pe = result.parasitic.elements
    cc = result.capacitance_cold
    pad = PadParasitics(
        cpg_f=pe.cpg_f,
        cpd_f=pe.cpd_f,
        cpgd_f=pe.cpgd_f,
        rg_ohm=pe.rg_ohm,
        rd_ohm=pe.rd_ohm,
        lg_h=pe.lg_total_h,
        ld_h=pe.ld_h,
    )
    intrinsic = IntrinsicColdFET(
        cgs_f=cc.cgs_f, cgd_f=cc.cgd_f, cds_f=cc.cds_f, lg_int_h=pe.lg_int_h
    )
    freq = load_touchstone(synth_root / "s_params" / f"{kit}_cold_fet.s2p").frequency.f
    synth_set = build_synthetic_deembed_set(frequency_hz=freq, pad=pad, intrinsic=intrinsic)
    net_meas = load_touchstone(synth_root / "s_params" / f"{kit}_cold_fet.s2p")
    net_sim = synth_set.cold_fet_net
    net_meas, net_sim = _align_networks(net_meas, net_sim)
    s_err = s_param_error_from_networks(net_sim, net_meas)
    s_err_dict = s_err.to_dict()
    figures.append(
        _plot_sparams_cold(net_meas, net_sim, out / "fig_sparams_cold.png", f"{kit} cold-FET")
    )
    pd.DataFrame([{"metric": k, "value": v} for k, v in s_err_dict.items()]).to_csv(
        out / "sparams_cold_metrics.csv", index=False
    )

    # Traps — pulsed IV
    pulsed_iv = pd.read_csv(synth_root / "iv" / f"{kit}_pulsed_iv.csv")
    trap_model = model.traps
    gm_model = np.zeros(len(pulsed_iv))
    if trap_model is not None and "gm_s" in pulsed_iv.columns:
        gm_hi = float(pulsed_iv["gm_s"].iloc[0])
        gm_lo = float(pulsed_iv["gm_s"].iloc[-1])
        gm_model = trap_model.gm_from_pulse_width(
            pulsed_iv["pulse_width_s"].to_numpy(), gm_hi, gm_lo
        )
    pulsed_iv["gm_model_s"] = gm_model
    pulsed_iv.to_csv(out / "pulsed_iv_traps.csv", index=False)

    # Thermal
    thermal_df = pd.read_csv(synth_root / "thermal" / f"{kit}_pulsed_thermal.csv")
    id_th = thermal_df["id_a"].to_numpy()
    if model.thermal is not None:
        pdiss = float(thermal_df["vds_v"].iloc[0] * thermal_df["id_isothermal_a"].iloc[0])
        id_iso = float(thermal_df["id_isothermal_a"].iloc[0])
        id_th = model.thermal.ids_from_pulse_width(
            thermal_df["pulse_width_s"].to_numpy(), id_iso, pdiss
        )
    thermal_df["id_model_a"] = id_th
    thermal_df.to_csv(out / "pulsed_thermal.csv", index=False)
    figures.extend(
        _plot_traps_thermal(
            pulsed_iv,
            gm_model,
            thermal_df,
            id_th,
            out / "fig_traps_gm.png",
            out / "fig_thermal_pulsed.png",
        )
    )

    # PA metrics table placeholder in section 06

    summary = {
        "extraction_mean_err_pct": float(ext_df["error_pct"].mean()),
        "dc_vgs_max_ids_err": float(vgs_df["ids_rel_err"].max()),
        "dc_vds_max_ids_err": float(plot_df["ids_rel_err"].max()),
        "sparams_s11_max_db": s_err.s11.max_mag_db,
        "sparams_s22_max_db": s_err.s22.max_mag_db,
    }
    return {"synthetic": summary, "extraction_rows": len(ext_df)}, figures


def _idss_fit_bounds(ids_max: float) -> tuple[float, float]:
    """Допустимый диапазон Idss при подгонке (нижняя < верхней даже в off-state)."""
    lo = max(1e-12, ids_max * 0.01)
    hi = max(lo * 10.0, ids_max * 8.0, 1e-6)
    return lo, hi


def _fit_ids_2d(vgs: np.ndarray, vds: np.ndarray, ids: np.ndarray, *, vth_guess: float = -1.5):
    """Подгонка Ids(Vgs, Vds) по всем точкам."""
    from scipy.optimize import minimize

    from hemt.model.dc_ids import IdsParams, ids_dc

    ids_max = float(np.max(np.abs(ids)))
    floor = max(1e-4, ids_max * 0.05)
    mask = np.abs(ids) > floor
    if not np.any(mask):
        mask = np.abs(ids) > max(1e-12, ids_max * 0.1)
    if not np.any(mask):
        mask = np.ones_like(ids, dtype=bool)
    vgs_f, vds_f, ids_f = vgs[mask], vds[mask], ids[mask]
    idss_lo, idss_hi = _idss_fit_bounds(ids_max)
    x0 = np.array([vth_guess, min(ids_max * 1.2, idss_hi), 0.35, 2.5, 0.08, 0.02])

    def objective(x: np.ndarray) -> float:
        p = IdsParams(
            vth_v=float(x[0]),
            idss_a=float(x[1]),
            vgs_scale_v=float(x[2]),
            vknee_v=float(x[3]),
            vsoft_v=float(x[4]),
            lambda_vds=float(x[5]),
        )
        sim = ids_dc(vgs_f, vds_f, p)
        log_sim = np.log10(np.maximum(np.abs(sim), 1e-12))
        log_meas = np.log10(np.maximum(np.abs(ids_f), 1e-12))
        return float(np.mean((log_sim - log_meas) ** 2))

    res = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=[(-5, 2), (idss_lo, idss_hi), (0.05, 2.0), (0.5, 15.0), (0.01, 0.5), (0.0, 0.1)],
    )
    params = IdsParams(
        vth_v=float(res.x[0]),
        idss_a=float(res.x[1]),
        vgs_scale_v=float(res.x[2]),
        vknee_v=float(res.x[3]),
        vsoft_v=float(res.x[4]),
        lambda_vds=float(res.x[5]),
    )
    rmse = float(np.sqrt(np.mean((ids_dc(vgs, vds, params) - ids) ** 2)))
    return params, rmse


def _plot_iv_vgs_meas_model(df: pd.DataFrame, out: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for vds in sorted(df["vds_v"].unique()):
        sub = df[df["vds_v"] == vds]
        ax.plot(sub["vgs_v"], sub["ids_meas_a"] * 1e3, "o-", ms=3, label=f"Meas Vds={vds:g}V")
        ax.plot(sub["vgs_v"], sub["ids_model_a"] * 1e3, "--", label=f"Model Vds={vds:g}V")
    ax.set_xlabel("Vgs, V")
    ax.set_ylabel("Ids, mA")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _section_mvsg_hv_nanohub(root: Path, meas_root: Path) -> tuple[dict[str, Any], list[Path]]:
    """Полный эталон MVSG-HV: Id(Vgs), Id(Vds) @ 25°C."""
    from hemt.io.mvsg_nanohub import (
        MVSG_NANOHUB_DOI,
        load_mvsg_hv_iv_vds,
        load_mvsg_hv_iv_vgs,
        mvsg_nanohub_available,
    )
    from hemt.model.dc_ids import ids_dc

    if not mvsg_nanohub_available(meas_root):
        raise FileNotFoundError("MVSG-HV nanoHUB bundle not found in variant3_mvsg/")

    out = root / "07_mvsg_hv_nanohub"
    out.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    iv_vgs = load_mvsg_hv_iv_vgs(temperature_c=25.0, root=meas_root)
    iv_vgs.to_csv(out / "measured_iv_vgs_all.csv", index=False)

    vgs_pick = (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0)
    iv_vds = load_mvsg_hv_iv_vds(temperature_c=25.0, positive_vds=True, root=meas_root)
    iv_vds = iv_vds[iv_vds["vgs_v"].isin(vgs_pick)].copy()
    iv_vds.to_csv(out / "measured_iv_vds_subset.csv", index=False)

    combined = pd.concat(
        [
            iv_vgs[["vgs_v", "vds_v", "id_a"]],
            iv_vds[["vgs_v", "vds_v", "id_a"]],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["vgs_v", "vds_v"])
    params, rmse = _fit_ids_2d(
        combined["vgs_v"].to_numpy(),
        combined["vds_v"].to_numpy(),
        combined["id_a"].to_numpy(),
        vth_guess=-4.0,
    )

    vgs_rows: list[dict[str, float]] = []
    for _, r in iv_vgs.iterrows():
        vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
        ids_m = float(r["id_a"])
        ids_s = float(ids_dc(vgs, vds, params))
        vgs_rows.append(
            {
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
                "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
            }
        )
    vgs_cmp = pd.DataFrame(vgs_rows)
    vgs_cmp.to_csv(out / "model_vs_meas_vgs_family.csv", index=False)
    figures.append(
        _plot_iv_vgs_meas_model(
            vgs_cmp, out / "fig_iv_vgs_family.png", "MVSG-HV measured vs HEMT Ids model"
        )
    )

    vds_rows: list[dict[str, float]] = []
    for _, r in iv_vds.iterrows():
        vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
        ids_m = float(r["id_a"])
        ids_s = float(ids_dc(vgs, vds, params))
        vds_rows.append(
            {
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
                "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
            }
        )
    vds_cmp = pd.DataFrame(vds_rows)
    vds_cmp.to_csv(out / "model_vs_meas_vds_family.csv", index=False)
    figures.append(
        _plot_iv_vds_meas_model(
            vds_cmp, out / "fig_iv_vds_family.png", "MVSG-HV Id(Vds) vs HEMT Ids model"
        )
    )

    ids_floor = 0.01
    on_vgs = vgs_cmp["ids_meas_a"].abs() > ids_floor
    on_vds = vds_cmp["ids_meas_a"].abs() > ids_floor
    summary = {
        "doi": MVSG_NANOHUB_DOI,
        "temperature_c": 25.0,
        "vds_levels_vgs_sweep": [float(v) for v in sorted(iv_vgs["vds_v"].unique())],
        "vgs_levels_vds_sweep": [float(v) for v in vgs_pick],
        "fit_rmse_a": rmse,
        "max_rel_err_pct_vgs_on": float(vgs_cmp.loc[on_vgs, "rel_err_pct"].max()) if on_vgs.any() else None,
        "max_rel_err_pct_vds_on": float(vds_cmp.loc[on_vds, "rel_err_pct"].max()) if on_vds.any() else None,
        "note": "Эталон MIT MVSG-HV; сравнение с нашей Ids-моделью, не с Verilog-A MVSG.",
    }
    return {"mvsg_hv_nanohub": summary}, figures


def _section_external_iv_vds(root: Path, meas_root: Path) -> tuple[dict[str, Any], list[Path]]:
    from hemt.io.mvsg_nanohub import MVSG_NANOHUB_DOI, load_mvsg_hv_iv_vds, mvsg_nanohub_available
    from hemt.model.dc_ids import ids_dc

    if mvsg_nanohub_available(meas_root):
        out = root / "04_external_mvsg_iv_vds"
        out.mkdir(parents=True, exist_ok=True)
        figures: list[Path] = []
        vgs_pick = (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0)
        full = load_mvsg_hv_iv_vds(temperature_c=25.0, positive_vds=True, root=meas_root)
        full = full[full["vgs_v"].isin(vgs_pick)].copy()
        full.to_csv(out / "measured_iv_vds_all.csv", index=False)
        params, rmse = _fit_ids_2d(
            full["vgs_v"].to_numpy(),
            full["vds_v"].to_numpy(),
            full["id_a"].to_numpy(),
            vth_guess=-4.0,
        )
        cmp_rows: list[dict[str, float]] = []
        for _, r in full.iterrows():
            vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
            ids_m = float(r["id_a"])
            ids_s = float(ids_dc(vgs, vds, params))
            cmp_rows.append(
                {
                    "vgs_v": vgs,
                    "vds_v": vds,
                    "ids_meas_a": ids_m,
                    "ids_model_a": ids_s,
                    "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
                }
            )
        cmp_df = pd.DataFrame(cmp_rows)
        cmp_df.to_csv(out / "model_vs_meas_vds_family.csv", index=False)
        figures.append(
            _plot_iv_vds_meas_model(
                cmp_df, out / "fig_iv_vds_family.png", "MVSG-HV Id(Vds) vs HEMT Ids model"
            )
        )
        on = cmp_df["ids_meas_a"].abs() > 0.01
        summary = {
            "source": f"MVSG-HV nanoHUB (doi:{MVSG_NANOHUB_DOI})",
            "vgs_levels": [float(v) for v in vgs_pick],
            "ids_max_meas_a": float(full["id_a"].abs().max()),
            "fit_rmse_a": rmse,
            "max_rel_err_pct_on": float(cmp_df.loc[on, "rel_err_pct"].max()) if on.any() else None,
        }
        return {"external_iv_vds": summary}, figures

    out = root / "04_external_tln2_iv_vds"
    out.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    # continuous: Vgs ниже порога (только утечки); pulse: семейство при Vgs ≈ 1…5 В
    full = load_recherche_iv_vds("TLN2", root=meas_root, continuous=False)
    full = full.copy()
    full["vgs_v"] = np.round(full["vgs_v"]).astype(float)
    full = (
        full.groupby(["vgs_v", "vds_v"], as_index=False)
        .agg(id_a=("id_a", "mean"), pulse_width_s=("pulse_width_s", "first"))
        .sort_values(["vgs_v", "vds_v"])
        .reset_index(drop=True)
    )
    full.to_csv(out / "measured_iv_vds_all.csv", index=False)

    vgs_levels = sorted(full["vgs_v"].unique())
    params, rmse = _fit_ids_2d(
        full["vgs_v"].to_numpy(),
        full["vds_v"].to_numpy(),
        full["id_a"].to_numpy(),
        vth_guess=-1.5,
    )

    cmp_rows: list[dict[str, float]] = []
    for _, r in full.iterrows():
        vgs, vds = float(r["vgs_v"]), float(r["vds_v"])
        ids_m = float(r["id_a"])
        ids_s = float(ids_dc(vgs, vds, params))
        cmp_rows.append(
            {
                "vgs_v": vgs,
                "vds_v": vds,
                "ids_meas_a": ids_m,
                "ids_model_a": ids_s,
                "rel_err_pct": 100 * abs(ids_s - ids_m) / (abs(ids_m) + 1e-12),
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(out / "model_vs_meas_vds_family.csv", index=False)
    figures.append(
        _plot_iv_vds_meas_model(cmp_df, out / "fig_iv_vds_family.png", "TLN2 measured vs HEMT Ids model")
    )

    ids_floor = max(1e-4, float(full["id_a"].abs().max()) * 0.05)
    on = cmp_df["ids_meas_a"].abs() > ids_floor
    summary = {
        "source": "TLN2 Ids-Vds pulse (Recherche Data Gouv)",
        "vgs_levels": [float(v) for v in vgs_levels],
        "ids_max_meas_a": float(full["id_a"].abs().max()),
        "fit_rmse_a": rmse,
        "max_rel_err_pct_on": float(cmp_df.loc[on, "rel_err_pct"].max()) if on.any() else None,
        "note": "Низкие токи (µA и ниже) — слабый открытый канал; ошибка % считается только выше ids_floor.",
    }
    return {"external_iv_vds": summary}, figures


def _section_pa(root: Path) -> tuple[dict[str, Any], list[Path]]:
    out = root / "06_pa_25ghz"
    out.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    from hemt.circuits.pa_25ghz import load_pa_spec, run_pa_25ghz_design

    spec_path = project_root() / "scripts" / "applications" / "pa_25ghz" / "pa_design.yaml"
    spec = load_pa_spec(spec_path)
    result = run_pa_25ghz_design(spec)

    metrics_rows = [
        {"metric": "Gain SS", "simulated": result.pa_sim.gain_small_signal_db, "target": spec.target_gain_db, "unit": "dB"},
        {"metric": "P1dB in", "simulated": result.pa_sim.p1db_in_dbm, "target": None, "unit": "dBm"},
        {"metric": "P1dB out", "simulated": result.pa_sim.p1db_out_dbm, "target": spec.target_p1db_out_dbm, "unit": "dBm"},
        {"metric": "PAE @ P1dB", "simulated": result.pa_sim.pae_at_p1db_pct, "target": spec.target_pae_pct, "unit": "%"},
        {"metric": "IP3 in", "simulated": result.ip3_in_dbm, "target": None, "unit": "dBm"},
    ]
    mdf = pd.DataFrame(metrics_rows)
    mdf.to_csv(out / "pa_metrics_vs_targets.csv", index=False)
    (out / "pa_metrics.md").write_text("# PA metrics\n\n" + _dataframe_to_markdown(mdf), encoding="utf-8")

    targets = {"p1db_in_dbm": result.pa_sim.p1db_in_dbm}
    figures.append(_plot_pa_pin_pout(result.pa_sim.sweep, targets, out / "fig_pa_pin_pout.png"))

    freq_rows = [
        {
            "freq_ghz": fp.freq_ghz,
            "gain_db": fp.gain_with_rolloff_db,
            "rolloff_db": fp.rolloff_db,
        }
        for fp in result.freq_points
    ]
    pd.DataFrame(freq_rows).to_csv(out / "pa_gain_vs_freq.csv", index=False)

    return {
        "pa": {
            "targets_met": result.targets_met,
            "metrics_pass": result.metrics_report_pass,
        }
    }, figures


def generate_comprehensive_report(
    *,
    kit: str = "gan_4x25",
    output_dir: str | Path | None = None,
    include_external: bool = True,
    include_pa: bool = True,
) -> ComprehensiveReport:
    """
    Сгенерировать полный отчёт со всеми доступными сравнениями.

    Args:
        kit: Синтетический набор (gan_4x25).
        output_dir: reports/comprehensive по умолчанию.
        include_external: Включить открытые данные.
        include_pa: Включить PA 25 ГГц.
    """
    project = Path(__file__).resolve().parents[2]
    root = Path(output_dir) if output_dir else project / "reports" / "comprehensive"
    root.mkdir(parents=True, exist_ok=True)
    synth_root = project / "data" / "synthetic"
    meas_root = default_measurements_root()

    sections: dict[str, Any] = {}
    all_figures: list[Path] = []

    sec, figs = _section_synthetic(root, kit, synth_root)
    sections.update(sec)
    all_figures.extend(figs)

    if include_external:
        ext_root = root / "external"
        ext_root.mkdir(parents=True, exist_ok=True)
        for runner, sub in (
            (run_variant1_sparams, "02_sparams_cgh40010"),
            (run_variant2_recherche_iv, "03_iv_tln2_vgs"),
            (run_variant3_mvsg_iv, "05_mvsg_iv"),
        ):
            try:
                res = runner(ext_root)
            except (FileNotFoundError, ValueError, OSError) as exc:
                sections[f"external_skipped_{sub}"] = {"skipped": str(exc)}
                continue
            dest = ext_root / sub
            dest.mkdir(parents=True, exist_ok=True)
            res.table.to_csv(dest / "metrics.csv", index=False)
            sections[f"external_{res.variant}"] = _json_safe(res.summary)
            all_figures.extend(res.figure_paths)

        try:
            sec_vds, figs_vds = _section_external_iv_vds(root, meas_root)
            sections.update(sec_vds)
            all_figures.extend(figs_vds)
        except (FileNotFoundError, ValueError) as exc:
            sections["external_iv_vds"] = {"skipped": str(exc)}

        try:
            sec_mvsg, figs_mvsg = _section_mvsg_hv_nanohub(root, meas_root)
            sections.update(sec_mvsg)
            all_figures.extend(figs_mvsg)
        except FileNotFoundError:
            pass

    if include_pa:
        try:
            sec_pa, figs_pa = _section_pa(root)
            sections.update(sec_pa)
            all_figures.extend(figs_pa)
        except Exception as exc:
            sections["pa"] = {"skipped": str(exc)}

    # Master REPORT.md
    lines = [
        "# Comprehensive validation report\n",
        f"Kit (synthetic): `{kit}`\n",
        "## Contents\n",
        "| Section | Folder | Description |",
        "|---------|--------|-------------|",
        "| 01 | `01_synthetic_gan_4x25/` | Extraction, DC Vgs/Vds, S-params, traps, thermal |",
        "| 02–05 | `external/` | CGH40010 S-params, TLN2 IV, MVSG |",
        "| 04 | `04_external_mvsg_iv_vds/` или `04_external_tln2_iv_vds/` | Output Id(Vds) @ multiple Vgs |",
        "| 07 | `07_mvsg_hv_nanohub/` | MVSG-HV эталон: Id(Vgs)+Id(Vds) families (doi:10.4231/D3086365H) |",
        "| 06 | `06_pa_25ghz/` | PA Pin–Pout, metrics vs targets |",
        "",
        "## Summary\n",
        "```json",
        json.dumps(_json_safe(sections), indent=2),
        "```",
        "",
        "## Figures\n",
    ]
    for p in all_figures:
        try:
            rel = p.relative_to(root)
        except ValueError:
            rel = p
        lines.append(f"- `{rel}`")
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(_json_safe(sections), indent=2), encoding="utf-8")

    return ComprehensiveReport(output_dir=root, sections=sections, figure_paths=tuple(all_figures))
