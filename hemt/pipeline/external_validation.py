"""
Верификация на открытых измерениях из интернета (3 варианта).

1. CGH40010 S-параметры (даташит Wolfspeed) → экстракция C, подгонка π+gm.
2. Recherche Data Gouv TLN2 I–V → подгонка Ids модели.
3. MVSG benchmark (Silvaco / опционально nanoHUB) → сравнение Id(Vgs).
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
from scipy.optimize import minimize

from hemt.extraction.capacitance import extract_capacitances_from_cold
from hemt.io.external_data import (
    NANOHUB_MVSG_DOI,
    NANOHUB_MVSG_ZIP_HINT,
    ensure_cgh40010_datasheet_s2p,
    ensure_silvaco_mvsg_benchmark_csv,
    load_recherche_iv_vgs,
    try_load_nanohub_idvg_csv,
)
from hemt.io.synthetic_sparams import compose_measured_y, y_shunt_from_caps, z_series_from_rl
from hemt.io.touchstone import load_touchstone, network_from_y
from hemt.model.dc_ids import IdsParams, ids_dc
from hemt.validation.metrics import s_param_error_from_networks

__all__ = [
    "VariantResult",
    "ExternalValidationReport",
    "run_variant1_sparams",
    "run_variant2_recherche_iv",
    "run_variant3_mvsg_iv",
    "run_all_external_validation",
]


@dataclass
class VariantResult:
    """Результат одного варианта проверки."""

    variant: str
    title: str
    source: str
    passed: bool
    summary: dict[str, Any]
    table: pd.DataFrame
    figure_paths: tuple[Path, ...] = field(default_factory=tuple)
    notes: str = ""


@dataclass
class ExternalValidationReport:
    """Сводный отчёт по трём вариантам."""

    output_dir: Path
    variants: tuple[VariantResult, ...]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "variants": [
                {
                    "variant": v.variant,
                    "passed": v.passed,
                    "summary": v.summary,
                    "notes": v.notes,
                }
                for v in self.variants
            ],
        }


def _active_intrinsic_y(
    freq_hz: np.ndarray,
    *,
    cgs_f: float,
    cgd_f: float,
    cds_f: float,
    gm_s: float,
    gds_s: float,
) -> np.ndarray:
    """Малый сигнал active FET: gm + ёмкости π-типа."""
    w = 2.0 * np.pi * freq_hz
    n = len(freq_hz)
    y = np.zeros((n, 2, 2), dtype=complex)
    y[:, 0, 0] = 1j * w * (cgs_f + cgd_f)
    y[:, 1, 1] = gds_s + 1j * w * (cgd_f + cds_f)
    y[:, 0, 1] = -1j * w * cgd_f
    y[:, 1, 0] = gm_s - 1j * w * cgd_f
    return y


def _fit_active_pi_model(net_meas: rf.Network) -> tuple[dict[str, float], rf.Network]:
    """Подогнать π+gm+gds+паразиты к измеренной сети (упрощённая linear модель)."""
    freq = net_meas.frequency.f
    s_meas = net_meas.s

    caps0 = extract_capacitances_from_cold(net_meas, vgs_v=-2.0, vds_v=28.0, freq_point_hz=2e9)
    idx2 = int(np.argmin(np.abs(freq - 2e9)))
    s21_mag = float(np.abs(s_meas[idx2, 1, 0]))
    gm0 = max(s21_mag / 25.0, 0.05)

    x0 = np.array(
        [
            max(caps0.cgs_f, 50e-15),
            max(caps0.cgd_f, 20e-15),
            max(caps0.cds_f, 15e-15),
            gm0,
            1e-3,
            0.8,
            0.8,
            80e-12,
            60e-12,
            120e-15,
            90e-15,
        ]
    )

    def objective(x: np.ndarray) -> float:
        cgs, cgd, cds, gm, gds, rg, rd, lg, ld, cpg, cpd = x
        if min(cgs, cgd, cds, cpg, cpd) <= 0 or rg <= 0 or rd <= 0:
            return 1e6
        y_int = _active_intrinsic_y(freq, cgs_f=cgs, cgd_f=cgd, cds_f=cds, gm_s=gm, gds_s=gds)
        y_open = y_shunt_from_caps(freq, cpg, cpd, 5e-15)
        z_series = z_series_from_rl(freq, rg, rd, lg, ld)
        y_cold = compose_measured_y(y_int, y_open, z_series)
        net_sim = network_from_y(freq, y_cold, z0=50.0)
        err = np.abs(net_sim.s - s_meas)
        return float(np.mean(err**2))

    bounds = [
        (20e-15, 5e-12),
        (10e-15, 3e-12),
        (5e-15, 2e-12),
        (0.01, 3.0),
        (1e-6, 0.05),
        (0.1, 5.0),
        (0.1, 5.0),
        (0.0, 800e-12),
        (0.0, 800e-12),
        (20e-15, 800e-15),
        (20e-15, 800e-15),
    ]
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    cgs, cgd, cds, gm, gds, rg, rd, lg, ld, cpg, cpd = res.x
    y_int = _active_intrinsic_y(freq, cgs_f=cgs, cgd_f=cgd, cds_f=cds, gm_s=gm, gds_s=gds)
    y_open = y_shunt_from_caps(freq, cpg, cpd, 5e-15)
    z_series = z_series_from_rl(freq, rg, rd, lg, ld)
    y_fit = compose_measured_y(y_int, y_open, z_series)
    net_fit = network_from_y(freq, y_fit, z0=50.0)
    params = {
        "cgs_ff": cgs * 1e15,
        "cgd_ff": cgd * 1e15,
        "cds_ff": cds * 1e15,
        "gm_s": gm,
        "gds_s": gds,
        "rg_ohm": rg,
        "rd_ohm": rd,
        "fit_rmse": float(res.fun**0.5),
    }
    return params, net_fit


def _plot_sparams(net_meas: rf.Network, net_fit: rf.Network | None, out: Path, title: str) -> None:
    freq_ghz = net_meas.frequency.f / 1e9
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    pairs = [(0, 0, "S11"), (1, 0, "S21"), (0, 1, "S12"), (1, 1, "S22")]
    for ax, (i, j, label) in zip(axes.ravel(), pairs, strict=True):
        mag_meas = 20 * np.log10(np.maximum(np.abs(net_meas.s[:, i, j]), 1e-12))
        ax.plot(freq_ghz, mag_meas, "o-", ms=3, label="Measured")
        if net_fit is not None:
            mag_fit = 20 * np.log10(np.maximum(np.abs(net_fit.s[:, i, j]), 1e-12))
            ax.plot(freq_ghz, mag_fit, "s--", ms=3, label="Fitted π+gm")
        ax.set_ylabel(f"|{label}|, dB")
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Frequency, GHz")
    axes[1, 1].set_xlabel("Frequency, GHz")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_variant1_sparams(output_dir: Path) -> VariantResult:
    """Вариант 1: CGH40010 S-params из даташита Wolfspeed."""
    out = output_dir / "variant1_sparams"
    out.mkdir(parents=True, exist_ok=True)
    s2p = ensure_cgh40010_datasheet_s2p()
    net_meas = load_touchstone(s2p)

    caps_list: list[dict[str, float]] = []
    for f_hz in (1e9, 2e9, 3e9, 4e9, 5e9):
        caps = extract_capacitances_from_cold(net_meas, vgs_v=-2.0, vds_v=28.0, freq_point_hz=f_hz)
        caps_list.append(
            {
                "freq_ghz": f_hz / 1e9,
                "cgs_ff": caps.cgs_f * 1e15,
                "cgd_ff": caps.cgd_f * 1e15,
                "cds_ff": caps.cds_f * 1e15,
            }
        )
    caps_df = pd.DataFrame(caps_list)
    caps_df.to_csv(out / "extracted_capacitances.csv", index=False)

    fit_params, net_fit = _fit_active_pi_model(net_meas)
    s_err = s_param_error_from_networks(net_fit, net_meas, freq_min_hz=0.5e9, freq_max_hz=6e9)
    fig = out / "fig_sparams_meas_vs_fit.png"
    _plot_sparams(net_meas, net_fit, fig, "CGH40010 — measured vs fitted π+gm model")

    table = pd.DataFrame(
        [
            {"metric": "Cgs @ 2 GHz", "value": caps_df.loc[caps_df["freq_ghz"] == 2.0, "cgs_ff"].iloc[0], "unit": "fF"},
            {"metric": "Cgd @ 2 GHz", "value": caps_df.loc[caps_df["freq_ghz"] == 2.0, "cgd_ff"].iloc[0], "unit": "fF"},
            {"metric": "S11 max err", "value": s_err.s11.max_mag_db, "unit": "dB"},
            {"metric": "S22 max err", "value": s_err.s22.max_mag_db, "unit": "dB"},
            {"metric": "gm fitted", "value": fit_params["gm_s"], "unit": "S"},
            {"metric": "fit RMSE |S|", "value": fit_params["fit_rmse"], "unit": ""},
        ]
    )
    table.to_csv(out / "metrics.csv", index=False)

    passed = s_err.s11.max_mag_db < 5.0 and fit_params["cgs_ff"] > 0
    return VariantResult(
        variant="1",
        title="S-parameters CGH40010 (Wolfspeed datasheet)",
        source=str(s2p),
        passed=passed,
        summary={
            **fit_params,
            "s11_max_err_db": s_err.s11.max_mag_db,
            "s22_max_err_db": s_err.s22.max_mag_db,
        },
        table=table,
        figure_paths=(fig,),
        notes="Packaged device @ Vds=28 V, Idq=200 mA. Полный extract_all невозможен без open/short.",
    )


def _fit_ids_params(
    vgs: np.ndarray,
    ids: np.ndarray,
    vds: float,
    *,
    vth_guess: float = -2.5,
) -> tuple[IdsParams, float]:
    """Подгонка IdsParams по минимизации RMSE (log-шкала в открытом канале)."""
    ids_max = float(np.max(np.abs(ids)))
    mask = np.abs(ids) > 1e-4
    if not np.any(mask):
        mask = np.ones_like(ids, dtype=bool)
    vgs_fit = vgs[mask]
    ids_fit = ids[mask]
    x0 = np.array([vth_guess, ids_max * 1.3, 0.35, max(vds * 0.8, 1.5), 0.08, 0.02])

    def objective(x: np.ndarray) -> float:
        params = IdsParams(
            vth_v=float(x[0]),
            idss_a=float(x[1]),
            vgs_scale_v=float(x[2]),
            vknee_v=float(x[3]),
            vsoft_v=float(x[4]),
            lambda_vds=float(x[5]),
        )
        sim = ids_dc(vgs_fit, vds, params)
        log_sim = np.log10(np.maximum(np.abs(sim), 1e-12))
        log_meas = np.log10(np.maximum(np.abs(ids_fit), 1e-12))
        return float(np.mean((log_sim - log_meas) ** 2))

    idss_lo = max(1e-12, ids_max * 0.01)
    idss_hi = max(idss_lo * 10.0, ids_max * 8.0, 1e-6)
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
    sim_all = ids_dc(vgs, vds, params)
    rmse = float(np.sqrt(np.mean((sim_all - ids) ** 2)))
    return params, rmse


def _max_rel_err_on_state(ids_meas: np.ndarray, ids_sim: np.ndarray, *, floor_a: float = 1e-4) -> float:
    """Макс. относительная ошибка только в открытом канале (Ids > floor)."""
    rel = 100 * np.abs(ids_sim - ids_meas) / np.maximum(np.abs(ids_meas), floor_a)
    mask = np.abs(ids_meas) > floor_a
    if not np.any(mask):
        return float(np.max(rel))
    return float(np.max(rel[mask]))


def _plot_iv(vgs: np.ndarray, ids_meas: np.ndarray, ids_sim: np.ndarray, out: Path, title: str, vds: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogy(vgs, np.maximum(np.abs(ids_meas), 1e-15), "o", ms=4, label="Measured")
    axes[0].semilogy(vgs, np.maximum(np.abs(ids_sim), 1e-15), "-", label="HEMT Ids model")
    axes[0].set_xlabel("Vgs, V")
    axes[0].set_ylabel("|Ids|, A")
    axes[0].set_title(f"{title} (Vds={vds} V)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    err = 100 * np.abs(ids_sim - ids_meas) / (np.maximum(np.abs(ids_meas), 1e-12))
    axes[1].plot(vgs, err, "o-", ms=3)
    axes[1].set_xlabel("Vgs, V")
    axes[1].set_ylabel("Relative error, %")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_variant2_recherche_iv(output_dir: Path, *, device: str = "TLN2") -> VariantResult:
    """Вариант 2: I–Vgs Recherche Data Gouv (GaN-on-Si)."""
    out = output_dir / "variant2_recherche_iv"
    out.mkdir(parents=True, exist_ok=True)
    df = load_recherche_iv_vgs(device, vds_v=3.0, continuous=True)
    df = df[df["vgs_v"] <= 1.0].copy()
    df.to_csv(out / "measured_iv_vgs.csv", index=False)

    vgs = df["vgs_v"].to_numpy(dtype=float)
    ids = df["id_a"].to_numpy(dtype=float)
    vds = 3.0
    params, rmse = _fit_ids_params(vgs, ids, vds, vth_guess=-1.5)
    ids_sim = ids_dc(vgs, vds, params)
    rel_err = 100 * np.abs(ids_sim - ids) / np.maximum(np.abs(ids), 1e-12)
    max_err = _max_rel_err_on_state(ids, ids_sim)

    fig = out / "fig_iv_meas_vs_model.png"
    _plot_iv(vgs, ids, ids_sim, fig, f"{device} Recherche Data Gouv", vds)

    table = pd.DataFrame(
        [
            {"parameter": k, "value": v}
            for k, v in {
                "vth_v": params.vth_v,
                "idss_a": params.idss_a,
                "rmse_a": rmse,
                "max_rel_err_pct": max_err,
            }.items()
        ]
    )
    table.to_csv(out / "fit_params.csv", index=False)

    passed = max_err < 35.0 and rmse < 0.005
    return VariantResult(
        variant="2",
        title=f"I–V {device} (Recherche Data Gouv, doi:10.57745/IZ6LY2)",
        source="data/measurements/recherche_gan_hemt/",
        passed=passed,
        summary={"device": device, "vds_v": vds, "max_rel_err_pct": max_err, "rmse_a": rmse},
        table=table,
        figure_paths=(fig,),
        notes="Power GaN-on-Si; порог и Idss отличаются от gan_4x25 синтетики — ожидаемо.",
    )


def run_variant3_mvsg_iv(output_dir: Path) -> VariantResult:
    """Вариант 3: MVSG-HV nanoHUB (doi:10.4231/D3086365H) или Silvaco fallback."""
    out = output_dir / "variant3_mvsg_iv"
    out.mkdir(parents=True, exist_ok=True)

    nanohub_df = try_load_nanohub_idvg_csv()
    if nanohub_df is not None:
        df = nanohub_df
        source = f"nanoHUB MVSG-HV experimental (doi:{NANOHUB_MVSG_DOI})"
        vds = float(df["vds_v"].iloc[0])
        vth_guess = -4.0
        rmse_limit = 0.02
        err_limit = 30.0
    else:
        csv_path = ensure_silvaco_mvsg_benchmark_csv()
        df = pd.read_csv(csv_path)
        source = f"Silvaco Utmost IV opt_ex18 TCAD benchmark ({csv_path.name})"
        vds = float(df["vds_v"].iloc[0])
        vth_guess = -3.5
        rmse_limit = 0.005
        err_limit = 40.0

    df.to_csv(out / "benchmark_iv.csv", index=False)
    vgs = df["vgs_v"].to_numpy(dtype=float)
    ids = df["id_a"].to_numpy(dtype=float)
    params, rmse = _fit_ids_params(vgs, ids, vds, vth_guess=vth_guess)
    ids_sim = ids_dc(vgs, vds, params)
    err_floor = 0.01 if nanohub_df is not None else 1e-4
    max_err = _max_rel_err_on_state(ids, ids_sim, floor_a=err_floor)

    title = "MVSG-HV measured" if nanohub_df is not None else "MVSG-class TCAD benchmark"
    fig = out / "fig_iv_benchmark_vs_model.png"
    _plot_iv(vgs, ids, ids_sim, fig, title, vds)

    table = pd.DataFrame(
        [
            {"parameter": k, "value": v}
            for k, v in {
                "vth_v": params.vth_v,
                "idss_a": params.idss_a,
                "rmse_a": rmse,
                "max_rel_err_pct": max_err,
            }.items()
        ]
    )
    table.to_csv(out / "fit_params.csv", index=False)

    if nanohub_df is not None:
        notes = (
            f"Реальные измерения MIT MVSG-HV @ Ta=25°C, Vds={vds} V. "
            f"Наша упрощённая Ids-модель — качественное сравнение, не MVSG Verilog-A."
        )
    else:
        notes = (
            f"Silvaco TCAD benchmark. Для реальных данных положите 10_4231_D3086365H.zip "
            f"в data/measurements/variant3_mvsg/ ({NANOHUB_MVSG_ZIP_HINT})."
        )

    passed = max_err < err_limit and rmse < rmse_limit
    return VariantResult(
        variant="3",
        title="Id–Vgs MVSG-HV reference",
        source=source,
        passed=passed,
        summary={
            "vds_v": vds,
            "max_rel_err_pct": max_err,
            "rmse_a": rmse,
            "used_nanohub": bool(nanohub_df is not None),
            "doi": NANOHUB_MVSG_DOI if nanohub_df is not None else None,
        },
        table=table,
        figure_paths=(fig,),
        notes=notes,
    )


def _json_safe(obj: Any) -> Any:
    """Привести numpy-скаляры к типам stdlib для JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_all_external_validation(output_dir: str | Path | None = None) -> ExternalValidationReport:
    """Запустить все три варианта и сохранить отчёт."""
    root = Path(output_dir) if output_dir else Path(__file__).resolve().parents[2] / "reports" / "external_validation"
    root.mkdir(parents=True, exist_ok=True)

    results: list[VariantResult] = []
    for runner in (run_variant1_sparams, run_variant2_recherche_iv, run_variant3_mvsg_iv):
        try:
            results.append(runner(root))
        except (FileNotFoundError, ValueError, OSError) as exc:
            vid = {
                run_variant1_sparams: "1",
                run_variant2_recherche_iv: "2",
                run_variant3_mvsg_iv: "3",
            }[runner]
            results.append(
                VariantResult(
                    variant=vid,
                    title=runner.__name__,
                    source="n/a",
                    passed=False,
                    summary={"skipped": str(exc)},
                    table=pd.DataFrame(),
                    notes=f"Пропущено: {exc}",
                )
            )

    summary_md = ["# External validation (open datasets)\n"]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        summary_md.append(f"## Variant {r.variant}: {r.title}\n")
        summary_md.append(f"- Status: **{status}**")
        summary_md.append(f"- Source: `{r.source}`")
        summary_md.append(f"- Notes: {r.notes}")
        for k, v in r.summary.items():
            summary_md.append(f"- {k}: {v}")
        summary_md.append("")

    (root / "summary.md").write_text("\n".join(summary_md), encoding="utf-8")
    (root / "summary.json").write_text(
        json.dumps(
            {
                "variants": [
                    {
                        "variant": r.variant,
                        "title": r.title,
                        "passed": bool(r.passed),
                        "summary": _json_safe(r.summary),
                        "figures": [str(p) for p in r.figure_paths],
                    }
                    for r in results
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return ExternalValidationReport(output_dir=root, variants=results)
