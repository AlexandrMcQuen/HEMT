"""
Отчёт верификации: таблицы и графики для диссертации / презентации.

Сравнивает:
    - извлечённые параметры vs эталон синтетики;
    - Ids, Cgs: Python vs netlist (DC-свип).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hemt.io.synthetic_sparams import IntrinsicColdFET, PadParasitics
from hemt.model.validate_dc import (
    compact_model_for_dc_validation,
    run_chapter3_gate,
    validate_dc_sweep,
)
from hemt.pipeline.extract_all import (
    ExtractionPipelineConfig,
    extract_all,
    extraction_to_compact_model,
)
from hemt.core.thermal_params import ThermalParams
from hemt.extraction.traps import TrapParams

__all__ = [
    "SyntheticReference",
    "ValidationReport",
    "gan_4x25_synthetic_reference",
    "build_extraction_comparison_table",
    "generate_validation_report",
]


@dataclass(frozen=True)
class SyntheticReference:
    """Эталонные значения синтетики GaN 4x25 (заданы при генерации данных)."""

    parasitic: dict[str, float]
    capacitance_fF: dict[str, float]
    trap: dict[str, float]
    thermal: dict[str, float]


@dataclass
class ValidationReport:
    """Результат генерации отчёта."""

    kit: str
    output_dir: Path
    extraction_table: pd.DataFrame
    dc_table: pd.DataFrame
    dc_passed: bool
    max_ids_err_pct: float
    max_cgs_err_pct: float
    figure_paths: tuple[Path, ...]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "kit": self.kit,
            "dc_passed": self.dc_passed,
            "max_ids_err_pct": self.max_ids_err_pct * 100,
            "max_cgs_err_pct": self.max_cgs_err_pct * 100,
            "n_extraction_rows": len(self.extraction_table),
            "figures": [str(p) for p in self.figure_paths],
        }


def gan_4x25_synthetic_reference() -> SyntheticReference:
    """Эталон для gan_4x25 из генераторов synthetic_sparams / chapter2."""
    pad = PadParasitics()
    intrinsic = IntrinsicColdFET(cgs_f=230e-15, cgd_f=78e-15, cds_f=42e-15)
    trap = TrapParams(ec_ev=0.32, nt_m3=7e21, sigma_m2=1.2e-20)
    thermal = ThermalParams(rth_k_per_w=8.5, cth_j_per_k=2.0e-7)
    return SyntheticReference(
        parasitic={
            "Rg (Ohm)": pad.rg_ohm,
            "Rd (Ohm)": pad.rd_ohm,
            "Cpg (fF)": pad.cpg_f * 1e15,
            "Cpd (fF)": pad.cpd_f * 1e15,
        },
        capacitance_fF={
            "Cgs (fF)": intrinsic.cgs_f * 1e15,
            "Cgd (fF)": intrinsic.cgd_f * 1e15,
            "Cds (fF)": intrinsic.cds_f * 1e15,
        },
        trap={
            "Ec (eV)": trap.ec_ev,
            "Nt (1/m3)": trap.nt_m3,
        },
        thermal={
            "Rth (K/W)": thermal.rth_k_per_w,
            "Cth (uJ/K)": thermal.cth_j_per_k * 1e6,
        },
    )


def _rel_err_pct(got: float, ref: float) -> float:
    return 100.0 * abs(got - ref) / (abs(ref) + 1e-30)


def build_extraction_comparison_table(
    result,
    reference: SyntheticReference,
) -> pd.DataFrame:
    """Таблица: эталон синтетики vs извлечено vs погрешность %."""
    rows: list[dict[str, Any]] = []
    pe = result.parasitic.elements
    cc = result.capacitance_cold

    mapping = [
        ("parasitic", "Rg (Ohm)", pe.rg_ohm, reference.parasitic["Rg (Ohm)"]),
        ("parasitic", "Rd (Ohm)", pe.rd_ohm, reference.parasitic["Rd (Ohm)"]),
        ("parasitic", "Cpg (fF)", pe.cpg_f * 1e15, reference.parasitic["Cpg (fF)"]),
        ("parasitic", "Cpd (fF)", pe.cpd_f * 1e15, reference.parasitic["Cpd (fF)"]),
        ("capacitance", "Cgs (fF)", cc.cgs_f * 1e15, reference.capacitance_fF["Cgs (fF)"]),
        ("capacitance", "Cgd (fF)", cc.cgd_f * 1e15, reference.capacitance_fF["Cgd (fF)"]),
        ("capacitance", "Cds (fF)", cc.cds_f * 1e15, reference.capacitance_fF["Cds (fF)"]),
    ]

    if result.trap is not None:
        mapping.extend(
            [
                ("trap", "Ec (eV)", result.trap.params.ec_ev, reference.trap["Ec (eV)"]),
                ("trap", "Nt (1/m3)", result.trap.params.nt_m3, reference.trap["Nt (1/m3)"]),
            ]
        )
    if result.thermal is not None:
        th = result.thermal.params
        mapping.extend(
            [
                ("thermal", "Rth (K/W)", th.rth_k_per_w, reference.thermal["Rth (K/W)"]),
                ("thermal", "Cth (uJ/K)", th.cth_j_per_k * 1e6, reference.thermal["Cth (uJ/K)"]),
            ]
        )

    for group, param, extracted, ref_val in mapping:
        rows.append(
            {
                "group": group,
                "parameter": param,
                "reference": ref_val,
                "extracted": extracted,
                "error_pct": _rel_err_pct(extracted, ref_val),
            }
        )
    return pd.DataFrame(rows)


def _plot_extraction_errors(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{r['parameter']}" for _, r in df.iterrows()]
    errs = df["error_pct"].to_numpy()
    colors = ["#2ecc71" if e < 5 else "#f39c12" if e < 8 else "#e74c3c" for e in errs]
    ax.barh(labels, errs, color=colors)
    ax.axvline(5.0, color="gray", linestyle="--", label="5% criterion")
    ax.axvline(8.0, color="gray", linestyle=":", label="8% pipeline")
    ax.set_xlabel("Relative error (%)")
    ax.set_title("Extraction: extracted vs synthetic reference")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_dc_validation(dc_df: pd.DataFrame, out: Path, vds_v: float) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(dc_df["vgs_v"], dc_df["ids_python_a"] * 1e3, "o-", label="Python", ms=4)
    axes[0].plot(dc_df["vgs_v"], dc_df["ids_netlist_a"] * 1e3, "s--", label="Netlist", ms=4)
    axes[0].set_xlabel("Vgs (V)")
    axes[0].set_ylabel("Ids (mA)")
    axes[0].set_title(f"Ids(Vgs) @ Vds={vds_v} V")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(dc_df["vgs_v"], dc_df["cgs_python_f"] * 1e15, "o-", label="Python", ms=4)
    axes[1].plot(dc_df["vgs_v"], dc_df["cgs_netlist_f"] * 1e15, "s--", label="Netlist", ms=4)
    axes[1].set_xlabel("Vgs (V)")
    axes[1].set_ylabel("Cgs (fF)")
    axes[1].set_title("Cgs(Vgs) linearized")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_dc_errors(dc_df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    vgs = dc_df["vgs_v"].to_numpy()
    ids_err = dc_df["ids_rel_err"].to_numpy() * 100
    cgs_err = dc_df["cgs_rel_err"].to_numpy() * 100
    ax.plot(vgs, ids_err, "o-", label="|dIds|/Ids (%)")
    ax.plot(vgs, cgs_err, "s-", label="|dCgs|/Cgs (%)")
    ax.axhline(1.0, color="gray", linestyle="--", label="1% criterion")
    ax.set_xlabel("Vgs (V)")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("Model consistency: Python vs netlist")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_validation_report(
    kit: str = "gan_4x25",
    *,
    output_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    rtol: float = 0.01,
) -> ValidationReport:
    """
    Полный отчёт: экстракция + DC-валидация + графики.

    Args:
        kit: Имя набора данных.
        output_dir: Каталог вывода (по умолчанию reports/validation/{kit}).
        data_root: Корень synthetic-данных.
        rtol: Допуск DC-сверки.

    Returns:
        ValidationReport с путями к CSV, MD и PNG.
    """
    root = Path(__file__).resolve().parents[2]
    out = Path(output_dir) if output_dir else root / "reports" / "validation" / kit
    out.mkdir(parents=True, exist_ok=True)

    synth_root = Path(data_root) if data_root else root / "data" / "synthetic"
    result = extract_all(kit, data_root=synth_root, config=ExtractionPipelineConfig(kit=kit))

    ref = gan_4x25_synthetic_reference() if kit == "gan_4x25" else gan_4x25_synthetic_reference()
    ext_df = build_extraction_comparison_table(result, ref)
    ext_df.to_csv(out / "extraction_comparison.csv", index=False)
    (out / "extraction_comparison.md").write_text(
        "# Extraction vs synthetic reference\n\n" + _dataframe_to_markdown(ext_df),
        encoding="utf-8",
    )

    model = extraction_to_compact_model(result)
    val_model = compact_model_for_dc_validation(model)
    gate = run_chapter3_gate(model, rtol=rtol)
    vgs = np.linspace(-3.5, 0.0, 25)
    dc_result = validate_dc_sweep(val_model, vgs, vds_v=4.0, rtol=rtol)
    dc_df = dc_result.table
    dc_df.to_csv(out / "dc_python_vs_netlist.csv", index=False)

    figures: list[Path] = []
    figures.append(_plot_extraction_errors(ext_df, out / "fig_extraction_errors.png"))
    figures.append(_plot_dc_validation(dc_df, out / "fig_dc_ids_cgs.png", vds_v=4.0))
    figures.append(_plot_dc_errors(dc_df, out / "fig_dc_errors.png"))

    summary = {
        "kit": kit,
        "extraction_mean_error_pct": float(ext_df["error_pct"].mean()),
        "extraction_max_error_pct": float(ext_df["error_pct"].max()),
        "dc_validation": gate.summary(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return ValidationReport(
        kit=kit,
        output_dir=out,
        extraction_table=ext_df,
        dc_table=dc_df,
        dc_passed=gate.passed,
        max_ids_err_pct=gate.max_ids_rel_err,
        max_cgs_err_pct=gate.max_cgs_rel_err,
        figure_paths=tuple(figures),
    )
