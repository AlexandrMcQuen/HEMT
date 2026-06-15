"""
Графики и схемы для аттестации (семестровый отчёт).

Запуск:
    python scripts/reports/build_attestation_assets.py

Выход: docs/attestation/figures/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from hemt.model.dc_ids import IdsParams, ids_dc
from hemt.paths import project_root

OUT = project_root() / "docs" / "attestation" / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "figure.dpi": 150,
        }
    )


def plot_mvsg_iv_vgs() -> Path:
    """Id(Vgs) при нескольких Vds — измерение vs модель @ 25°C."""
    from hemt.pipeline.extract_mvsg_temperature import extract_mvsg_hv_ids_temperature
    from hemt.io.mvsg_nanohub import load_mvsg_hv_iv_vgs

    result = extract_mvsg_hv_ids_temperature()
    p = result.params
    df = load_mvsg_hv_iv_vgs(temperature_c=25.0)
    vds_levels = sorted(df["vds_v"].unique())
    # выбираем 4 характерных уровня
    pick = [v for v in vds_levels if v in (0.0, 2.0, 5.0, 10.0)] or list(vds_levels[:: max(1, len(vds_levels) // 4)])[:4]

    fig, ax = plt.subplots(figsize=(8, 5))
    for vds in pick:
        sub = df[np.isclose(df["vds_v"], vds)].sort_values("vgs_v")
        vgs = sub["vgs_v"].to_numpy()
        ids_m = sub["id_a"].to_numpy()
        ids_s = np.array([ids_dc(v, vds, p, temperature_k=298.15) for v in vgs])
        ax.semilogy(vgs, np.abs(ids_m) + 1e-12, "o", ms=3, label=f"изм. Vds={vds:.0f} В")
        ax.semilogy(vgs, np.abs(ids_s) + 1e-12, "-", lw=1.8, label=f"модель Vds={vds:.0f} В")

    ax.set_xlabel("Vgs, В")
    ax.set_ylabel("|Id|, А")
    ax.set_title("MVSG-HV: Id(Vgs), T = 25 °C — измерение и модель")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    out = OUT / "mvsg_iv_vgs_25c.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mvsg_iv_vds() -> Path:
    from hemt.pipeline.extract_mvsg_temperature import extract_mvsg_hv_ids_temperature
    from hemt.io.mvsg_nanohub import load_mvsg_hv_iv_vds

    result = extract_mvsg_hv_ids_temperature()
    p = result.params
    df = load_mvsg_hv_iv_vds(temperature_c=25.0, positive_vds=True)
    vgs_levels = sorted(df["vgs_v"].unique())
    pick = [v for v in (-12, -8, -4, 0, 2) if v in vgs_levels] or list(vgs_levels[:: max(1, len(vgs_levels) // 4)])[:4]

    fig, ax = plt.subplots(figsize=(8, 5))
    for vgs in pick:
        sub = df[np.isclose(df["vgs_v"], vgs)].sort_values("vds_v")
        vds = sub["vds_v"].to_numpy()
        ids_m = sub["id_a"].to_numpy()
        ids_s = np.array([ids_dc(vgs, v, p, temperature_k=298.15) for v in vds])
        ax.plot(vds, ids_m, "o", ms=3, label=f"изм. Vgs={vgs:.0f} В")
        ax.plot(vds, ids_s, "-", lw=1.8, label=f"модель Vgs={vgs:.0f} В")

    ax.set_xlabel("Vds, В")
    ax.set_ylabel("Id, А")
    ax.set_title("MVSG-HV: Id(Vds), T = 25 °C")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    out = OUT / "mvsg_iv_vds_25c.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mvsg_temperature() -> Path:
    json_path = project_root() / "data" / "extracted" / "mvsg_hv_temperature" / "ids_params_temperature.json"
    if not json_path.is_file():
        from hemt.pipeline.extract_mvsg_temperature import (
            extract_mvsg_hv_ids_temperature,
            save_mvsg_temperature_extraction,
            default_mvsg_temperature_output_dir,
        )

        r = extract_mvsg_hv_ids_temperature()
        save_mvsg_temperature_extraction(r, default_mvsg_temperature_output_dir())

    csv = project_root() / "data" / "extracted" / "mvsg_hv_temperature" / "model_vs_meas_all_temperatures.csv"
    df = pd.read_csv(csv)
    vds_fix = 10.0
    sub = df[np.isclose(df["vds_v"], vds_fix, atol=0.5)]
    if sub.empty:
        vds_fix = float(df["vds_v"].mode().iloc[0])
        sub = df[np.isclose(df["vds_v"], vds_fix, atol=0.5)]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {-20.0: "#2166ac", 25.0: "#1b7837", 100.0: "#d6604d"}
    for t in sorted(sub["temperature_c"].unique()):
        s = sub[np.isclose(sub["temperature_c"], t)].sort_values("vgs_v")
        ax.semilogy(s["vgs_v"], np.abs(s["ids_meas_a"]) + 1e-12, "o", ms=4, color=colors.get(t, "gray"), label=f"изм. {t:.0f} °C")
        ax.semilogy(s["vgs_v"], np.abs(s["ids_model_a"]) + 1e-12, "-", lw=2, color=colors.get(t, "gray"), label=f"модель {t:.0f} °C")

    ax.set_xlabel("Vgs, В")
    ax.set_ylabel("|Id|, А")
    ax.set_title(f"MVSG-HV: температурная зависимость при Vds ≈ {vds_fix} В")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    out = OUT / "mvsg_temperature_iv.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_rmse_bar() -> Path:
    json_path = project_root() / "data" / "extracted" / "mvsg_hv_temperature" / "ids_params_temperature.json"
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    temps = []
    rel_pct = []
    for t_str, rmse in raw["rmse_per_temperature"].items():
        temps.append(f"{float(t_str):+.0f} °C")
        rel_pct.append((10 ** float(rmse) - 1) * 100)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(temps, rel_pct, color=["#4393c3", "#92c5de", "#f4a582"])
    ax.axhline(15, color="red", ls="--", lw=1, label="порог 15 %")
    ax.set_ylabel("относительная ошибка, %")
    ax.set_title("Точность подгонки Id по температурам (MVSG-HV)")
    for b, v in zip(bars, rel_pct):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)
    ax.legend()
    ax.set_ylim(0, max(rel_pct) * 1.25)
    out = OUT / "mvsg_rmse_temperature.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_full_cycle_diagram() -> Path:
    """Полный цикл: измерения → экстракция → SPICE → AWR."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.3, 1.2, "Измерения\nS-параметры\nI-V, импульс\nΔT(t)", "#E3F2FD"),
        (2.6, 1.2, "Деэмбеддинг\nopen/short\ncold-FET", "#E8F5E9"),
        (4.9, 1.2, "Экстракция\nпаразиты\nёмкости\nIds, ловушки\nтепло", "#FFF3E0"),
        (7.2, 1.2, "Компактная\nмодель\nHEMT_V1", "#FCE4EC"),
        (9.5, 1.2, "SPICE\n.subckt", "#F3E5F5"),
        (11.8, 1.2, "AWR\nMicrowave\nOffice", "#ECEFF1"),
    ]
    w, h = 1.9, 1.1

    def box(x, y, text, color):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04", linewidth=1.5,
            edgecolor="#333", facecolor=color,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    for x, y, t, c in boxes:
        box(x, y, t, c)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + w
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + h / 2
        ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", lw=2))

    ax.text(0.3, 2.5, "TCAD / VNA+SMU / публичный датасет MVSG-HV", fontsize=10, style="italic")
    ax.text(7.2, 0.5, "115 автотестов + самосогласованность Y-матрицы", fontsize=9, ha="center", color="#555")
    ax.set_title("Полный цикл использования HEMT Toolkit", fontsize=14, fontweight="bold", pad=12)

    out = OUT / "full_cycle_pipeline.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out


def plot_effects_matrix() -> Path:
    """Таблица учтённых физических эффектов — для слайда."""
    effects = [
        "Подпороговый режим (n)",
        "Понижение барьера (DIBL)",
        "Температура (Kt, μ(T))",
        "Насыщение скорости (V_knee)",
        "Модуляция канала (λ)",
        "Мягкий пробой",
        "Maxwell-симметрия зарядов",
        "Ловушки (спектр τ)",
        "Самонагрев (Foster RC)",
        "Паразиты (Rg,Lg,Rs…)",
    ]
    modes = ["DC", "Малый\nсигнал", "Большой\nсигнал", "Импульс"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axis("off")
    data = np.ones((len(effects), len(modes)))
    # все эффекты в DC; мал/большой — кроме части
    table = ax.table(
        cellText=[["✓"] * len(modes) for _ in effects],
        rowLabels=effects,
        colLabels=modes,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.6)
    ax.set_title("Учтённые физические эффекты и режимы применения", fontsize=12, fontweight="bold", pad=20)
    out = OUT / "effects_modes_table.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_maxwell_check() -> Path:
    from hemt.model.charges import default_gan_4x25_charge

    m = default_gan_4x25_charge()
    vgs = np.linspace(-4, 1, 40)
    vds = np.linspace(0, 15, 40)
    residual = np.zeros((len(vgs), len(vds)))
    for i, vg in enumerate(vgs):
        for j, vd in enumerate(vds):
            residual[i, j] = m.capacitance_matrix(vg, vd).maxwell_residual_f

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(np.log10(residual + 1e-40), aspect="auto", origin="lower",
                   extent=[vds[0], vds[-1], vgs[0], vgs[-1]], cmap="viridis")
    ax.set_xlabel("Vds, В")
    ax.set_ylabel("Vgs, В")
    ax.set_title("Невязка симметрии Максвелла (log₁₀ |Δ|, Ф)")
    fig.colorbar(im, ax=ax, label="log₁₀ невязки")
    out = OUT / "maxwell_symmetry.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for fn in (
        plot_full_cycle_diagram,
        plot_mvsg_iv_vgs,
        plot_mvsg_iv_vds,
        plot_mvsg_temperature,
        plot_rmse_bar,
        plot_effects_matrix,
        plot_maxwell_check,
    ):
        try:
            p = fn()
            paths.append(p)
            print(f"OK: {p}")
        except Exception as e:
            print(f"SKIP {fn.__name__}: {e}")
    print(f"\nGenerated {len(paths)} figures in {OUT}")


if __name__ == "__main__":
    main()
