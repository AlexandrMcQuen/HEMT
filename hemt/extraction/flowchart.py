"""
Блок-схемы pipeline экстракции — глава 2, шаг 1.7.

Генерация рисунков для диссертации (matplotlib).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

__all__ = [
    "draw_extraction_overview",
    "draw_measurement_branches",
    "save_chapter2_figures",
]


def _box(ax, xy, text, width=2.4, height=0.7, color="#E8F0FE"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        linewidth=1.2,
        edgecolor="#3366CC",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)
    return patch


def _arrow(ax, start, end):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color="#444444",
    )
    ax.add_patch(arr)


def draw_extraction_overview(ax=None, title: str = "Pipeline экстракции HEMT (глава 2)"):
    """
    Общая блок-схема экстракции параметров (шаги 1.1–1.6).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")

    boxes = [
        (0.8, 8.2, "1.1 Тест-структуры\nOpen/Short/Thru/Cold-FET", "#E8F0FE"),
        (4.0, 8.2, "1.2 Деэмбеддинг\nOpen-Short", "#E8F0FE"),
        (7.2, 8.2, "1.3 Паразиты\nRs,Rd,Rg,Cpg,Cpd,Lg", "#FFF3E0"),
        (10.4, 8.2, "1.4 Ёмкости\nCgs,Cgd,Cds", "#FFF3E0"),
        (1.5, 5.8, "1.5 Ловушки\nEc,Nt,σ, τ", "#E8F5E9"),
        (5.5, 5.8, "1.6 Тепло\nRth,Cth", "#E8F5E9"),
        (9.5, 5.8, "Компактная\nмодель HEMT", "#FCE4EC"),
        (4.8, 2.8, "Измерения:\nS-params | pulsed IV | IR", "#F5F5F5"),
    ]

    for x, y, text, color in boxes:
        _box(ax, (x, y), text, width=2.6, height=0.9, color=color)

    _arrow(ax, (3.4, 8.65), (4.0, 8.65))
    _arrow(ax, (6.6, 8.65), (7.2, 8.65))
    _arrow(ax, (9.8, 8.65), (10.4, 8.65))
    _arrow(ax, (2.1, 8.2), (2.1, 6.7))
    _arrow(ax, (2.1, 6.7), (1.5 + 1.3, 6.7))
    _arrow(ax, (8.5, 8.2), (8.5, 6.7))
    _arrow(ax, (8.5, 6.7), (5.5 + 1.3, 6.7))
    _arrow(ax, (11.7, 8.2), (11.7, 6.7))
    _arrow(ax, (11.7, 6.7), (9.5 + 1.3, 6.7))
    _arrow(ax, (3.0, 6.25), (9.5, 6.25))
    _arrow(ax, (10.8, 5.8), (10.8, 3.7))
    _arrow(ax, (6.0, 3.25), (6.0, 5.8))
    _arrow(ax, (6.0, 8.2), (6.0, 3.7))

    legend = [
        mpatches.Patch(color="#E8F0FE", label="СВЧ / структуры"),
        mpatches.Patch(color="#FFF3E0", label="Паразиты и ёмкости"),
        mpatches.Patch(color="#E8F5E9", label="Ловушки и тепло"),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=8)
    return ax


def draw_measurement_branches(ax=None):
    """Детализация ветвей измерений (DC, S-params, гармоники, IR)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Ветви измерений для параметризации", fontsize=12, fontweight="bold")

    _box(ax, (0.5, 4.5), "Cold S-params\n.s2p", color="#E8F0FE")
    _box(ax, (3.5, 4.5), "deembed_open_short\n→ intrinsic Y", color="#E8F0FE")
    _box(ax, (6.8, 4.5), "parasitic_rlc\n+ capacitance", color="#FFF3E0")

    _box(ax, (0.5, 2.3), "Pulsed I-V\ngm(t), Id(t)", color="#E8F5E9")
    _box(ax, (3.5, 2.3), "traps.py\nEc, Nt, σ", color="#E8F5E9")
    _box(ax, (6.8, 2.3), "thermal.py\nRth, Cth", color="#E8F5E9")

    _box(ax, (0.5, 0.3), "HB 2-tone\nгармоники", color="#FFF8E1")
    _box(ax, (3.5, 0.3), "harmonic_cap_extraction\nCgs, Cgd", color="#FFF8E1")

    _arrow(ax, (3.0, 4.95), (3.5, 4.95))
    _arrow(ax, (6.3, 4.95), (6.8, 4.95))
    _arrow(ax, (3.0, 2.75), (3.5, 2.75))
    _arrow(ax, (6.3, 2.75), (6.8, 2.75))
    _arrow(ax, (3.0, 0.75), (3.5, 0.75))

    _box(ax, (9.8, 2.5), "CapacitanceSet\nTrapParams\nThermalParams\nParasiticElements", width=2.0, height=2.2, color="#FCE4EC")
    _arrow(ax, (9.0, 4.95), (9.8, 3.8))
    _arrow(ax, (9.0, 2.75), (9.8, 3.2))
    _arrow(ax, (5.5, 0.75), (9.8, 2.8))
    return ax


def save_chapter2_figures(output_dir: str | Path) -> list[Path]:
    """
    Сохранить блок-схемы в PNG для вставки в диссертацию.

    Returns:
        Список путей к файлам.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig1, ax1 = plt.subplots(figsize=(12, 7))
    draw_extraction_overview(ax1)
    p1 = out / "ch02_pipeline_overview.png"
    fig1.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    paths.append(p1)

    fig2, ax2 = plt.subplots(figsize=(11, 5))
    draw_measurement_branches(ax2)
    p2 = out / "ch02_measurement_branches.png"
    fig2.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    paths.append(p2)

    return paths
