"""
Сборка PowerPoint для аттестации из слайдов и figures/.

    pip install python-pptx
    python scripts/reports/build_attestation_pptx.py

Выход: docs/attestation/attestation_semester.pptx
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from hemt.paths import project_root

FIG = project_root() / "docs" / "attestation" / "figures"
OUT = project_root() / "docs" / "attestation" / "attestation_semester.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN = Inches(0.45)


def _blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _title(slide, text: str, *, subtitle: str | None = None, size: int = 32) -> None:
    box = slide.shapes.add_textbox(MARGIN, Inches(0.35), SLIDE_W - 2 * MARGIN, Inches(1.2))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
    if subtitle:
        sub = slide.shapes.add_textbox(MARGIN, Inches(1.55), SLIDE_W - 2 * MARGIN, Inches(0.6))
        sp = sub.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(18)
        sp.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def _bullets(slide, items: list[str], left=Inches(0.7), top=Inches(1.8), width=Inches(5.8), size=20):
    box = slide.shapes.add_textbox(left, top, width, Inches(5.0))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(size)
        p.space_after = Pt(8)


def _caption(slide, text: str, top=Inches(6.85)):
    box = slide.shapes.add_textbox(MARGIN, top, SLIDE_W - 2 * MARGIN, Inches(0.45))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(14)
    p.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def _render_formula_png(lines: list[str], title: str | None = None) -> bytes:
    """Рендер формул matplotlib → PNG bytes."""
    plt.switch_backend("Agg")
    fig_h = 4.2 if title else 3.8
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.axis("off")
    y = 0.92
    if title:
        ax.text(0.02, y, title, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")
        y -= 0.12
    for line in lines:
        ax.text(0.04, y, line, transform=ax.transAxes, fontsize=17, va="top")
        y -= 0.17
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _image(slide, path: Path, *, top=Inches(1.5), height=Inches(5.3)):
    if not path.is_file():
        _bullets(slide, [f"[нет файла: {path.name}]"])
        return
    left = MARGIN
    width = SLIDE_W - 2 * MARGIN
    slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def _formula_slide(slide, lines: list[str], title: str | None = None, top=Inches(1.35)):
    png = _render_formula_png(lines, title)
    slide.shapes.add_picture(io.BytesIO(png), MARGIN, top, width=SLIDE_W - 2 * MARGIN)


def build() -> Path:
    if not FIG.is_dir():
        raise FileNotFoundError(f"Сначала: python scripts/reports/build_attestation_assets.py\nНет {FIG}")

    from hemt.extraction.flowchart import save_chapter2_figures

    save_chapter2_figures(FIG)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # 1 — титул
    s = _blank(prs)
    box = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.5), Inches(3.5))
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = "Разработка SPICE-моделей GaN HEMT\nи методов экстракции параметров"
    p.font.size = Pt(36)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph()
    p2.text = "Отчёт за семестр · аттестация"
    p2.font.size = Pt(22)
    p2.alignment = PP_ALIGN.CENTER
    p3 = tf.add_paragraph()
    p3.text = "HEMT Toolkit  ·  115 тестов  ·  MVSG-HV"
    p3.font.size = Pt(18)
    p3.alignment = PP_ALIGN.CENTER

    # 2 — было / стало
    s = _blank(prs)
    _title(s, "Прошлый семестр → этот семестр", size=28)
    _bullets(
        s,
        ["Было:", "UI: графики измерений", "Ручная подгонка параметров", "Конфликт с физикой", "Нет формальной экстракции"],
        left=Inches(0.7),
        top=Inches(1.7),
        width=Inches(5.5),
    )
    _bullets(
        s,
        ["Стало:", "Физически обоснованная модель", "Автоматическая экстракция", "Верификация на MVSG-HV", "Цикл до AWR Microwave Office"],
        left=Inches(7.0),
        top=Inches(1.7),
        width=Inches(5.5),
    )

    # 3 — pipeline
    s = _blank(prs)
    _title(s, "Полный цикл проекта", size=28)
    _image(s, FIG / "full_cycle_pipeline.png", top=Inches(1.55), height=Inches(5.5))

    # 4 — структура модели
    s = _blank(prs)
    _title(s, "Структура компактной модели", size=28)
    _formula_slide(
        s,
        [
            r"DC:  $I_{ds}(V_{gs}, V_{ds}, T)$ — подпорог, DIBL, $\lambda$, насыщение, $T$",
            r"Заряды:  $W(V_{gs}, V_{ds}) \rightarrow Q_g, Q_d, C_{ij}$  (симметрия Максвелла)",
            r"Паразиты:  $R_s, R_d, R_g, L_{g,int}, L_{g,ext}, C_{pg}, C_{pd}$",
            r"Динамика:  ловушки $N_t(\tau)$, тепло Foster $R_i$–$C_i$",
        ],
    )

    # 5 — Ids
    s = _blank(prs)
    _title(s, "Ток стока (расширенная DC-модель)", size=28)
    _formula_slide(
        s,
        [
            r"$I_{ds} = I_{dss}(T)\cdot f_g(V_{ov})\cdot f_d(V_{ds})\cdot (1+\lambda V_{ds})$",
            r"$V_{th,eff} = V_{th}(T_{ref}) + K_t(T-T_{ref}) - \eta V_{ds}$",
            r"$V_{ov,eff} = n V_T \ln\left(1 + e^{V_{ov}/(nV_T)}\right)$",
            r"$f_d = \tanh\left(V_{ds}/V_{knee}\right)$",
        ],
    )

    # 6 — заряды
    s = _blank(prs)
    _title(s, "Зарядовая модель через коэнергию", size=28)
    _formula_slide(
        s,
        [
            r"$W(V_{gs}, V_{ds}) = W_0 \cdot \phi(V_{gs})\cdot \psi(V_{ds})$",
            r"$Q_g = \partial W/\partial V_{gs}, \quad C_{gs} = \partial^2 W/\partial V_{gs}^2, \quad C_{gd} = -\partial^2 W/(\partial V_{gs}\partial V_{ds})$",
            r"$\partial C_{gs}/\partial V_{ds} = \partial C_{gd}/\partial V_{gs}$  (симметрия Максвелла)",
        ],
    )

    # 7 — maxwell
    s = _blank(prs)
    _title(s, "Симметрия Максвелла", size=28)
    _image(s, FIG / "maxwell_symmetry.png", top=Inches(1.45), height=Inches(5.2))
    _caption(s, "Невязка |C_gd − C_dg| < 10⁻³⁰ Ф — 12 автотестов")

    # 8 — dambrine
    s = _blank(prs)
    _title(s, "Экстракция R_s (Dambrine + самосогласование)", size=26)
    _formula_slide(
        s,
        [
            r"$Z_{22} \approx R_s + R_{ch}(I_g)/2, \quad R_{ch} = (V_{GS,knee}-V_{GS})/I_d$",
            r"Режим: cold-FET, $V_{gs} > V_{bi}$, $V_{ds}=0$, S-параметры после деэмбеддинга",
        ],
    )

    # 9 — traps thermal
    s = _blank(prs)
    _title(s, "Ловушки и тепло", size=28)
    _formula_slide(
        s,
        [
            r"$g_m(t) = g_{m0} + \sum_k \Delta g_k \, e^{-t/\tau_k}$",
            r"$\|Ax-b\|_2^2 + \alpha\|Lx\|_2^2 \rightarrow \min$  при  $x \geq 0$  (NNLS + Тихонов)",
            r"$\Delta T(t) = \sum_i R_{th,i}\left(1-e^{-t/\tau_i}\right) P_{diss}$",
        ],
    )

    # 10–12 — схемы
    for title, fname in (
        ("Pipeline экстракции", "ch02_pipeline_overview.png"),
        ("Какие измерения нужны", "ch02_measurement_branches.png"),
        ("Учтённые эффекты и режимы", "effects_modes_table.png"),
    ):
        s = _blank(prs)
        _title(s, title, size=28)
        _image(s, FIG / fname, top=Inches(1.45), height=Inches(5.3))
        if fname == "effects_modes_table.png":
            _caption(s, "Малый сигнал: g_m, C_ij  ·  Большой сигнал: I_ds(V), тепло, ловушки")

    # 13 — MVSG stats
    s = _blank(prs)
    _title(s, "Верификация: MVSG-HV (nanoHUB)", size=28)
    _bullets(
        s,
        [
            "2517 точек, 3 температуры: −20 / +25 / +100 °C",
            "V_th = −3,65 В (эталон −3,9 В)",
            "RMSE по log₁₀ I_d: 0,051 → ~12,5% относительная ошибка",
            "DOI: 10.4231/D3086365H",
        ],
        top=Inches(2.0),
        width=Inches(11.0),
        size=24,
    )

    # 14–17 — графики MVSG
    for title, fname in (
        ("Id(Vgs), T = 25 °C", "mvsg_iv_vgs_25c.png"),
        ("Id(Vds), T = 25 °C", "mvsg_iv_vds_25c.png"),
        ("Температурная зависимость", "mvsg_temperature_iv.png"),
        ("Точность по температурам", "mvsg_rmse_temperature.png"),
    ):
        s = _blank(prs)
        _title(s, title, size=28)
        _image(s, FIG / fname, top=Inches(1.45), height=Inches(5.4))

    # 18 — AWR
    s = _blank(prs)
    _title(s, "Экспорт в AWR", size=28)
    _bullets(
        s,
        [
            "hemt-extract awr-build",
            "→ HEMT_MVSG_HV.subckt + JSON параметров + инструкция импорта",
            "Синтетика + TCAD: round-trip тесты деэмбеддинга и экстракции",
        ],
        top=Inches(2.2),
        width=Inches(11.0),
        size=26,
    )

    # 19 — итог
    s = _blank(prs)
    _title(s, "Итог семестра", size=28)
    _bullets(
        s,
        [
            "6 научных новизн (формулы + алгоритмы экстракции)",
            "Автоматический pipeline вместо ручной подгонки",
            "Внешняя верификация на публичных данных",
            "Готовность к интеграции с TCAD и AWR",
        ],
        top=Inches(2.0),
        width=Inches(11.0),
        size=24,
    )

    # 20 — финал
    s = _blank(prs)
    box = s.shapes.add_textbox(Inches(2), Inches(2.8), Inches(9.3), Inches(2))
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = "Спасибо за внимание"
    p.font.size = Pt(44)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph()
    p2.text = "Вопросы"
    p2.font.size = Pt(24)
    p2.alignment = PP_ALIGN.CENTER

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"OK: {path}")
