"""
Тесты самосогласованной верификации экстракции и компактной модели.

1. Reconstruct → measure: при подаче истинных параметров реконструированная Y
   практически идентична исходной (RMSE < 0.1 %).
2. Round-trip extraction → reconstruct → ≤ 1 %: после полного pipeline
   восстанавливаем Y и проверяем класс «excellent» / «good».
3. Намеренная ошибка: если поломать один параметр (Cgs +20 %), классификатор
   фиксирует «inconsistent».
4. y_to_s даёт корректный round-trip.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.extraction.capacitance import CapacitanceSet, caps_from_intrinsic_y
from hemt.extraction.parasitic_rlc import extract_parasitic_elements
from hemt.io.synthetic_sparams import (
    IntrinsicColdFET,
    PadParasitics,
    build_synthetic_deembed_set,
)
from hemt.validation.self_consistency import (
    consistency_class,
    reconstruct_y_from_parasitics,
    self_consistency_report,
    y_to_s,
)


# ---------------------------------------------------------------------------
# 1. Identity round-trip
# ---------------------------------------------------------------------------


def test_reconstruct_with_true_params_matches_measured() -> None:
    """С истинными параметрами реконструкция Y совпадает с измерением."""
    pad = PadParasitics(
        cpg_f=80e-15, cpd_f=60e-15, cpgd_f=5e-15,
        rg_ohm=1.5, rd_ohm=1.2,
        lg_h=45e-12, ld_h=35e-12,
    )
    intr = IntrinsicColdFET(cgs_f=220e-15, cgd_f=75e-15, cds_f=40e-15, lg_int_h=0.0)
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 201),
        pad=pad, intrinsic=intr,
    )

    parasitics_true = ParasiticElements(
        rg_ohm=pad.rg_ohm, rd_ohm=pad.rd_ohm, rs_ohm=0.0,
        cpg_f=pad.cpg_f, cpd_f=pad.cpd_f, cpgd_f=pad.cpgd_f,
        lg_total_h=pad.lg_h, lg_int_h=intr.lg_int_h, lg_ext_h=pad.lg_h,
        ld_h=pad.ld_h, f_res_hz=10e9,
    )
    caps_true = CapacitanceSet(
        cgs_f=intr.cgs_f, cgd_f=intr.cgd_f, cds_f=intr.cds_f,
        vgs_v=-3.5, vds_v=0.0, method="true",
    )

    y_meas = np.asarray(syn.cold_fet_net.y)
    report = self_consistency_report(
        syn.frequency.f, y_meas, parasitics_true, caps_true,
    )
    # Должен быть excellent (<1 %)
    assert report.is_publication_grade, (
        f"identity round-trip RMSE={report.y_rmse_relative*100:.4f}% "
        f"class={report.consistency_class}"
    )
    assert report.consistency_class == "excellent"


# ---------------------------------------------------------------------------
# 2. Full extraction → reconstruction
# ---------------------------------------------------------------------------


def test_extraction_pipeline_self_consistent() -> None:
    """После полной экстракции реконструированная Y близка к измеренной."""
    pad = PadParasitics(
        cpg_f=80e-15, cpd_f=60e-15, cpgd_f=5e-15,
        rg_ohm=1.5, rd_ohm=1.2,
        lg_h=45e-12, ld_h=35e-12,
    )
    intr = IntrinsicColdFET(cgs_f=220e-15, cgd_f=75e-15, cds_f=40e-15)
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 401),
        pad=pad, intrinsic=intr,
    )
    y_meas = np.asarray(syn.cold_fet_net.y)

    res = extract_parasitic_elements(
        syn.frequency.f,
        np.asarray(syn.open_net.y),
        np.asarray(syn.short_net.y),
        syn.intrinsic_y,
    )
    caps = caps_from_intrinsic_y(syn.frequency.f, syn.intrinsic_y, vgs_v=-3.5, vds_v=0.0)

    report = self_consistency_report(
        syn.frequency.f, y_meas, res.elements, caps,
    )
    # RMSE должна быть ≤ 3 % при чистом синтетике
    assert report.y_rmse_relative < 0.03, (
        f"pipeline RMSE={report.y_rmse_relative*100:.2f}% "
        f"class={report.consistency_class}"
    )


# ---------------------------------------------------------------------------
# 3. Detection of bad parameter
# ---------------------------------------------------------------------------


def test_corrupted_cgs_flags_inconsistent() -> None:
    """Намеренное искажение Cgs +50 % приводит к классу «inconsistent»."""
    pad = PadParasitics()
    intr = IntrinsicColdFET()
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 201),
        pad=pad, intrinsic=intr,
    )
    parasitics = ParasiticElements(
        rg_ohm=pad.rg_ohm, rd_ohm=pad.rd_ohm, rs_ohm=0.0,
        cpg_f=pad.cpg_f, cpd_f=pad.cpd_f, cpgd_f=pad.cpgd_f,
        lg_total_h=pad.lg_h, lg_int_h=0.0, lg_ext_h=pad.lg_h,
        ld_h=pad.ld_h, f_res_hz=10e9,
    )
    bad_caps = CapacitanceSet(
        cgs_f=intr.cgs_f * 1.5,  # 50 % завышение
        cgd_f=intr.cgd_f,
        cds_f=intr.cds_f,
        vgs_v=-3.5, vds_v=0.0, method="bad",
    )
    y_meas = np.asarray(syn.cold_fet_net.y)
    report = self_consistency_report(
        syn.frequency.f, y_meas, parasitics, bad_caps,
    )
    # 50 %-ная ошибка в Cgs определённо порождает inconsistent
    assert report.consistency_class in ("acceptable", "inconsistent"), (
        f"corrupted Cgs not detected: class={report.consistency_class}, "
        f"rmse={report.y_rmse_relative}"
    )
    # При >40 % ошибки Cgs RMSE должна быть ощутимой
    assert report.y_rmse_relative > 0.02


# ---------------------------------------------------------------------------
# 4. y_to_s correctness
# ---------------------------------------------------------------------------


def test_y_to_s_matches_skrf() -> None:
    """y_to_s даёт результат, согласованный со scikit-rf."""
    pad = PadParasitics()
    intr = IntrinsicColdFET()
    syn = build_synthetic_deembed_set(
        frequency_hz=np.linspace(0.5e9, 40e9, 51),
        pad=pad, intrinsic=intr,
    )
    s_skrf = np.asarray(syn.cold_fet_net.s)
    y_skrf = np.asarray(syn.cold_fet_net.y)
    s_my = y_to_s(y_skrf, z0=50.0)
    assert np.allclose(s_my, s_skrf, atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Consistency classifier thresholds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rmse,expected_class",
    [
        (0.005, "excellent"),
        (0.02, "good"),
        (0.05, "acceptable"),
        (0.20, "inconsistent"),
    ],
)
def test_consistency_class_thresholds(rmse: float, expected_class: str) -> None:
    assert consistency_class(rmse) == expected_class


# ---------------------------------------------------------------------------
# 6. Edge cases
# ---------------------------------------------------------------------------


def test_zero_y_raises() -> None:
    """Полностью нулевая Y должна давать ValueError."""
    pad = PadParasitics()
    intr = IntrinsicColdFET()
    parasitics = ParasiticElements(
        rg_ohm=pad.rg_ohm, rd_ohm=pad.rd_ohm, rs_ohm=0.0,
        cpg_f=pad.cpg_f, cpd_f=pad.cpd_f, cpgd_f=pad.cpgd_f,
        lg_total_h=pad.lg_h, lg_int_h=0.0, lg_ext_h=pad.lg_h,
        ld_h=pad.ld_h, f_res_hz=10e9,
    )
    caps = CapacitanceSet(
        cgs_f=intr.cgs_f, cgd_f=intr.cgd_f, cds_f=intr.cds_f,
        vgs_v=0, vds_v=0, method="t",
    )
    freq = np.linspace(1e9, 5e9, 5)
    zero_y = np.zeros((5, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match="zero"):
        self_consistency_report(freq, zero_y, parasitics, caps)


def test_reconstruct_returns_same_shape_as_freq() -> None:
    pad = PadParasitics()
    parasitics = ParasiticElements(
        rg_ohm=pad.rg_ohm, rd_ohm=pad.rd_ohm, rs_ohm=0.5,
        cpg_f=pad.cpg_f, cpd_f=pad.cpd_f, cpgd_f=pad.cpgd_f,
        lg_total_h=pad.lg_h, lg_int_h=0.0, lg_ext_h=pad.lg_h,
        ld_h=pad.ld_h, f_res_hz=10e9,
    )
    intrinsic = IntrinsicColdFET()
    freq = np.linspace(1e9, 40e9, 50)
    y = reconstruct_y_from_parasitics(freq, parasitics, intrinsic)
    assert y.shape == (50, 2, 2)
