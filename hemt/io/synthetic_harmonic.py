"""
Синтетические гармонические данные для тестов экстракции ёмкостей.

Шаг 1.4 — генерация HarmonicTone с известными Cgs, Cgd, Cds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hemt.extraction.capacitance import HarmonicTone, LinearChargeModel

__all__ = [
    "NonlinearCapCoeffs",
    "synthesize_linear_harmonic_tones",
    "synthesize_nonlinear_harmonic_tones",
]


@dataclass(frozen=True)
class NonlinearCapCoeffs:
    """Нелинейная ёмкость: C(V) = C0 * (1 + alpha * |Vac|)."""

    cgs0_f: float
    cgd0_f: float
    cds0_f: float
    alpha_cgs: float = 0.0
    alpha_cgd: float = 0.0


def _omega(freq_hz: float) -> float:
    return 2.0 * np.pi * freq_hz


def synthesize_linear_harmonic_tones(
    model: LinearChargeModel,
    freqs_hz: tuple[float, ...],
    vgs_ac: tuple[complex, ...],
    vds_ac: tuple[complex, ...],
) -> list[HarmonicTone]:
    """
    Синтез тонов по линейной π-модели.

    Ig = jω(Cgs Vg + Cgd(Vg−Vd)), Id = jω(Cds Vd + Cgd(Vd−Vg)).
    """
    if not (len(freqs_hz) == len(vgs_ac) == len(vds_ac)):
        raise ValueError("freqs_hz, vgs_ac, vds_ac must have same length")
    tones: list[HarmonicTone] = []
    cgs, cgd, cds = model.cgs_f, model.cgd_f, model.cds_f
    for f, vg, vd in zip(freqs_hz, vgs_ac, vds_ac):
        w = _omega(f)
        ig = 1j * w * (cgs * vg + cgd * (vg - vd))
        id_ = 1j * w * (cds * vd + cgd * (vd - vg))
        tones.append(HarmonicTone(freq_hz=f, vgs_ac_v=vg, vds_ac_v=vd, ig_ac_a=ig, id_ac_a=id_))
    return tones


def synthesize_nonlinear_harmonic_tones(
    coeffs: NonlinearCapCoeffs,
    freqs_hz: tuple[float, float],
    vgs_ac: tuple[complex, complex],
    vds_ac: tuple[complex, complex],
) -> list[HarmonicTone]:
    """
    Синтез двух тонов с амплитудно-зависимой ёмкостью (для проверки HB-метода).
    """
    tones: list[HarmonicTone] = []
    for f, vg, vd in zip(freqs_hz, vgs_ac, vds_ac):
        w = _omega(f)
        cgs = coeffs.cgs0_f * (1.0 + coeffs.alpha_cgs * abs(vg))
        cgd = coeffs.cgd0_f * (1.0 + coeffs.alpha_cgd * abs(vg))
        cds = coeffs.cds0_f
        ig = 1j * w * (cgs * vg + cgd * (vg - vd))
        id_ = 1j * w * (cds * vd + cgd * (vd - vg))
        tones.append(HarmonicTone(freq_hz=f, vgs_ac_v=vg, vds_ac_v=vd, ig_ac_a=ig, id_ac_a=id_))
    return tones
