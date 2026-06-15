"""
Общие fixture для всего test-suite.

Цель: дать каждому тесту воспроизводимые "истинные" параметры
(P_true для round-trip), синтетические сети и pre-built модели.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.core.thermal_params import ThermalParams
from hemt.extraction.traps import TrapParams
from hemt.io.synthetic_sparams import (
    IntrinsicColdFET,
    PadParasitics,
    SyntheticDeembedSet,
    build_synthetic_deembed_set,
)


@pytest.fixture(scope="session")
def freq_grid_hz() -> np.ndarray:
    """Стандартная частотная сетка 0.5–40 ГГц, 201 точка."""
    return np.linspace(0.5e9, 40e9, 201)


@pytest.fixture(scope="session")
def true_intrinsic() -> IntrinsicColdFET:
    """Эталонные intrinsic-ёмкости GaN 4×25 µm для round-trip."""
    return IntrinsicColdFET(cgs_f=230e-15, cgd_f=78e-15, cds_f=42e-15)


@pytest.fixture(scope="session")
def true_pad() -> PadParasitics:
    """Эталонные pad-паразиты, согласованные с synthetic_sparams."""
    return PadParasitics(
        cpg_f=80e-15,
        cpd_f=60e-15,
        cpgd_f=5e-15,
        rg_ohm=1.5,
        rd_ohm=1.2,
        lg_h=45e-12,
        ld_h=35e-12,
    )


@pytest.fixture(scope="session")
def true_parasitics(true_pad: PadParasitics) -> ParasiticElements:
    """ParasiticElements, согласованные с PadParasitics из синтетики."""
    return ParasiticElements(
        rg_ohm=true_pad.rg_ohm,
        rd_ohm=true_pad.rd_ohm,
        rs_ohm=0.0,
        cpg_f=true_pad.cpg_f,
        cpd_f=true_pad.cpd_f,
        cpgd_f=true_pad.cpgd_f,
        lg_total_h=true_pad.lg_h,
        lg_int_h=0.0,
        lg_ext_h=true_pad.lg_h,
        ld_h=true_pad.ld_h,
        f_res_hz=28e9,
    )


@pytest.fixture(scope="session")
def true_traps() -> TrapParams:
    """Эталонные параметры ловушек для синтетики и проверки экстракции."""
    return TrapParams(ec_ev=0.32, nt_m3=7e21, sigma_m2=1.2e-20)


@pytest.fixture(scope="session")
def true_thermal() -> ThermalParams:
    """Эталонная тепловая RC."""
    return ThermalParams(rth_k_per_w=8.5, cth_j_per_k=2.0e-7)


@pytest.fixture
def deembed_set(
    freq_grid_hz: np.ndarray,
    true_pad: PadParasitics,
    true_intrinsic: IntrinsicColdFET,
) -> SyntheticDeembedSet:
    """Синтетический набор open/short/cold-FET/load для каждого теста."""
    return build_synthetic_deembed_set(
        frequency_hz=freq_grid_hz,
        pad=true_pad,
        intrinsic=true_intrinsic,
    )
