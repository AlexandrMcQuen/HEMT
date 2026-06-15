"""
Тесты расширенной DC-модели Ids (subthreshold, DIBL, Kt, breakdown).

Проверяется:
1. Subthreshold slope ≈ n·V_T·ln(10) при низких Vov.
2. DIBL: Vth(Vds) монотонно падает.
3. Температурная зависимость: Vth(T) = Vth_ref + Kt·ΔT; Idss ∝ T^(-ζ).
4. Mobility degradation: gm уменьшается при больших Vgs.
5. Soft breakdown: Ids экспоненциально растёт при Vds > Vbr.
6. Backward compat: при подавленных эффектах модель близка к старой.
7. Аналитические производные = численные.
"""

from __future__ import annotations

import numpy as np
import pytest

from hemt.model.dc_ids import (
    IdsParams,
    IdsModel,
    default_gan_4x25_ids,
    gds_dc,
    gm_dc,
    ids_dc,
    thermal_voltage,
    vth_effective,
)


# ---------------------------------------------------------------------------
# 1. Subthreshold slope
# ---------------------------------------------------------------------------


def test_subthreshold_slope_matches_n_vt() -> None:
    """SS = log10(I_d2/I_d1)/(V_g2-V_g1) ≈ 1/(n·V_T·ln10)."""
    n_sub = 1.4
    params = IdsParams(
        vth_v=-2.5,
        idss_a=0.5,
        n_sub=n_sub,
        vsoft_v=1e-4,  # очень малый, чтобы не маскировать exp-tail
        dibl_eta=0.0,
        theta_mob=0.0,
        kt_v_per_k=0.0,
        mu_temp_exponent=0.0,
        vbr_v=float("inf"),
    )
    v_t = thermal_voltage(300.0)
    ss_target_v_per_dec = n_sub * v_t * np.log(10.0)

    vgs = np.linspace(-3.5, -3.1, 5)
    ids_arr = ids_dc(vgs, 5.0, params, temperature_k=300.0)
    # Линейная подгонка log10(Id) vs Vgs
    log_id = np.log10(ids_arr)
    slope, _ = np.polyfit(vgs, log_id, 1)  # decades per V
    ss_v_per_dec = 1.0 / slope
    rel = abs(ss_v_per_dec - ss_target_v_per_dec) / ss_target_v_per_dec
    assert rel < 0.10, (
        f"Subthreshold slope {ss_v_per_dec*1000:.1f} mV/dec vs target "
        f"{ss_target_v_per_dec*1000:.1f} mV/dec, error {rel*100:.1f}%"
    )


# ---------------------------------------------------------------------------
# 2. DIBL
# ---------------------------------------------------------------------------


def test_dibl_lowers_vth_with_vds() -> None:
    """Vth_eff(Vds=20) − Vth_eff(Vds=0) = −η·20 = −0.4 (для η=0.02)."""
    params = IdsParams(vth_v=-2.5, idss_a=0.5, dibl_eta=0.02)
    vth_low = float(vth_effective(0.0, params))
    vth_high = float(vth_effective(20.0, params))
    assert abs(vth_low - vth_high - 0.4) < 1e-6


def test_dibl_increases_subthreshold_current() -> None:
    """При DIBL > 0 ток в подпороге растёт с Vds (горб I-V в saturation)."""
    params = IdsParams(
        vth_v=-2.5, idss_a=0.5, dibl_eta=0.05,
        vsoft_v=1e-4, theta_mob=0.0,
    )
    i_low = float(ids_dc(-2.7, 2.0, params))
    i_high = float(ids_dc(-2.7, 20.0, params))
    assert i_high > i_low * 1.1  # видимый рост


# ---------------------------------------------------------------------------
# 3. Температурная зависимость
# ---------------------------------------------------------------------------


def test_vth_temperature_coefficient() -> None:
    """Vth(T) = Vth_ref + Kt·(T−T_ref)."""
    kt = -1.5e-3
    params = IdsParams(
        vth_v=-2.5, idss_a=0.5, kt_v_per_k=kt, t_ref_k=300.0,
        dibl_eta=0.0,
    )
    vth_300 = float(vth_effective(0.0, params, temperature_k=300.0))
    vth_400 = float(vth_effective(0.0, params, temperature_k=400.0))
    expected = -2.5 + kt * 100.0
    assert abs(vth_400 - expected) < 1e-6
    assert abs(vth_300 - (-2.5)) < 1e-6


def test_idss_decreases_with_temperature() -> None:
    """Idss(T)/Idss(T_ref) ≈ (T_ref/T)^ζ для μ(T) ∝ T^(-ζ)."""
    params = IdsParams(
        vth_v=-2.5, idss_a=1.0, mu_temp_exponent=1.5,
        dibl_eta=0.0, theta_mob=0.0, kt_v_per_k=0.0,
    )
    # Берём strong-bias точку, где fg≈1
    i_300 = float(ids_dc(0.0, 10.0, params, temperature_k=300.0))
    i_400 = float(ids_dc(0.0, 10.0, params, temperature_k=400.0))
    ratio = i_400 / i_300
    expected = (300.0 / 400.0) ** 1.5
    assert abs(ratio - expected) / expected < 0.05


# ---------------------------------------------------------------------------
# 4. Mobility degradation
# ---------------------------------------------------------------------------


def test_theta_mobility_reduces_gm_at_high_vgs() -> None:
    """gm должен снижаться при больших Vgs (gm-roll-off)."""
    params_with = IdsParams(vth_v=-2.5, idss_a=0.5, theta_mob=0.5)
    params_without = IdsParams(vth_v=-2.5, idss_a=0.5, theta_mob=0.0)
    vgs_high = 1.0
    vds = 10.0
    gm_with = float(gm_dc(vgs_high, vds, params_with))
    gm_without = float(gm_dc(vgs_high, vds, params_without))
    assert gm_with < gm_without * 0.85


# ---------------------------------------------------------------------------
# 5. Soft breakdown
# ---------------------------------------------------------------------------


def test_breakdown_increases_current_above_vbr() -> None:
    """При Vds > Vbr ток должен заметно превысить экстраполяцию модели."""
    vbr = 50.0
    params_br = IdsParams(
        vth_v=-2.5, idss_a=0.5, vbr_v=vbr, breakdown_alpha=0.3,
        lambda_vds=0.005,
    )
    params_no_br = IdsParams(
        vth_v=-2.5, idss_a=0.5, vbr_v=float("inf"),
        lambda_vds=0.005,
    )
    vds_above = 80.0
    i_with = float(ids_dc(-1.0, vds_above, params_br))
    i_without = float(ids_dc(-1.0, vds_above, params_no_br))
    assert i_with > 2.0 * i_without


# ---------------------------------------------------------------------------
# 6. Backward compatibility (legacy-like behavior)
# ---------------------------------------------------------------------------


def test_disabled_extensions_recover_simple_model() -> None:
    """С нулевыми расширениями модель ведёт себя плавно и положительно."""
    params = IdsParams(
        vth_v=-2.5, idss_a=0.5,
        n_sub=1.0, dibl_eta=0.0, theta_mob=0.0, kt_v_per_k=0.0,
        mu_temp_exponent=0.0, vbr_v=float("inf"),
        vsoft_v=0.05,
    )
    # Должно быть гладко возрастающим Ids(Vds) и Ids(Vgs)
    vgs_arr = np.linspace(-2.0, 1.0, 10)
    vds_arr = np.linspace(0.5, 15.0, 10)
    ids_vgs = ids_dc(vgs_arr, 10.0, params)
    ids_vds = ids_dc(0.0, vds_arr, params)
    assert np.all(ids_vgs > 0)
    assert np.all(np.diff(ids_vgs) > 0)
    assert np.all(np.diff(ids_vds) > 0)


# ---------------------------------------------------------------------------
# 7. Analytical derivatives = numerical
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vgs,vds", [(-2.0, 5.0), (-1.5, 10.0), (-0.5, 15.0)])
def test_gm_analytical_matches_numerical(vgs: float, vds: float) -> None:
    """gm_dc analytic == central difference."""
    params = IdsParams(
        vth_v=-2.5, idss_a=0.5,
        dibl_eta=0.02, theta_mob=0.05, kt_v_per_k=-5e-4,
        n_sub=1.3, vsoft_v=0.01,
    )
    dv = 1e-4
    gm_an = float(gm_dc(vgs, vds, params))
    gm_num = (
        float(ids_dc(vgs + dv, vds, params)) - float(ids_dc(vgs - dv, vds, params))
    ) / (2 * dv)
    rel = abs(gm_an - gm_num) / max(abs(gm_an), 1e-10)
    assert rel < 5e-3, f"gm analytic={gm_an}, numerical={gm_num}"


@pytest.mark.parametrize("vgs,vds", [(-2.0, 5.0), (-1.5, 10.0), (-0.5, 15.0)])
def test_gds_analytical_matches_numerical(vgs: float, vds: float) -> None:
    """gds_dc analytic == central difference."""
    params = IdsParams(
        vth_v=-2.5, idss_a=0.5,
        dibl_eta=0.02, theta_mob=0.05, kt_v_per_k=-5e-4,
        n_sub=1.3, vsoft_v=0.01,
    )
    dv = 1e-4
    gds_an = float(gds_dc(vgs, vds, params))
    gds_num = (
        float(ids_dc(vgs, vds + dv, params)) - float(ids_dc(vgs, vds - dv, params))
    ) / (2 * dv)
    rel = abs(gds_an - gds_num) / max(abs(gds_an), 1e-10)
    assert rel < 5e-3, f"gds analytic={gds_an}, numerical={gds_num}"


# ---------------------------------------------------------------------------
# 8. Validation of input params
# ---------------------------------------------------------------------------


def test_invalid_n_sub_raises() -> None:
    with pytest.raises(ValueError, match="n_sub"):
        IdsParams(vth_v=-2.5, idss_a=0.5, n_sub=0.5)


def test_invalid_dibl_raises() -> None:
    with pytest.raises(ValueError, match="dibl_eta"):
        IdsParams(vth_v=-2.5, idss_a=0.5, dibl_eta=-0.1)


def test_default_model_works() -> None:
    """default_gan_4x25_ids возвращает рабочую модель."""
    m = default_gan_4x25_ids()
    op = m.evaluate(-1.0, 10.0)
    assert 0.05 < op.ids_a < 0.5
    assert op.gm_s > 0
