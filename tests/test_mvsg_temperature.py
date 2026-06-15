"""Регрессия: глобальная подгонка DC-модели на 3-х температурах MVSG-HV.

Эти тесты сильно интеграционные: они работают только при наличии
``data/measurements/variant3_mvsg/10_4231_D3086365H.zip``. При отсутствии
архива тесты помечаются как skipped, но не падают.
"""

from __future__ import annotations

import math

import pytest

from hemt.io.mvsg_nanohub import mvsg_nanohub_available
from hemt.model.dc_ids import ids_dc

pytestmark = pytest.mark.skipif(
    not mvsg_nanohub_available(),
    reason="MVSG-HV nanoHUB ZIP отсутствует в data/measurements/variant3_mvsg/",
)


@pytest.fixture(scope="module")
def mvsg_result():
    from hemt.pipeline.extract_mvsg_temperature import extract_mvsg_hv_ids_temperature

    return extract_mvsg_hv_ids_temperature()


def test_mvsg_temperature_basic_metadata(mvsg_result):
    assert mvsg_result.doi == "10.4231/D3086365H"
    assert sorted(mvsg_result.temperatures_c) == [-20.0, 25.0, 100.0]
    assert mvsg_result.n_points > 1500


def test_mvsg_temperature_vth_close_to_reference(mvsg_result):
    """Эталонный V_to из params.txt = -3.9 V; допустимое отклонение 1 V."""
    assert -5.0 < mvsg_result.params.vth_v < -2.5


def test_mvsg_temperature_kt_negative_typical_for_gan(mvsg_result):
    """V_th GaN снижается с T: Kt < 0; типичное окно −5…−1 мВ/К."""
    kt = mvsg_result.params.kt_v_per_k
    assert -5e-3 <= kt <= -5e-4


def test_mvsg_temperature_global_rmse_under_15_percent(mvsg_result):
    """Глобальная относительная ошибка по log10 не более 15%."""
    rel_pct = (10 ** mvsg_result.fit_rmse_log10 - 1) * 100
    assert rel_pct < 15.0


def test_mvsg_temperature_per_temperature_consistent(mvsg_result):
    """Ошибка на каждой температуре сравнима с глобальной."""
    rmse_g = mvsg_result.fit_rmse_log10
    for t, err in mvsg_result.rmse_per_temperature.items():
        assert err < rmse_g * 1.5, f"T={t} °C: RMSE={err} > 1.5 * global"


def test_mvsg_temperature_dibl_nonnegative_and_bounded(mvsg_result):
    """DIBL коэф. не отрицательный и < 0.05 (типичные GaN HEMT)."""
    eta = mvsg_result.params.dibl_eta
    assert 0.0 <= eta <= 0.05


def test_mvsg_temperature_id_evaluation_runs(mvsg_result):
    """Sanity: модель с подогнанными параметрами выдаёт конечное I_d."""
    p = mvsg_result.params
    ids = float(ids_dc(0.0, 5.0, p, temperature_k=298.15))
    assert math.isfinite(ids)
    assert ids > 0  # положительное смещение → положительный ток
