"""
Двухкаскадный усилитель мощности — тестовая МИС-ячейка (шаг 3.5).

Каскад driver (4×25 µm) + PA (8×50 µm) с межкаскадными потерями.
Модель — каскад нелинейных кривых Pin–Pout (согласована с ``validation.metrics``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from hemt.model.dc_ids import IdsModel, IdsParams, default_gan_4x25_ids
from hemt.validation.devices import get_device, load_device_catalog
from hemt.validation.metrics import PowerSweep, build_synthetic_power_sweep, compute_p1db

__all__ = [
    "PAStageConfig",
    "TwoStagePAConfig",
    "TwoStagePAResult",
    "stage_p1db_in_dbm",
    "stage_from_device",
    "cascade_small_signal_gain_db",
    "cascade_ip3_in_dbm",
    "stage_transfer_dbm",
    "simulate_two_stage_pa",
    "default_gan_25ghz_pa",
]


@dataclass(frozen=True)
class PAStageConfig:
    """Один каскад PA."""

    name: str
    device_id: str
    vgs_v: float
    vds_v: float
    gain_db: float
    p1db_out_dbm: float
    oip3_dbm: float
    pdc_w: float
    ids_a: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class TwoStagePAConfig:
    """Двухкаскадный PA."""

    stage1: PAStageConfig
    stage2: PAStageConfig
    interstage_loss_db: float = 1.8
    output_loss_db: float = 0.5
    freq_ghz: float = 25.0

    @property
    def total_pdc_w(self) -> float:
        return self.stage1.pdc_w + self.stage2.pdc_w


@dataclass
class TwoStagePAResult:
    """Результат моделирования PA."""

    config: TwoStagePAConfig
    sweep: PowerSweep
    gain_small_signal_db: float
    p1db_in_dbm: float
    p1db_out_dbm: float
    pae_at_p1db_pct: float


def stage_p1db_in_dbm(stage: PAStageConfig) -> float:
    """Входной P1dB из выходного (G − 1 дБ на выходе)."""
    return stage.p1db_out_dbm - stage.gain_db + 1.0


def _ids_model_for_device(device_id: str) -> IdsModel:
    base = default_gan_4x25_ids()
    if device_id == "gan_4x25":
        return base
    device = get_device(device_id, load_device_catalog())
    ref = get_device("gan_4x25", load_device_catalog())
    scale = device.total_width_um / ref.total_width_um
    p = base.params
    return IdsModel(
        IdsParams(
            vth_v=device.vth_v,
            idss_a=p.idss_a * scale,
            vgs_scale_v=p.vgs_scale_v,
            vknee_v=p.vknee_v,
            vsoft_v=p.vsoft_v,
            lambda_vds=p.lambda_vds,
            tau_ch_s=p.tau_ch_s,
        )
    )


def stage_from_device(
    device_id: str,
    *,
    name: str,
    vgs_v: float,
    vds_v: float,
    gain_db: float,
    p1db_out_dbm: float,
    oip3_dbm: float,
) -> PAStageConfig:
    """
    Сформировать каскад из каталога приборов и DC-смещения.

    ``pdc_w`` и ``ids_a`` оцениваются по ``Ids(Vgs, Vds)``.
    """
    ids_model = _ids_model_for_device(device_id)
    op = ids_model.evaluate(vgs_v, vds_v)
    pdc_w = max(vds_v * op.ids_a, 1e-6)
    return PAStageConfig(
        name=name,
        device_id=device_id,
        vgs_v=vgs_v,
        vds_v=vds_v,
        gain_db=gain_db,
        p1db_out_dbm=p1db_out_dbm,
        oip3_dbm=oip3_dbm,
        pdc_w=pdc_w,
        ids_a=op.ids_a,
    )


def cascade_small_signal_gain_db(config: TwoStagePAConfig) -> float:
    """Малый сигнал: G1 + G2 − потери."""
    return (
        config.stage1.gain_db
        + config.stage2.gain_db
        - config.interstage_loss_db
        - config.output_loss_db
    )


def cascade_ip3_in_dbm(
    ip3_1_dbm: float,
    gain_1_db: float,
    ip3_2_dbm: float,
) -> float:
    """
    Входной IP3 каскада (дБм).

    1/IP3_tot = 1/IP3_1 + G1_lin/IP3_2.
    """
    g1_lin = 10.0 ** (gain_1_db / 10.0)
    inv = 10.0 ** (-ip3_1_dbm / 10.0) + g1_lin * 10.0 ** (-ip3_2_dbm / 10.0)
    return -10.0 * np.log10(inv)


def stage_transfer_dbm(pin_dbm: np.ndarray, stage: PAStageConfig) -> np.ndarray:
    """Передаточная функция одного каскада (вектор Pin → Pout)."""
    pin = np.asarray(pin_dbm, dtype=float)
    if pin.size == 0:
        return pin
    margin = 6.0
    sweep = build_synthetic_power_sweep(
        pin_start_dbm=float(np.min(pin) - margin),
        pin_stop_dbm=float(np.max(pin) + margin),
        n_points=max(61, pin.size * 3),
        gain_linear_db=stage.gain_db,
        p1db_in_dbm=stage_p1db_in_dbm(stage),
        pdc_w=stage.pdc_w,
    )
    return np.interp(pin, sweep.pin_dbm, sweep.pout_dbm)


def simulate_two_stage_pa(
    config: TwoStagePAConfig,
    *,
    pin_start_dbm: float = -20.0,
    pin_stop_dbm: float = 10.0,
    n_points: int = 51,
) -> TwoStagePAResult:
    """
    Симуляция Pin–Pout двухкаскадного PA.

    Args:
        config: Топология PA.
        pin_start_dbm: Начало свипа по входу.
        pin_stop_dbm: Конец свипа.
        n_points: Число точек.

    Returns:
        TwoStagePAResult с кривой и метриками на P1dB.
    """
    pin = np.linspace(pin_start_dbm, pin_stop_dbm, n_points)
    pout1 = stage_transfer_dbm(pin, config.stage1)
    pin2 = pout1 - config.interstage_loss_db
    pout2 = stage_transfer_dbm(pin2, config.stage2) - config.output_loss_db

    sweep = PowerSweep(pin_dbm=pin, pout_dbm=pout2, pdc_w=config.total_pdc_w)
    p1_in, p1_out = compute_p1db(sweep)
    gain_ss = cascade_small_signal_gain_db(config)
    from hemt.validation.metrics import compute_pae

    pae = compute_pae(p1_in, p1_out, config.total_pdc_w)

    return TwoStagePAResult(
        config=config,
        sweep=sweep,
        gain_small_signal_db=gain_ss,
        p1db_in_dbm=p1_in,
        p1db_out_dbm=p1_out,
        pae_at_p1db_pct=pae,
    )


def default_gan_25ghz_pa() -> TwoStagePAConfig:
    """Эталонный двухкаскадный PA 25 ГГц (GaN driver + power stage)."""
    s1 = stage_from_device(
        "gan_4x25",
        name="driver",
        vgs_v=-1.4,
        vds_v=8.0,
        gain_db=10.5,
        p1db_out_dbm=18.0,
        oip3_dbm=28.0,
    )
    s2 = stage_from_device(
        "gan_8x50",
        name="pa",
        vgs_v=-1.1,
        vds_v=24.0,
        gain_db=11.5,
        p1db_out_dbm=29.0,
        oip3_dbm=36.0,
    )
    return TwoStagePAConfig(
        stage1=s1,
        stage2=s2,
        interstage_loss_db=1.8,
        output_loss_db=0.5,
        freq_ghz=25.0,
    )
