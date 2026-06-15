"""
Метрики сравнения модели с измерениями и эталонами (шаг 3.4, глава 4.4).

P1dB, IP3, PAE, ошибка S11/S22, проверка сходимости transient.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import skrf as rf

__all__ = [
    "PowerSweep",
    "PaMetrics",
    "TwoToneIM3",
    "SParamPortError",
    "SParamErrorReport",
    "MetricComparison",
    "MetricsReport",
    "TransientCheck",
    "dbm_to_w",
    "w_to_dbm",
    "relative_error_pct",
    "relative_error_db",
    "compute_gain_db",
    "compute_p1db",
    "compute_pae",
    "compute_max_pae",
    "compute_ip3",
    "build_synthetic_power_sweep",
    "synthetic_two_tone_im3",
    "pa_metrics_from_sweep",
    "s_param_error",
    "s_param_error_from_networks",
    "compare_pa_metrics",
    "compare_s_param_reports",
    "build_metrics_report",
    "metrics_within_tolerance",
    "check_transient_convergence",
    "perturb_network_s",
]


def dbm_to_w(p_dbm: float | np.ndarray) -> float | np.ndarray:
    """Мощность, дБм → Вт."""
    return 10.0 ** ((np.asarray(p_dbm) - 30.0) / 10.0)


def w_to_dbm(p_w: float | np.ndarray) -> float | np.ndarray:
    """Мощность, Вт → дБм."""
    p = np.asarray(p_w, dtype=float)
    return 10.0 * np.log10(np.maximum(p, 1e-30)) + 30.0


def relative_error_pct(simulated: float, reference: float) -> float:
    """Относительная погрешность, %."""
    return 100.0 * abs(simulated - reference) / (abs(reference) + 1e-30)


def relative_error_db(simulated_db: float, reference_db: float) -> float:
    """Абсолютная погрешность в дБ (для логарифмических величин)."""
    return abs(simulated_db - reference_db)


@dataclass(frozen=True)
class PowerSweep:
    """Кривая Pin–Pout при фиксированном смещении."""

    pin_dbm: np.ndarray
    pout_dbm: np.ndarray
    pdc_w: float

    def __post_init__(self) -> None:
        if len(self.pin_dbm) != len(self.pout_dbm):
            raise ValueError("pin_dbm and pout_dbm must have same length")
        if self.pdc_w <= 0:
            raise ValueError("pdc_w must be positive")


@dataclass(frozen=True)
class PaMetrics:
    """Сводные RF-метрики усилителя."""

    p1db_in_dbm: float
    p1db_out_dbm: float
    ip3_in_dbm: float
    pae_pct: float
    gain_linear_db: float
    pin_ref_dbm: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class TwoToneIM3:
    """Двухтональное измерение для IP3."""

    pin_fund_dbm: float
    pim3_dbm: float


@dataclass(frozen=True)
class SParamPortError:
    """Ошибка одного S-параметра на полосе."""

    port_i: int
    port_j: int
    rmse_mag_db: float
    max_mag_db: float
    rmse_phase_deg: float
    n_points: int


@dataclass
class SParamErrorReport:
    """Ошибки S11 и S22."""

    s11: SParamPortError
    s22: SParamPortError
    freq_min_hz: float
    freq_max_hz: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "freq_min_hz": self.freq_min_hz,
            "freq_max_hz": self.freq_max_hz,
            "s11": asdict(self.s11),
            "s22": asdict(self.s22),
        }


@dataclass
class MetricComparison:
    """Сравнение одной метрики модель vs эталон."""

    name: str
    simulated: float
    reference: float
    error_pct: float
    unit: str = ""
    within_tolerance: bool = False


@dataclass
class MetricsReport:
    """Итоговый отчёт верификации."""

    pa: list[MetricComparison] = field(default_factory=list)
    s_params: SParamErrorReport | None = None
    transient: TransientCheck | None = None
    tolerance_pct: float = 5.0

    @property
    def all_within_tolerance(self) -> bool:
        pa_ok = all(m.within_tolerance for m in self.pa)
        sp_ok = True
        if self.s_params is not None:
            sp_ok = (
                self.s_params.s11.max_mag_db <= self.tolerance_pct
                and self.s_params.s22.max_mag_db <= self.tolerance_pct
            )
        tr_ok = True
        if self.transient is not None:
            tr_ok = self.transient.converged
        return pa_ok and sp_ok and tr_ok

    def to_dataframe_rows(self) -> list[dict[str, Any]]:
        """Строки для таблицы (notebook / CSV)."""
        rows: list[dict[str, Any]] = []
        for m in self.pa:
            rows.append(
                {
                    "metric": m.name,
                    "simulated": m.simulated,
                    "reference": m.reference,
                    "error_pct": m.error_pct,
                    "unit": m.unit,
                    "ok": m.within_tolerance,
                }
            )
        if self.s_params is not None:
            for label, pe in [("S11", self.s_params.s11), ("S22", self.s_params.s22)]:
                rows.append(
                    {
                        "metric": label,
                        "simulated": pe.rmse_mag_db,
                        "reference": 0.0,
                        "error_pct": pe.max_mag_db,
                        "unit": "dB max",
                        "ok": pe.max_mag_db <= self.tolerance_pct,
                    }
                )
        return rows


@dataclass(frozen=True)
class TransientCheck:
    """Результат проверки сходимости transient."""

    converged: bool
    final_rel_slope: float
    rtol: float


def compute_gain_db(pin_dbm: np.ndarray, pout_dbm: np.ndarray) -> np.ndarray:
    """Малый/большой сигнал: G = Pout − Pin, дБ."""
    return np.asarray(pout_dbm, dtype=float) - np.asarray(pin_dbm, dtype=float)


def compute_p1db(sweep: PowerSweep) -> tuple[float, float]:
    """
    Точка 1 дБ компрессии по входу и выходу.

    Малый сигнал: G0 по первым 3 точкам; P1dB — пересечение G = G0 − 1 дБ.
    """
    pin = np.asarray(sweep.pin_dbm, dtype=float)
    pout = np.asarray(sweep.pout_dbm, dtype=float)
    gain = compute_gain_db(pin, pout)
    n_lin = min(3, len(gain))
    g0 = float(np.mean(gain[:n_lin]))
    target = g0 - 1.0

    if gain[-1] > target:
        return float(pin[-1]), float(pout[-1])

    for i in range(1, len(gain)):
        if gain[i] <= target:
            t = (target - gain[i - 1]) / (gain[i] - gain[i - 1] + 1e-30)
            p1_in = pin[i - 1] + t * (pin[i] - pin[i - 1])
            p1_out = pout[i - 1] + t * (pout[i] - pout[i - 1])
            return float(p1_in), float(p1_out)

    return float(pin[-1]), float(pout[-1])


def compute_pae(pin_dbm: float, pout_dbm: float, pdc_w: float) -> float:
    """
    Power Added Efficiency, %.

    PAE = (Pout − Pin) / Pdc × 100.
    """
    pin_w = float(dbm_to_w(pin_dbm))
    pout_w = float(dbm_to_w(pout_dbm))
    if pdc_w <= 0:
        raise ValueError("pdc_w must be positive")
    return 100.0 * max(pout_w - pin_w, 0.0) / pdc_w


def compute_ip3(two_tone: TwoToneIM3) -> float:
    """
    Входной IP3 по двухтональному IM3 (дБм).

    IP3_in = Pin + (Pin − Pim3) / 2.
    """
    return two_tone.pin_fund_dbm + 0.5 * (
        two_tone.pin_fund_dbm - two_tone.pim3_dbm
    )


def build_synthetic_power_sweep(
    *,
    pin_start_dbm: float = -18.0,
    pin_stop_dbm: float = 8.0,
    n_points: int = 41,
    gain_linear_db: float = 12.0,
    p1db_in_dbm: float = 3.0,
    pdc_w: float = 0.20,
) -> PowerSweep:
    """
    Синтетическая кривая Pin–Pout с мягкой компрессией около P1dB.

    Коэффициент компрессии подбирается так, чтобы P1dB_in совпал с ``p1db_in_dbm``.
    """
    pin = np.linspace(pin_start_dbm, pin_stop_dbm, n_points)

    def _pout_for_k(k: float) -> np.ndarray:
        excess = np.maximum(0.0, pin - p1db_in_dbm)
        comp_loss_db = 0.5 * k * excess**2 / (1.0 + excess / 4.0)
        return pin + gain_linear_db - comp_loss_db

    k_lo, k_hi = 0.1, 20.0
    for _ in range(40):
        k_mid = 0.5 * (k_lo + k_hi)
        trial = PowerSweep(pin_dbm=pin, pout_dbm=_pout_for_k(k_mid), pdc_w=pdc_w)
        p1_in, _ = compute_p1db(trial)
        if p1_in > p1db_in_dbm:
            k_lo = k_mid
        else:
            k_hi = k_mid

    k_final = 0.5 * (k_lo + k_hi)
    return PowerSweep(pin_dbm=pin, pout_dbm=_pout_for_k(k_final), pdc_w=pdc_w)


def synthetic_two_tone_im3(
    ip3_in_dbm: float,
    pin_fund_dbm: float = -10.0,
) -> TwoToneIM3:
    """Синтетика IM3: Pim3 = 3·Pin − 2·IP3 (наклон IM3 3 дБ/дБ)."""
    pim3 = 3.0 * pin_fund_dbm - 2.0 * ip3_in_dbm
    return TwoToneIM3(pin_fund_dbm=pin_fund_dbm, pim3_dbm=pim3)


def compute_max_pae(sweep: PowerSweep) -> float:
    """Максимальный PAE по кривой Pin–Pout."""
    paes = [
        compute_pae(float(p), float(o), sweep.pdc_w)
        for p, o in zip(sweep.pin_dbm, sweep.pout_dbm, strict=True)
    ]
    return float(np.max(paes))


def pa_metrics_from_sweep(
    sweep: PowerSweep,
    *,
    two_tone: TwoToneIM3 | None = None,
    pin_ref_dbm: float | None = None,
) -> PaMetrics:
    """Извлечь P1dB, PAE, IP3 из sweep и двухтонального измерения."""
    p1_in, p1_out = compute_p1db(sweep)
    pin_ref = float(pin_ref_dbm if pin_ref_dbm is not None else sweep.pin_dbm[0])
    idx = int(np.argmin(np.abs(sweep.pin_dbm - pin_ref)))
    gain_lin = float(compute_gain_db(sweep.pin_dbm, sweep.pout_dbm)[idx])
    pae = compute_pae(p1_in, p1_out, sweep.pdc_w)
    if two_tone is None:
        ip3 = float("nan")
    else:
        ip3 = compute_ip3(two_tone)
    return PaMetrics(
        p1db_in_dbm=p1_in,
        p1db_out_dbm=p1_out,
        ip3_in_dbm=ip3,
        pae_pct=pae,
        gain_linear_db=gain_lin,
        pin_ref_dbm=pin_ref,
    )


def _mag_db(s: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), 1e-15))


def _phase_deg(s: np.ndarray) -> np.ndarray:
    return np.degrees(np.angle(s))


def s_param_error(
    frequency_hz: np.ndarray,
    s_sim: np.ndarray,
    s_meas: np.ndarray,
    *,
    freq_min_hz: float = 2e9,
    freq_max_hz: float = 50e9,
) -> SParamErrorReport:
    """
    RMSE и max ошибка |S11|, |S22| в дБ и фазы на полосе 2–50 ГГц.

    Args:
        frequency_hz: Частоты, Гц.
        s_sim: S-матрица модели, (n, 2, 2).
        s_meas: S-матрица эталона, (n, 2, 2).
    """
    freq = np.asarray(frequency_hz, dtype=float)
    mask = (freq >= freq_min_hz) & (freq <= freq_max_hz)
    if not np.any(mask):
        raise ValueError("no frequency points in band")

    def _port_err(i: int, j: int) -> SParamPortError:
        sim = s_sim[mask, i, j]
        meas = s_meas[mask, i, j]
        mag_err = _mag_db(sim) - _mag_db(meas)
        phase_err = _phase_deg(sim) - _phase_deg(meas)
        phase_err = (phase_err + 180.0) % 360.0 - 180.0
        return SParamPortError(
            port_i=i,
            port_j=j,
            rmse_mag_db=float(np.sqrt(np.mean(mag_err**2))),
            max_mag_db=float(np.max(np.abs(mag_err))),
            rmse_phase_deg=float(np.sqrt(np.mean(phase_err**2))),
            n_points=int(np.sum(mask)),
        )

    return SParamErrorReport(
        s11=_port_err(0, 0),
        s22=_port_err(1, 1),
        freq_min_hz=freq_min_hz,
        freq_max_hz=freq_max_hz,
    )


def s_param_error_from_networks(
    net_sim: rf.Network,
    net_meas: rf.Network,
    *,
    freq_min_hz: float = 2e9,
    freq_max_hz: float = 50e9,
) -> SParamErrorReport:
    """Ошибка S-параметров из scikit-rf Network (интерполяция по частоте не выполняется)."""
    if net_sim.frequency.npoints != net_meas.frequency.npoints:
        raise ValueError("networks must have same number of frequency points")
    freq = net_sim.frequency.f
    return s_param_error(freq, net_sim.s, net_meas.s, freq_min_hz=freq_min_hz, freq_max_hz=freq_max_hz)


def compare_pa_metrics(
    simulated: PaMetrics,
    reference: PaMetrics,
    *,
    tolerance_pct: float = 5.0,
    pae_abs_tol_pp: float = 0.65,
) -> list[MetricComparison]:
    """Сравнить PA-метрики; для PAE допускается также абсолютная погрешность в п.п."""
    items = [
        ("P1dB_in", simulated.p1db_in_dbm, reference.p1db_in_dbm, "dBm"),
        ("P1dB_out", simulated.p1db_out_dbm, reference.p1db_out_dbm, "dBm"),
        ("IP3_in", simulated.ip3_in_dbm, reference.ip3_in_dbm, "dBm"),
        ("PAE", simulated.pae_pct, reference.pae_pct, "%"),
        ("Gain", simulated.gain_linear_db, reference.gain_linear_db, "dB"),
    ]
    out: list[MetricComparison] = []
    for name, sim_v, ref_v, unit in items:
        if np.isnan(sim_v) or np.isnan(ref_v):
            continue
        err = relative_error_pct(sim_v, ref_v)
        ok = err <= tolerance_pct
        if name == "PAE":
            ok = ok or abs(sim_v - ref_v) <= pae_abs_tol_pp
        out.append(
            MetricComparison(
                name=name,
                simulated=sim_v,
                reference=ref_v,
                error_pct=err,
                unit=unit,
                within_tolerance=ok,
            )
        )
    return out


def compare_s_param_reports(
    simulated: SParamErrorReport,
    reference: SParamErrorReport,
    *,
    tolerance_db: float = 5.0,
) -> bool:
    """Эталонный отчёт обычно нулевой; для A/B сравниваем max |S| ошибки."""
    return (
        simulated.s11.max_mag_db <= tolerance_db
        and simulated.s22.max_mag_db <= tolerance_db
        and reference.s11.max_mag_db <= tolerance_db
        and reference.s22.max_mag_db <= tolerance_db
    )


def build_metrics_report(
    pa_sim: PaMetrics,
    pa_ref: PaMetrics,
    s_param_sim: SParamErrorReport | None = None,
    *,
    tolerance_pct: float = 5.0,
    transient: TransientCheck | None = None,
) -> MetricsReport:
    """Собрать полный отчёт верификации."""
    return MetricsReport(
        pa=compare_pa_metrics(pa_sim, pa_ref, tolerance_pct=tolerance_pct),
        s_params=s_param_sim,
        transient=transient,
        tolerance_pct=tolerance_pct,
    )


def metrics_within_tolerance(report: MetricsReport) -> bool:
    """Критерий фазы 3: все метрики в пределах tolerance."""
    return report.all_within_tolerance


def check_transient_convergence(
    time_s: np.ndarray,
    value: np.ndarray,
    *,
    rtol: float = 1e-3,
    tail_fraction: float = 0.1,
) -> TransientCheck:
    """
    Проверка сходимости transient: на хвосте |dy/dt|·Δt / |y| < rtol.

    Args:
        time_s: Время, с.
        value: Контролируемая величина (например Ids).
        rtol: Допуск относительного изменения на шаг.
        tail_fraction: Доля последних точек для оценки.
    """
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(value, dtype=float)
    if len(t) < 3:
        return TransientCheck(converged=False, final_rel_slope=float("inf"), rtol=rtol)

    n_tail = max(3, int(len(t) * tail_fraction))
    t_tail = t[-n_tail:]
    y_tail = y[-n_tail:]
    dt = np.diff(t_tail)
    dy = np.diff(y_tail)
    y_mid = 0.5 * (y_tail[1:] + y_tail[:-1])
    rel = np.abs(dy) / (np.abs(y_mid) + 1e-30)
    rel_slope = float(np.max(rel / (dt + 1e-30) * np.median(dt)))
    converged = rel_slope < rtol
    return TransientCheck(converged=converged, final_rel_slope=rel_slope, rtol=rtol)


def perturb_network_s(
    net: rf.Network,
    *,
    s11_scale: float = 1.02,
    s22_scale: float = 0.98,
    phase_deg: float = 1.5,
) -> rf.Network:
    """Лёгкое возмущение S-параметров для теста верификации."""
    out = net.copy()
    phase = np.exp(1j * np.radians(phase_deg))
    out.s[:, 0, 0] = out.s[:, 0, 0] * s11_scale * phase
    out.s[:, 1, 1] = out.s[:, 1, 1] * s22_scale * phase
    return out
