"""
Зарядовая модель HEMT с гарантированной Maxwell-симметрией.

Шаг 2.3 (раздел 3.3) — Qgs, Qgd, Qds и Cij = ∂Qi/∂Vj через коэнергию W(Vgs, Vds).

Math foundation
---------------
Все заряды выводятся из единой скалярной функции коэнергии::

    W(Vg, Vd) = ½·Cgs0·Vg² + ½·Cds0·Vd² − Cgd0·Vg·Vd
              + k_g · Cgs0 · Vgs_scale² · log cosh((Vg−Vth)/Vgs_scale)        # nl_g
              + k_d · Cds0 · Vds_scale² · log cosh(Vd/Vds_scale)              # nl_d
              + k_gd· Cgd0 · Vgs_scale · Vds_scale
                          · softplus((Vg−Vth)/Vgs_scale) · softplus(Vd/Vds_scale)   # nl_gd

Тогда узловые заряды::

    Q_g = ∂W/∂Vg     (gate-node charge)
    Q_d = ∂W/∂Vd     (drain-node charge)
    Q_s = −Q_g − Q_d (charge conservation)

Maxwell-симметрия следует автоматически из равенства смешанных производных
``∂²W/∂Vg∂Vd = ∂²W/∂Vd∂Vg``::

    C_gd = −∂Q_g/∂Vd = −∂²W/∂Vg∂Vd = −∂²W/∂Vd∂Vg = −∂Q_d/∂Vg = C_dg.

Физический смысл k_gd
---------------------
Cgd_eff(Vgs, Vds) = Cgd0 · [1 − k_gd · σ((Vgs−Vth)/Vgs_scale) · σ(Vds/Vds_scale)],
где σ — sigmoid. При |Vgs| ≪ Vth: σ_g → 0, Cgd → Cgd0 (cold-FET).
При сильном открытии и большом Vds: Cgd → (1−k_gd)·Cgd0 — типичная
картина пинч-оффа стока. Параметр k_gd ∈ [0, 0.95] (типично 0.20–0.45).

Backward compatibility
----------------------
- ``qgs(Vgs, Vds)`` возвращает Q_g_node (как и раньше);
- ``qds(Vgs, Vds)`` возвращает Q_d_node;
- ``qgd(Vgs, Vds)`` теперь зависит только от (Vds−Vgs) — это «честная»
  π-эквивалентная зарядка ёмкости Cgd, согласованная с Maxwell.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from hemt.extraction.capacitance import CapacitanceSet, caps_from_charge_derivatives

if TYPE_CHECKING:
    from hemt.extraction.capacitance import LinearChargeModel

__all__ = [
    "ChargeParams",
    "CapacitanceMatrix",
    "ChargeState",
    "ChargeModel",
    "log_cosh",
    "softplus",
    "sigmoid",
    "capacitances_from_derivatives",
    "charge_params_from_caps",
    "default_gan_4x25_charge",
]


# ---------------------------------------------------------------------------
# Numerically stable special functions
# ---------------------------------------------------------------------------


def log_cosh(x: float | np.ndarray) -> np.ndarray:
    """``log(cosh(x))`` — устойчивая реализация без переполнения."""
    xa = np.asarray(x, dtype=float)
    ax = np.abs(xa)
    return ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)


def softplus(x: float | np.ndarray) -> np.ndarray:
    """``log(1 + exp(x))`` — устойчивая реализация для |x| ≫ 0."""
    xa = np.asarray(x, dtype=float)
    return np.where(xa > 0.0, xa + np.log1p(np.exp(-xa)), np.log1p(np.exp(xa)))


def sigmoid(x: float | np.ndarray) -> np.ndarray:
    """``1 / (1 + exp(-x))`` — устойчивая реализация (производная softplus)."""
    xa = np.asarray(x, dtype=float)
    return np.where(
        xa >= 0.0,
        1.0 / (1.0 + np.exp(-xa)),
        np.exp(xa) / (1.0 + np.exp(xa)),
    )


def _sech_squared(x: np.ndarray) -> np.ndarray:
    """``sech²(x) = 1 − tanh²(x)`` — для устойчивых вторых производных."""
    th = np.tanh(x)
    return 1.0 - th * th


# ---------------------------------------------------------------------------
# Parameter / state dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChargeParams:
    """
    Параметры зарядовой модели HEMT.

    Attributes:
        cgs0_f: Линейная Cgs (cold-FET), Ф.
        cgd0_f: Линейная Cgd (cold-FET), Ф.
        cds0_f: Линейная Cds (cold-FET), Ф.
        vth_v: Пороговое напряжение, В.
        vgs_scale_v: Масштаб нелинейности по Vgs, В.
        vds_scale_v: Масштаб нелинейности по Vds, В.
        k_g: Относительная нелинейность Cgs (≈ 0.2–0.4).
        k_d: Относительная нелинейность Cds (≈ 0.1–0.3).
        k_gd: Глубина уменьшения Cgd при открытии канала и росте Vds (0 — линейная).
    """

    cgs0_f: float
    cgd0_f: float
    cds0_f: float
    vth_v: float = -2.8
    vgs_scale_v: float = 0.45
    vds_scale_v: float = 2.0
    k_g: float = 0.30
    k_d: float = 0.20
    k_gd: float = 0.30

    def __post_init__(self) -> None:
        if self.cgs0_f <= 0 or self.cgd0_f <= 0 or self.cds0_f <= 0:
            raise ValueError("base capacitances must be positive")
        if self.vgs_scale_v <= 0 or self.vds_scale_v <= 0:
            raise ValueError("voltage scales must be positive")
        if not 0.0 <= self.k_gd < 1.0:
            raise ValueError("k_gd must be in [0, 1) for physical Cgd_eff > 0")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ChargeState:
    """Заряды в точке смещения (узловое представление + π-эквивалент)."""

    vgs_v: float
    vds_v: float
    qgs_c: float
    qgd_c: float
    qds_c: float


@dataclass(frozen=True)
class CapacitanceMatrix:
    """
    Полная матрица ёмкостей Cij = ∂Qi/∂Vj, согласованная с Maxwell.

    Гарантируется ``c12_f == c21_f`` (с точностью аналитики).
    """

    cgs_f: float
    cgd_f: float
    cds_f: float
    c11_f: float  # ∂Qg/∂Vg = C_gg
    c12_f: float  # ∂Qg/∂Vd = −C_gd
    c21_f: float  # ∂Qd/∂Vg = −C_dg
    c22_f: float  # ∂Qd/∂Vd = C_dd
    vgs_v: float
    vds_v: float

    @property
    def maxwell_residual_f(self) -> float:
        """|C_gd − C_dg| — должно быть < 1e-18 Ф для корректной модели."""
        return abs(self.c12_f - self.c21_f)

    def to_capacitance_set(self, method: str = "charge_model") -> CapacitanceSet:
        return CapacitanceSet(
            cgs_f=self.cgs_f,
            cgd_f=self.cgd_f,
            cds_f=self.cds_f,
            vgs_v=self.vgs_v,
            vds_v=self.vds_v,
            method=method,
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Capacitance reconstruction from arbitrary derivatives
# ---------------------------------------------------------------------------


def capacitances_from_derivatives(
    dQgs_dVgs: float,
    dQgs_dVds: float,
    dQds_dVgs: float,
    dQds_dVds: float,
    vgs_v: float,
    vds_v: float,
) -> CapacitanceMatrix:
    """
    π-ёмкости из узловых производных ∂Qi/∂Vj.

    Args:
        dQgs_dVgs: ∂Q_g/∂Vgs = +C_gg.
        dQgs_dVds: ∂Q_g/∂Vds = −C_gd.
        dQds_dVgs: ∂Q_d/∂Vgs = −C_dg.
        dQds_dVds: ∂Q_d/∂Vds = +C_dd.

    Returns:
        ``CapacitanceMatrix``. Cgd берётся как среднее (−∂Qg/∂Vd, −∂Qd/∂Vg)
        для устойчивости к численному шуму; для аналитических производных
        обе оценки совпадают (Maxwell).
    """
    cgd = 0.5 * (-dQgs_dVds - dQds_dVgs)
    cgs = dQgs_dVgs - cgd
    cds = dQds_dVds - cgd
    return CapacitanceMatrix(
        cgs_f=float(cgs),
        cgd_f=float(cgd),
        cds_f=float(cds),
        c11_f=float(dQgs_dVgs),
        c12_f=float(dQgs_dVds),
        c21_f=float(dQds_dVgs),
        c22_f=float(dQds_dVds),
        vgs_v=vgs_v,
        vds_v=vds_v,
    )


# ---------------------------------------------------------------------------
# Charge model class
# ---------------------------------------------------------------------------


def _as_array(x: float | np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float)


class ChargeModel:
    """
    Maxwell-симметричная зарядовая модель HEMT через коэнергию.

    Examples
    --------
    >>> model = default_gan_4x25_charge()
    >>> caps = model.capacitance_matrix(-1.5, 10.0)
    >>> caps.maxwell_residual_f < 1e-18
    True
    >>> caps.cgd_f < model.params.cgd0_f  # уменьшение в активной точке
    True
    """

    def __init__(self, params: ChargeParams) -> None:
        self.params = params

    # ------------------------------------------------------------------
    # Co-energy and helpers
    # ------------------------------------------------------------------

    def _norm_vgs(self, vgs: np.ndarray) -> np.ndarray:
        return (vgs - self.params.vth_v) / self.params.vgs_scale_v

    def _norm_vds(self, vds: np.ndarray) -> np.ndarray:
        return vds / self.params.vds_scale_v

    def co_energy(
        self, vgs: float | np.ndarray, vds: float | np.ndarray
    ) -> np.ndarray:
        """
        W(Vgs, Vds) — скалярная функция коэнергии модели.

        Используется как «золотой эталон» для тестов: численные смешанные
        производные ``∂²W/∂Vg∂Vd`` из этой функции сравниваются с
        аналитическими в ``derivatives()``.
        """
        p = self.params
        vg = _as_array(vgs)
        vd = _as_array(vds)
        u = self._norm_vgs(vg)
        v = self._norm_vds(vd)

        # Линейная коэнергия записана так, чтобы при k_g=k_d=k_gd=0 диагональные
        # π-ёмкости совпадали с входными Cgs0, Cgd0, Cds0:
        #   C_gg_node = Cgs0 + Cgd0,  C_dd_node = Cds0 + Cgd0,  −C_gd_diff = -Cgd0
        # Тогда c_gs_pi = C_gg − Cgd_diff = Cgs0; c_ds_pi = C_dd − Cgd_diff = Cds0.
        w_lin = (
            0.5 * (p.cgs0_f + p.cgd0_f) * vg * vg
            + 0.5 * (p.cds0_f + p.cgd0_f) * vd * vd
            - p.cgd0_f * vg * vd
        )
        w_g = p.k_g * p.cgs0_f * p.vgs_scale_v * p.vgs_scale_v * log_cosh(u)
        w_d = p.k_d * p.cds0_f * p.vds_scale_v * p.vds_scale_v * log_cosh(v)
        # Знак "+" перед w_gd — чтобы C_gd = -∂²W/∂Vg∂Vd получило
        # ОТРИЦАТЕЛЬНУЮ поправку Cgd0·k_gd·σ_g·σ_d (физическое уменьшение Cgd
        # при открытии канала и росте Vds).
        w_gd = (
            p.k_gd
            * p.cgd0_f
            * p.vgs_scale_v
            * p.vds_scale_v
            * softplus(u)
            * softplus(v)
        )
        return w_lin + w_g + w_d + w_gd

    # ------------------------------------------------------------------
    # Node charges (∂W/∂V_i)
    # ------------------------------------------------------------------

    def qgs(
        self, vgs: float | np.ndarray, vds: float | np.ndarray
    ) -> np.ndarray:
        """Узловой заряд затвора Q_g(Vgs, Vds), Кл."""
        p = self.params
        vg = _as_array(vgs)
        vd = _as_array(vds)
        u = self._norm_vgs(vg)
        v = self._norm_vds(vd)
        sig_g = sigmoid(u)
        sp_d = softplus(v)
        return (
            (p.cgs0_f + p.cgd0_f) * vg
            - p.cgd0_f * vd
            + p.k_g * p.cgs0_f * p.vgs_scale_v * np.tanh(u)
            + p.k_gd * p.cgd0_f * p.vds_scale_v * sig_g * sp_d
        )

    def qds(
        self, vgs: float | np.ndarray, vds: float | np.ndarray
    ) -> np.ndarray:
        """Узловой заряд стока Q_d(Vgs, Vds), Кл."""
        p = self.params
        vg = _as_array(vgs)
        vd = _as_array(vds)
        u = self._norm_vgs(vg)
        v = self._norm_vds(vd)
        sp_g = softplus(u)
        sig_d = sigmoid(v)
        return (
            (p.cds0_f + p.cgd0_f) * vd
            - p.cgd0_f * vg
            + p.k_d * p.cds0_f * p.vds_scale_v * np.tanh(v)
            + p.k_gd * p.cgd0_f * p.vgs_scale_v * sp_g * sig_d
        )

    def qgd(
        self, vgs: float | np.ndarray, vds: float | np.ndarray
    ) -> np.ndarray:
        """
        π-эквивалентный заряд ёмкости Cgd, Кл.

        Зависит только от (Vds − Vgs). Это сохраняет Maxwell-симметрию для
        самой ёмкости (∂qgd/∂Vgs = −∂qgd/∂Vds) и даёт согласованное
        SPICE-представление для анализа малого сигнала.
        """
        p = self.params
        vg = _as_array(vgs)
        vd = _as_array(vds)
        vdg = vd - vg
        # «Эффективная» Cgd на больших открытых режимах учтена в k_gd через qgs/qds;
        # здесь — линейная часть, плюс умеренная нелинейность по (Vd−Vg) для Spice.
        scale = 1.0 + 0.0 * np.tanh(vdg / p.vds_scale_v)  # placeholder for future use
        return p.cgd0_f * vdg * scale

    def qg(self, vgs: float | np.ndarray, vds: float | np.ndarray) -> np.ndarray:
        """Алиас ``qgs`` (узловой заряд затвора) — для ясности в новом коде."""
        return self.qgs(vgs, vds)

    def qd(self, vgs: float | np.ndarray, vds: float | np.ndarray) -> np.ndarray:
        """Алиас ``qds`` (узловой заряд стока)."""
        return self.qds(vgs, vds)

    def qs(self, vgs: float | np.ndarray, vds: float | np.ndarray) -> np.ndarray:
        """Узловой заряд истока Q_s = −Q_g − Q_d (charge conservation)."""
        return -self.qgs(vgs, vds) - self.qds(vgs, vds)

    def charge_state(self, vgs: float, vds: float) -> ChargeState:
        """Q_g, Q_gd_pi, Q_d в одной точке."""
        return ChargeState(
            vgs_v=float(vgs),
            vds_v=float(vds),
            qgs_c=float(self.qgs(vgs, vds)),
            qgd_c=float(self.qgd(vgs, vds)),
            qds_c=float(self.qds(vgs, vds)),
        )

    # ------------------------------------------------------------------
    # Analytical derivatives = Maxwell-симметричная C-матрица
    # ------------------------------------------------------------------

    def derivatives(
        self,
        vgs: float,
        vds: float,
    ) -> tuple[float, float, float, float]:
        """
        Аналитические ∂Qi/∂Vj в точке смещения.

        Returns:
            (∂Qg/∂Vg, ∂Qg/∂Vd, ∂Qd/∂Vg, ∂Qd/∂Vd), Ф.

        Гарантируется Maxwell-симметрия ∂Qg/∂Vd == ∂Qd/∂Vg.
        """
        p = self.params
        u = (vgs - p.vth_v) / p.vgs_scale_v
        v = vds / p.vds_scale_v
        sig_g = float(sigmoid(np.array(u)))
        sig_d = float(sigmoid(np.array(v)))
        sp_g = float(softplus(np.array(u)))
        sp_d = float(softplus(np.array(v)))
        sech2_g = float(_sech_squared(np.array(u)))
        sech2_d = float(_sech_squared(np.array(v)))
        # σ'(x) = σ(x)·(1−σ(x))
        dsig_g = sig_g * (1.0 - sig_g)
        dsig_d = sig_d * (1.0 - sig_d)

        # ∂²W/∂Vg² = ∂Q_g/∂V_g (узловая)
        d11 = (
            p.cgs0_f + p.cgd0_f
            + p.k_g * p.cgs0_f * sech2_g
            + p.k_gd * p.cgd0_f * (p.vds_scale_v / p.vgs_scale_v) * dsig_g * sp_d
        )

        # ∂²W/∂Vg∂Vd = ∂Q_g/∂V_d = ∂Q_d/∂V_g (Maxwell)
        # Базовое −Cgd0 от линейного члена −Cgd0·Vg·Vd плюс положительная
        # поправка от w_gd ⇒ суммарный |C_gd_diff| = Cgd0·(1 − k_gd·σ_g·σ_d).
        d_cross = -p.cgd0_f + p.k_gd * p.cgd0_f * sig_g * sig_d

        # ∂²W/∂Vd² = ∂Q_d/∂V_d (узловая)
        d22 = (
            p.cds0_f + p.cgd0_f
            + p.k_d * p.cds0_f * sech2_d
            + p.k_gd * p.cgd0_f * (p.vgs_scale_v / p.vds_scale_v) * sp_g * dsig_d
        )

        return float(d11), float(d_cross), float(d_cross), float(d22)

    def capacitance_matrix(self, vgs: float, vds: float) -> CapacitanceMatrix:
        """Полная матрица Cij; Maxwell-симметричная по построению."""
        d11, d12, d21, d22 = self.derivatives(vgs, vds)
        return capacitances_from_derivatives(d11, d12, d21, d22, vgs, vds)

    def capacitances(self, vgs: float, vds: float) -> CapacitanceSet:
        """Свёрнутый набор Cgs/Cgd/Cds для сравнения с экстракцией."""
        return self.capacitance_matrix(vgs, vds).to_capacitance_set()

    def cgd_at(self, vgs: float, vds: float) -> float:
        """Эффективная Cgd(Vgs, Vds) — для построения карт ёмкости."""
        return self.capacitance_matrix(vgs, vds).cgd_f

    def cgs_at(self, vgs: float, vds: float) -> float:
        """Эффективная Cgs(Vgs, Vds)."""
        return self.capacitance_matrix(vgs, vds).cgs_f

    def cds_at(self, vgs: float, vds: float) -> float:
        """Эффективная Cds(Vgs, Vds)."""
        return self.capacitance_matrix(vgs, vds).cds_f

    def capacitances_numerical(
        self,
        vgs: float,
        vds: float,
        dv: float = 1e-3,
    ) -> CapacitanceSet:
        """
        Численные ёмкости через ``caps_from_charge_derivatives``.

        Используется для теста: численные совпадают с ``derivatives()``
        с точностью O(dv²).
        """
        return caps_from_charge_derivatives(
            self.qgs, self.qgd, self.qds, vgs, vds, dv=dv
        )

    # ------------------------------------------------------------------
    # Maxwell self-check (used in tests)
    # ------------------------------------------------------------------

    def maxwell_residual(self, vgs: float, vds: float) -> float:
        """|∂Qg/∂Vd − ∂Qd/∂Vg|, Ф. Должно быть равно нулю по построению."""
        _, d12, d21, _ = self.derivatives(vgs, vds)
        return abs(d12 - d21)

    def numerical_mixed_partial_residual(
        self, vgs: float, vds: float, dv: float = 1e-3
    ) -> float:
        """
        Численная проверка ∂²W/∂Vg∂Vd == ∂²W/∂Vd∂Vg.

        Считает смешанную производную W обоими порядками и возвращает разность.
        Должно быть < ~1e-12 Ф для гладкой коэнергии.
        """
        # ∂²W/∂Vg∂Vd = (W(+dvg,+dvd) − W(+dvg,−dvd) − W(−dvg,+dvd) + W(−dvg,−dvd)) / (4 dv²)
        w_pp = self.co_energy(vgs + dv, vds + dv)
        w_pm = self.co_energy(vgs + dv, vds - dv)
        w_mp = self.co_energy(vgs - dv, vds + dv)
        w_mm = self.co_energy(vgs - dv, vds - dv)
        mixed = float((w_pp - w_pm - w_mp + w_mm) / (4.0 * dv * dv))
        # сравним с аналитикой
        _, d12, _, _ = self.derivatives(vgs, vds)
        return abs(mixed - d12)

    # ------------------------------------------------------------------
    # Linkage with extraction-side LinearChargeModel
    # ------------------------------------------------------------------

    def to_extraction_linear_model(self) -> LinearChargeModel:
        """Линейная π-модель (без нелинейностей k_g, k_d, k_gd)."""
        from hemt.extraction.capacitance import LinearChargeModel

        p = self.params
        return LinearChargeModel(cgs_f=p.cgs0_f, cgd_f=p.cgd0_f, cds_f=p.cds0_f)


def charge_params_from_caps(
    caps: CapacitanceSet,
    *,
    vth_v: float = -2.8,
    k_g: float = 0.30,
    k_d: float = 0.20,
    k_gd: float = 0.30,
) -> ChargeParams:
    """Параметры зарядовой модели из результата экстракции ёмкостей."""
    return ChargeParams(
        cgs0_f=caps.cgs_f,
        cgd0_f=caps.cgd_f,
        cds0_f=caps.cds_f,
        vth_v=vth_v,
        k_g=k_g,
        k_d=k_d,
        k_gd=k_gd,
    )


def default_gan_4x25_charge() -> ChargeModel:
    """Эталонная зарядовая модель GaN 4×25 µm."""
    return ChargeModel(
        ChargeParams(
            cgs0_f=230e-15,
            cgd0_f=78e-15,
            cds0_f=42e-15,
            vth_v=-2.8,
        )
    )
