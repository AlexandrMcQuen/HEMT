"""
Эквивалентная small-signal схема HEMT — паразитные элементы.

Шаг 1.3 (раздел 2.3) — Rs, Rd, Rg, Cpg, Cpd, Lg_int, Lg_ext.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

__all__ = ["ParasiticElements"]


@dataclass(frozen=True)
class ParasiticElements:
    """
    Паразитные элементы контактов и площадок HEMT.

    Attributes:
        rg_ohm: Сопротивление затвора (внешняя ветвь).
        rd_ohm: Сопротивление стока.
        rs_ohm: Сопротивление истока (0 для 2-портовой измерительной схемы).
        cpg_f: Ёмкость площадки затвора.
        cpd_f: Ёмкость площадки стока.
        cpgd_f: Поперечная ёмкость между площадками.
        lg_total_h: Полная индуктивность затвора (Lg_int + Lg_ext).
        lg_int_h: Внутренняя индуктивность затвора (под площадкой).
        lg_ext_h: Внешняя индуктивность линии затвора.
        ld_h: Индуктивность линии стока.
        f_res_hz: Частота резонанса, использованная для разделения Lg.
    """

    rg_ohm: float
    rd_ohm: float
    rs_ohm: float
    cpg_f: float
    cpd_f: float
    cpgd_f: float
    lg_total_h: float
    lg_int_h: float
    lg_ext_h: float
    ld_h: float
    f_res_hz: float

    def to_dict(self) -> dict[str, float]:
        """Сериализация в словарь."""
        return asdict(self)
