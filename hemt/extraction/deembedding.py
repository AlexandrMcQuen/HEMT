"""
Деэмбеддинг паразитов подложки и контактов из S-параметров.

Шаг 1.2 (раздел 2.2) — cold-режим, метод Open-Short (OS) и Open-Short-Load (OSL).

Классическая формула для 2-порта на каждой частоте:

    Y_int = [ (Y_dut - Y_open)^{-1} - (Y_short - Y_open)^{-1} ]^{-1}

где Y_open — шунтовые паразиты площадок, (Y_short - Y_open)^{-1} — матрица
последовательных паразитов Z_series.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import skrf as rf

from hemt.extraction.test_structures import (
    StructureType,
    TestStructure,
    load_structure_config,
)
from hemt.io.touchstone import load_touchstone, network_from_y, network_z0_ohm

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DeembedResult",
    "align_networks",
    "intrinsic_y_open_short",
    "deembed_open_short",
    "deembed_osl",
    "cold_fet_deembed",
    "load_structure_network",
]


@dataclass
class DeembedResult:
    """Результат деэмбеддинга cold-FET."""

    intrinsic: rf.Network
    structure: TestStructure
    method: str
    references: dict[str, str]


def _inv2x2(m: NDArray) -> NDArray:
    """Обращение 2×2 Y/Z-матрицы по оси частоты."""
    a = m[:, 0, 0]
    b = m[:, 0, 1]
    c = m[:, 1, 0]
    d = m[:, 1, 1]
    det = a * d - b * c
    if np.any(np.abs(det) < 1e-30):
        raise ValueError("singular 2x2 matrix encountered during deembedding")
    out = np.zeros_like(m)
    out[:, 0, 0] = d / det
    out[:, 0, 1] = -b / det
    out[:, 1, 0] = -c / det
    out[:, 1, 1] = a / det
    return out


def align_networks(*networks: rf.Network) -> list[rf.Network]:
    """
    Выровнять частотную сетку нескольких Network.

    Все сети интерполируются на частоты первой сети в списке.

    Args:
        *networks: Один или более ``skrf.Network``.

    Returns:
        Список сетей с одинаковой осью частот.

    Raises:
        ValueError: Если список пуст.
    """
    if not networks:
        raise ValueError("at least one network required")
    reference = networks[0]
    aligned: list[rf.Network] = [reference]
    for net in networks[1:]:
        if net.frequency == reference.frequency:
            aligned.append(net)
        else:
            aligned.append(net.interpolate(reference.frequency))
    return aligned


def intrinsic_y_open_short(
    y_dut: NDArray,
    y_open: NDArray,
    y_short: NDArray,
) -> NDArray:
    """
    Вычислить внутреннюю Y-матрицу методом open-short.

    Args:
        y_dut: Измеренная Y 2-порта DUT, форма (n_freq, 2, 2).
        y_open: Y структуры open.
        y_short: Y структуры short.

    Returns:
        Y_int — деэмбеддированная внутренняя матрица.
    """
    if y_dut.shape != y_open.shape or y_dut.shape != y_short.shape:
        raise ValueError("Y-matrix shapes must match")
    if y_dut.ndim != 3 or y_dut.shape[1:] != (2, 2):
        raise ValueError("expected Y shape (n_freq, 2, 2)")

    y_dut_a = y_dut - y_open
    y_short_a = y_short - y_open
    return _inv2x2(_inv2x2(y_dut_a) - _inv2x2(y_short_a))


def deembed_open_short(
    device_net: rf.Network,
    open_net: rf.Network,
    short_net: rf.Network,
    z0: float | None = None,
) -> rf.Network:
    """
    Деэмбеддинг 2-порта методом Open-Short.

    Args:
        device_net: Измеренная сеть (cold-FET или DUT).
        open_net: Калибровочная open-структура.
        short_net: Калибровочная short-структура.
        z0: Опорное сопротивление; по умолчанию из device_net.

    Returns:
        Деэмбеддированная intrinsic-сеть.
    """
    ref_z0 = z0 if z0 is not None else network_z0_ohm(device_net)
    dut, open_aligned, short_aligned = align_networks(
        device_net, open_net, short_net
    )
    y_int = intrinsic_y_open_short(dut.y, open_aligned.y, short_aligned.y)
    freq_hz = dut.frequency.f
    return network_from_y(freq_hz, y_int, z0=ref_z0)


def deembed_osl(
    device_net: rf.Network,
    open_net: rf.Network,
    short_net: rf.Network,
    load_net: rf.Network | None = None,
    z0: float | None = None,
) -> rf.Network:
    """
    Деэмбеддинг Open-Short-Load.

    При наличии load-структуры выполняется проверка согласованности
    (|S11_load| < 0.5 на средней частоте) и применяется тот же OS-алгоритм.
    Load используется как контроль калибровки; для 2-порта HEMT основной
    метод — open-short по cold-FET.

    Args:
        device_net: Измеренная сеть.
        open_net: Open-структура.
        short_net: Short-структура.
        load_net: Опциональная load/through-структура для контроля.
        z0: Опорное сопротивление.

    Returns:
        Деэмбеддированная intrinsic-сеть.
    """
    if load_net is not None:
        load_aligned = align_networks(device_net, load_net)[1]
        mid = len(load_aligned.f) // 2
        s11 = float(np.abs(load_aligned.s[mid, 0, 0]))
        if s11 > 0.5:
            raise ValueError(
                f"load structure |S11|={s11:.3f} too high for OSL validation"
            )
    return deembed_open_short(device_net, open_net, short_net, z0=z0)


def load_structure_network(
    structure_name: str,
    data_dir: str | Path,
    suffix: str = ".s2p",
) -> rf.Network:
    """
    Загрузить Touchstone по имени структуры.

    Args:
        structure_name: Имя файла без расширения (например ``gan_4x25_open``).
        data_dir: Каталог с .s2p файлами.
        suffix: Расширение Touchstone.

    Returns:
        Загруженная сеть.
    """
    path = Path(data_dir) / f"{structure_name}{suffix}"
    return load_touchstone(path)


def cold_fet_deembed(
    cold_fet_net: rf.Network,
    cold_structure: TestStructure | str | Path,
    data_dir: str | Path,
    *,
    load_net: rf.Network | None = None,
    use_osl: bool = False,
) -> DeembedResult:
    """
    Деэмбеддинг cold-FET по конфигурации структуры (шаг 1.2 + 1.1).

    Загружает open/short/thru из ``deembedding_refs`` YAML-конфигурации
    и применяет open-short деэмбеддинг.

    Args:
        cold_fet_net: Измеренные S-параметры cold-FET.
        cold_structure: TestStructure, путь к YAML или имя структуры.
        data_dir: Каталог с Touchstone-файлами.
        load_net: Опциональная load-структура для OSL.
        use_osl: Если True — вызов deembed_osl вместо deembed_open_short.

    Returns:
        DeembedResult с intrinsic-сетью.

    Raises:
        ValueError: Неверный тип структуры или отсутствуют ссылки.
    """
    if isinstance(cold_structure, (str, Path)):
        path = Path(cold_structure)
        if path.suffix in {".yaml", ".yml"}:
            structure = load_structure_config(path)
        else:
            structure = load_structure_config(
                Path(data_dir).parent / "structures" / f"{cold_structure}.yaml"
            )
    else:
        structure = cold_structure

    if structure.structure_type != StructureType.COLD_FET:
        raise ValueError(
            f"expected cold_fet structure, got {structure.structure_type.value}"
        )

    refs = structure.deembedding_refs
    for key in ("open", "short"):
        if key not in refs:
            raise ValueError(f"cold_fet structure missing deembedding_refs['{key}']")

    open_net = load_structure_network(refs["open"], data_dir)
    short_net = load_structure_network(refs["short"], data_dir)

    if use_osl and load_net is not None:
        intrinsic = deembed_osl(cold_fet_net, open_net, short_net, load_net)
        method = "osl"
    else:
        intrinsic = deembed_open_short(
            cold_fet_net, open_net, short_net, z0=structure.port_map.z0_ohm
        )
        method = "open_short"

    return DeembedResult(
        intrinsic=intrinsic,
        structure=structure,
        method=method,
        references=dict(refs),
    )
