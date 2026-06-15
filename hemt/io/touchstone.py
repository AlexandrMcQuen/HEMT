"""
Загрузка и сохранение Touchstone-файлов S-параметров.

Шаг 1.2 — обёртка над scikit-rf для единообразного API пакета.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import skrf as rf

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "load_touchstone",
    "save_touchstone",
    "network_from_s",
    "network_from_y",
    "network_z0_ohm",
]


def load_touchstone(path: str | Path) -> rf.Network:
    """
    Загрузить Touchstone (.s1p, .s2p, ...) в scikit-rf Network.

    Args:
        path: Путь к файлу Touchstone.

    Returns:
        Объект ``skrf.Network``.

    Raises:
        FileNotFoundError: Файл не найден.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"touchstone file not found: {file_path}")
    return rf.Network(str(file_path))


def save_touchstone(network: rf.Network, path: str | Path) -> Path:
    """
    Сохранить Network в Touchstone-файл.

    Args:
        network: Сеть scikit-rf.
        path: Путь для записи.

    Returns:
        Путь к записанному файлу.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    network.write_touchstone(str(out))
    return out


def _port_z0(z0: float, n_freq: int, n_ports: int = 2) -> np.ndarray:
    """z0 формы (n_freq, n_ports) для совместимости с scikit-rf I/O."""
    return np.full((n_freq, n_ports), z0, dtype=float)


def network_from_s(
    frequency_hz: NDArray,
    s: NDArray,
    z0: float = 50.0,
) -> rf.Network:
    """
    Создать Network из массива S-параметров.

    Args:
        frequency_hz: Вектор частот, Гц.
        s: S-матрица формы (n_freq, n_ports, n_ports).
        z0: Опорное сопротивление, Ом.

    Returns:
        Объект ``skrf.Network``.
    """
    freq = rf.Frequency.from_f(frequency_hz, unit="Hz")
    n_freq = len(frequency_hz)
    n_ports = s.shape[-1]
    return rf.Network(frequency=freq, s=s, z0=_port_z0(z0, n_freq, n_ports))


def network_from_y(
    frequency_hz: NDArray,
    y: NDArray,
    z0: float = 50.0,
) -> rf.Network:
    """
    Создать Network из массива Y-параметров.

    Args:
        frequency_hz: Вектор частот, Гц.
        y: Y-матрица формы (n_freq, n_ports, n_ports), См.
        z0: Опорное сопротивление, Ом.

    Returns:
        Объект ``skrf.Network``.
    """
    freq = rf.Frequency.from_f(frequency_hz, unit="Hz")
    n_freq = len(frequency_hz)
    n_ports = y.shape[-1]
    network = rf.Network(frequency=freq, z0=_port_z0(z0, n_freq, n_ports))
    network.y = y
    return network


def network_z0_ohm(network: rf.Network) -> float:
    """Извлечь скалярное опорное сопротивление из Network."""
    z = np.asarray(network.z0)
    return float(np.real(z.flat[0]))

