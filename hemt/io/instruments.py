"""
Абстракция измерительного оборудования (VNA, pulsed IV, HB, ИК).

Шаг 3.1 (глава 4) — PyVISA для реальных приборов, Mock-режим для разработки.

Mock-набор читает синтетику из ``data/synthetic/`` (без подключённых приборов).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import skrf as rf

from hemt.extraction.capacitance import HarmonicTone, LinearChargeModel
from hemt.io.ir_data import load_ir_csv
from hemt.io.iv_data import load_iv_csv
from hemt.io.synthetic_harmonic import synthesize_linear_harmonic_tones
from hemt.io.touchstone import load_touchstone

__all__ = [
    "InstrumentMode",
    "InstrumentError",
    "VNASweepConfig",
    "PulsedIVConfig",
    "HarmonicMeasureConfig",
    "InstrumentRigConfig",
    "VNAInterface",
    "PulsedIVInterface",
    "HarmonicAnalyzerInterface",
    "IRCameraInterface",
    "MockVNA",
    "MockPulsedIV",
    "MockHarmonicAnalyzer",
    "MockIRCamera",
    "PyVisaVNA",
    "InstrumentRig",
    "default_project_root",
    "create_mock_rig",
    "load_rig_config",
]


class InstrumentMode(str, Enum):
    """Режим работы с приборами."""

    MOCK = "mock"
    VISA = "visa"


class InstrumentError(RuntimeError):
    """Ошибка измерительной установки."""


@dataclass(frozen=True)
class VNASweepConfig:
    """Параметры свипа VNA."""

    freq_start_hz: float = 0.5e9
    freq_stop_hz: float = 40e9
    n_points: int = 201
    power_dbm: float = -10.0
    if_bw_hz: float = 1e3


@dataclass(frozen=True)
class PulsedIVConfig:
    """Параметры pulsed I-V."""

    vgs_v: float = -0.5
    vds_v: float = 4.0
    pulse_widths_s: tuple[float, ...] | None = None


@dataclass(frozen=True)
class HarmonicMeasureConfig:
    """Двухтональное HB-измерение."""

    freqs_hz: tuple[float, ...] = (2e9, 15e9)
    vgs_ac: tuple[complex, ...] = (0.05 + 0j, 0.04 + 0.03j)
    vds_ac: tuple[complex, ...] = (0.01 + 0j, 0.02 - 0.01j)
    vgs_v: float = -3.3
    vds_v: float = 0.0
    cgs_f: float = 230e-15
    cgd_f: float = 78e-15
    cds_f: float = 42e-15


@dataclass
class InstrumentRigConfig:
    """Конфигурация измерительной установки."""

    name: str = "hemt_mock_bench"
    kit: str = "gan_4x25"
    mode: InstrumentMode = InstrumentMode.MOCK
    data_root: Path | None = None
    visa_vna_resource: str | None = None

    def resolved_data_root(self) -> Path:
        if self.data_root is not None:
            return Path(self.data_root)
        return default_project_root() / "data" / "synthetic"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        if self.data_root is not None:
            d["data_root"] = str(self.data_root)
        return d


def default_project_root() -> Path:
    """Корень проекта HEMT (hemt/ → root)."""
    return Path(__file__).resolve().parents[2]


def _require_pyvisa():
    try:
        import pyvisa  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PyVISA не установлен. Выполните: pip install hemt-toolkit[instruments]"
        ) from exc
    import pyvisa

    return pyvisa


class VNAInterface(ABC):
    """Векторный анализатор цепей (S-параметры)."""

    @abstractmethod
    def measure_s2p(self, config: VNASweepConfig | None = None) -> rf.Network:
        """Выполнить 2-портовый свип S-параметров."""

    @abstractmethod
    def close(self) -> None:
        """Закрыть соединение с прибором."""


class PulsedIVInterface(ABC):
    """Система pulsed I-V / DC."""

    @abstractmethod
    def measure_pulsed_iv(self, config: PulsedIVConfig | None = None) -> pd.DataFrame:
        """Измерить pulsed I-V (или загрузить эквивалент)."""


class HarmonicAnalyzerInterface(ABC):
    """Гармонический / двухтональный анализ."""

    @abstractmethod
    def measure_harmonic_tones(
        self,
        config: HarmonicMeasureConfig | None = None,
    ) -> list[HarmonicTone]:
        """Получить комплексные тоны Ig, Id на заданных частотах."""


class IRCameraInterface(ABC):
    """ИК-термография."""

    @abstractmethod
    def measure_transient(self) -> pd.DataFrame:
        """Переходный или стационарный ΔT(t)."""


class MockVNA(VNAInterface):
    """Mock VNA — чтение .s2p из файла."""

    def __init__(self, s2p_path: str | Path) -> None:
        self.path = Path(s2p_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"mock VNA s2p not found: {self.path}")

    def measure_s2p(self, config: VNASweepConfig | None = None) -> rf.Network:
        _ = config
        return load_touchstone(self.path)

    def close(self) -> None:
        return None


class MockPulsedIV(PulsedIVInterface):
    """Mock pulsed IV — чтение CSV."""

    def __init__(self, csv_path: str | Path) -> None:
        self.path = Path(csv_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"mock pulsed IV csv not found: {self.path}")

    def measure_pulsed_iv(self, config: PulsedIVConfig | None = None) -> pd.DataFrame:
        df = load_iv_csv(self.path)
        if config is None:
            return df
        out = df.copy()
        if config.pulse_widths_s is not None:
            widths = set(config.pulse_widths_s)
            out = out[out["pulse_width_s"].isin(widths)]
        return out


class MockHarmonicAnalyzer(HarmonicAnalyzerInterface):
    """Mock HB — синтез тонов по линейной зарядовой модели."""

    def __init__(self, config: HarmonicMeasureConfig | None = None) -> None:
        self._default = config or HarmonicMeasureConfig()

    def measure_harmonic_tones(
        self,
        config: HarmonicMeasureConfig | None = None,
    ) -> list[HarmonicTone]:
        cfg = config or self._default
        model = LinearChargeModel(cgs_f=cfg.cgs_f, cgd_f=cfg.cgd_f, cds_f=cfg.cds_f)
        return synthesize_linear_harmonic_tones(
            model,
            freqs_hz=cfg.freqs_hz,
            vgs_ac=cfg.vgs_ac,
            vds_ac=cfg.vds_ac,
        )


class MockIRCamera(IRCameraInterface):
    """Mock ИК-камера — чтение CSV."""

    def __init__(self, csv_path: str | Path) -> None:
        self.path = Path(csv_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"mock IR csv not found: {self.path}")

    def measure_transient(self) -> pd.DataFrame:
        return load_ir_csv(self.path)


class PyVisaVNA(VNAInterface):
    """
  Обёртка PyVISA для VNA (скелет SCPI).

    Требует ``pip install hemt-toolkit[instruments]`` и настроенный
    ``resource`` (например ``TCPIP0::192.168.1.10::INSTR``).

    Note:
        Конкретные SCPI-команды зависят от модели (Keysight PNA, R&S ZVA, …).
        Переопределите ``_scpi_sweep_commands`` под ваш прибор.
    """

    def __init__(
        self,
        resource: str,
        *,
        timeout_ms: int = 30000,
        connect: bool = True,
    ) -> None:
        pyvisa = _require_pyvisa()
        self.resource_name = resource
        self._rm = pyvisa.ResourceManager()
        self._inst = None
        if connect:
            self._inst = self._rm.open_resource(resource)
            self._inst.timeout = timeout_ms

    def measure_s2p(self, config: VNASweepConfig | None = None) -> rf.Network:
        cfg = config or VNASweepConfig()
        raise NotImplementedError(
            "PyVisaVNA.measure_s2p: реализуйте SCPI для вашей модели VNA. "
            f"Запрошенный свип {cfg.freq_start_hz/1e9:.2f}–{cfg.freq_stop_hz/1e9:.2f} GHz. "
            "Для разработки используйте InstrumentMode.MOCK."
        )

    def close(self) -> None:
        if self._inst is not None:
            self._inst.close()
            self._inst = None
        if self._rm is not None:
            self._rm.close()


@dataclass
class InstrumentRig:
    """
    Измерительная установка: VNA + pulsed IV + HB + ИК.

    Example:
        >>> rig = create_mock_rig()
        >>> nets = rig.measure_deembedding_set()
        >>> "cold_fet" in nets
        True
    """

    config: InstrumentRigConfig
    vna: VNAInterface
    pulsed_iv: PulsedIVInterface
    harmonic: HarmonicAnalyzerInterface
    ir_camera: IRCameraInterface
    _kit_paths: dict[str, Path] = field(default_factory=dict, repr=False)

    def _s2p(self, name: str) -> Path:
        if name not in self._kit_paths:
            raise InstrumentError(f"unknown structure file: {name}")
        return self._kit_paths[name]

    def measure_deembedding_set(self) -> dict[str, rf.Network]:
        """Open, short, cold-FET .s2p для деэмбеддинга."""
        return {
            "open": load_touchstone(self._s2p("open")),
            "short": load_touchstone(self._s2p("short")),
            "cold_fet": load_touchstone(self._s2p("cold_fet")),
        }

    def measure_cold_fet(self, config: VNASweepConfig | None = None) -> rf.Network:
        """Свип cold-FET (или mock-файл)."""
        _ = config
        return load_touchstone(self._s2p("cold_fet"))

    def measure_pulsed_iv(self, config: PulsedIVConfig | None = None) -> pd.DataFrame:
        return self.pulsed_iv.measure_pulsed_iv(config)

    def measure_harmonic_tones(
        self,
        config: HarmonicMeasureConfig | None = None,
    ) -> list[HarmonicTone]:
        return self.harmonic.measure_harmonic_tones(config)

    def measure_ir_transient(self) -> pd.DataFrame:
        return self.ir_camera.measure_transient()

    def close(self) -> None:
        self.vna.close()

    def __enter__(self) -> InstrumentRig:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def _kit_paths(data_root: Path, kit: str) -> dict[str, Path]:
    s_dir = data_root / "s_params"
    iv_dir = data_root / "iv"
    th_dir = data_root / "thermal"
    prefix = kit
    return {
        "open": s_dir / f"{prefix}_open.s2p",
        "short": s_dir / f"{prefix}_short.s2p",
        "cold_fet": s_dir / f"{prefix}_cold_fet.s2p",
        "pulsed_iv": iv_dir / f"{prefix}_pulsed_iv.csv",
        "ir_transient": th_dir / f"{prefix}_ir_transient.csv",
        "pulsed_thermal": th_dir / f"{prefix}_pulsed_thermal.csv",
    }


def create_mock_rig(
    kit: str = "gan_4x25",
    *,
    data_root: str | Path | None = None,
    name: str | None = None,
) -> InstrumentRig:
    """
    Создать mock-установку для набора ``kit`` (например gan_4x25).

    Args:
        kit: Префикс файлов в data/synthetic.
        data_root: Корень synthetic; по умолчанию data/synthetic проекта.
        name: Имя установки.

    Returns:
        InstrumentRig в режиме MOCK.
    """
    root = Path(data_root) if data_root else default_project_root() / "data" / "synthetic"
    paths = _kit_paths(root, kit)
    cfg = InstrumentRigConfig(
        name=name or f"mock_{kit}",
        kit=kit,
        mode=InstrumentMode.MOCK,
        data_root=root,
    )
    return InstrumentRig(
        config=cfg,
        vna=MockVNA(paths["cold_fet"]),
        pulsed_iv=MockPulsedIV(paths["pulsed_iv"]),
        harmonic=MockHarmonicAnalyzer(),
        ir_camera=MockIRCamera(paths["ir_transient"]),
        _kit_paths=paths,
    )


def load_rig_config(path: str | Path) -> InstrumentRigConfig:
    """Загрузить YAML-конфиг установки."""
    import yaml

    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    mode = InstrumentMode(raw.get("mode", "mock"))
    data_root = raw.get("data_root")
    return InstrumentRigConfig(
        name=raw.get("name", "hemt_bench"),
        kit=raw.get("kit", "gan_4x25"),
        mode=mode,
        data_root=Path(data_root) if data_root else None,
        visa_vna_resource=raw.get("visa_vna_resource"),
    )
