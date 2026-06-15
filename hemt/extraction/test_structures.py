"""
Топология тестовых структур для DC и СВЧ измерений.

Шаг 1.1 (раздел 2.1) — Open, Short, Thru, Cold-FET, multifinger HEMT.

Структуры Open/Short/Thru используются для деэмбеддинга паразитов подложки
и контактных площадок. Cold-FET (Vds = 0, Vgs << Vth) — для извлечения
паразитных ёмкостей и индуктивностей без проводимости канала.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "StructureType",
    "GateGeometry",
    "SubstrateParams",
    "PortMap",
    "ColdBias",
    "TestStructure",
    "load_structure_config",
    "save_structure_config",
    "describe_cold_fet_bias",
    "total_gate_width_um",
    "validate_structure",
    "create_deembedding_kit",
    "write_deembedding_kit",
]


class StructureType(str, Enum):
    """Тип калибровочной или измерительной структуры на wafer."""

    OPEN = "open"
    SHORT = "short"
    THRU = "thru"
    COLD_FET = "cold_fet"
    DUT = "dut"


class Technology(str, Enum):
    """Технология активного слоя HEMT."""

    GAN_ON_SIC = "gan_on_sic"
    GAAS_PHEMT = "gaas_phemt"
    INP_HEMT = "inp_hemt"


@dataclass(frozen=True)
class GateGeometry:
  """
  Геометрия затвора multifinger HEMT.

  Attributes:
      nf: Число пальцев затвора.
      wf_um: Ширина одного пальца, мкм.
      lg_um: Длина затвора, мкм.
  """

  nf: int
  wf_um: float
  lg_um: float

  def __post_init__(self) -> None:
      if self.nf < 1:
          raise ValueError(f"nf must be >= 1, got {self.nf}")
      if self.wf_um <= 0:
          raise ValueError(f"wf_um must be > 0, got {self.wf_um}")
      if self.lg_um <= 0:
          raise ValueError(f"lg_um must be > 0, got {self.lg_um}")


@dataclass(frozen=True)
class SubstrateParams:
  """Параметры подложки для расчёта линий передачи и паразитов."""

  name: str
  thickness_um: float
  epsilon_r: float

  def __post_init__(self) -> None:
      if not self.name.strip():
          raise ValueError("substrate name must be non-empty")
      if self.thickness_um <= 0:
          raise ValueError(f"thickness_um must be > 0, got {self.thickness_um}")
      if self.epsilon_r <= 0:
          raise ValueError(f"epsilon_r must be > 0, got {self.epsilon_r}")


@dataclass(frozen=True)
class PortMap:
  """Соответствие портов VNA выводам транзистора."""

  port1: str
  port2: str
  z0_ohm: float = 50.0

  def __post_init__(self) -> None:
      allowed = {"gate", "drain", "source"}
      if self.port1 not in allowed or self.port2 not in allowed:
          raise ValueError(f"ports must be in {allowed}")
      if self.port1 == self.port2:
          raise ValueError("port1 and port2 must differ")
      if self.z0_ohm <= 0:
          raise ValueError(f"z0_ohm must be > 0, got {self.z0_ohm}")


@dataclass(frozen=True)
class ColdBias:
  """
  Точки смещения холодного режима для СВЧ-измерений.

  Холодный режим: Vds = 0, |Vgs - Vth| достаточно велико, канал закрыт.
  """

  vds_v: float
  vgs_v: float
  vth_v: float
  margin_v: float

  @property
  def is_cold(self) -> bool:
      """True, если выполнены условия холодного режима."""
      return self.vds_v == 0.0 and self.vgs_v < self.vth_v - 1e-9


@dataclass
class TestStructure:
  """
  Полное описание тестовой структуры для деэмбеддинга и экстракции.

  Attributes:
      name: Уникальное имя структуры на wafer.
      structure_type: open / short / thru / cold_fet / dut.
      technology: Технология HEMT.
      geometry: Геометрия затвора (для cold_fet и dut).
      substrate: Подложка.
      port_map: Карта портов для 2-портовых S-параметров.
      vth_v: Пороговое напряжение, В (для cold_fet / dut).
      cold_bias: Смещение cold-режима (только cold_fet).
      deembedding_refs: Имена open/short/thru для данной структуры.
      metadata: Произвольные метаданные (маска, дата, wafer id).
  """

  __test__ = False  # не собирать pytest-ом (имя класса начинается с Test)

  name: str
  structure_type: StructureType
  technology: Technology
  geometry: GateGeometry | None
  substrate: SubstrateParams
  port_map: PortMap = field(default_factory=lambda: PortMap("gate", "drain"))
  vth_v: float | None = None
  cold_bias: ColdBias | None = None
  deembedding_refs: dict[str, str] = field(default_factory=dict)
  metadata: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
      """Сериализация в словарь, пригодный для YAML."""
      data: dict[str, Any] = {
          "name": self.name,
          "structure_type": self.structure_type.value,
          "technology": self.technology.value,
          "substrate": asdict(self.substrate),
          "port_map": asdict(self.port_map),
          "deembedding_refs": dict(self.deembedding_refs),
          "metadata": dict(self.metadata),
      }
      if self.geometry is not None:
          data["geometry"] = asdict(self.geometry)
      if self.vth_v is not None:
          data["vth_v"] = self.vth_v
      if self.cold_bias is not None:
          data["cold_bias"] = {
              "vds_v": self.cold_bias.vds_v,
              "vgs_v": self.cold_bias.vgs_v,
              "vth_v": self.cold_bias.vth_v,
              "margin_v": self.cold_bias.margin_v,
          }
      return data

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> TestStructure:
      """Десериализация из словаря (YAML)."""
      geometry = None
      if "geometry" in data and data["geometry"] is not None:
          geometry = GateGeometry(**data["geometry"])

      cold_bias = None
      if "cold_bias" in data and data["cold_bias"] is not None:
          cb = data["cold_bias"]
          cold_bias = ColdBias(
              vds_v=float(cb["vds_v"]),
              vgs_v=float(cb["vgs_v"]),
              vth_v=float(cb["vth_v"]),
              margin_v=float(cb.get("margin_v", 0.0)),
          )

      port_raw = data.get("port_map") or {"port1": "gate", "port2": "drain", "z0_ohm": 50.0}
      port_map = PortMap(**port_raw)

      return cls(
          name=str(data["name"]),
          structure_type=StructureType(data["structure_type"]),
          technology=Technology(data["technology"]),
          geometry=geometry,
          substrate=SubstrateParams(**data["substrate"]),
          port_map=port_map,
          vth_v=float(data["vth_v"]) if data.get("vth_v") is not None else None,
          cold_bias=cold_bias,
          deembedding_refs=dict(data.get("deembedding_refs") or {}),
          metadata=dict(data.get("metadata") or {}),
      )


def total_gate_width_um(geometry: GateGeometry) -> float:
  """
  Полная ширина затвора multifinger транзистора.

  Args:
      geometry: Геометрия с Nf пальцами шириной Wf.

  Returns:
      Wtot = Nf * Wf, мкм.
  """
  return geometry.nf * geometry.wf_um


def describe_cold_fet_bias(
    vth_v: float,
    margin_v: float = 0.5,
    vds_v: float = 0.0,
) -> ColdBias:
  """
  Расчёт смещения холодного режима по пороговому напряжению.

  Условие: Vds = 0, Vgs = Vth - margin (канал закрыт, измеряются паразиты).

  Args:
      vth_v: Пороговое напряжение, В.
      margin_v: Запас ниже Vth, В (положительное число).
      vds_v: Напряжение сток-исток; для cold-режима должно быть 0.

  Returns:
      ColdBias с рассчитанным Vgs.

  Raises:
      ValueError: При некорректных аргументах.
  """
  if margin_v <= 0:
      raise ValueError(f"margin_v must be > 0, got {margin_v}")
  if vds_v != 0.0:
      raise ValueError(f"cold FET requires vds_v = 0, got {vds_v}")

  vgs_v = vth_v - margin_v
  return ColdBias(vds_v=0.0, vgs_v=vgs_v, vth_v=vth_v, margin_v=margin_v)


def validate_structure(structure: TestStructure) -> None:
  """
  Проверка согласованности конфигурации структуры.

  Raises:
      ValueError: Если конфигурация некорректна.
  """
  if not structure.name.strip():
      raise ValueError("structure name must be non-empty")

  needs_geometry = structure.structure_type in (
      StructureType.COLD_FET,
      StructureType.DUT,
  )
  if needs_geometry and structure.geometry is None:
      raise ValueError(f"{structure.structure_type.value} requires geometry")

  if not needs_geometry and structure.geometry is not None:
      raise ValueError(
          f"{structure.structure_type.value} must not define geometry"
      )

  if structure.structure_type == StructureType.COLD_FET:
      if structure.vth_v is None:
          raise ValueError("cold_fet requires vth_v")
      if structure.cold_bias is None:
          raise ValueError("cold_fet requires cold_bias")
      if not structure.cold_bias.is_cold:
          raise ValueError("cold_bias does not satisfy cold FET conditions")
      refs = structure.deembedding_refs
      for key in ("open", "short", "thru"):
          if key not in refs:
              raise ValueError(f"cold_fet requires deembedding_refs['{key}']")

  if structure.structure_type == StructureType.DUT:
      if structure.geometry is None:
          raise ValueError("dut requires geometry")
      refs = structure.deembedding_refs
      for key in ("open", "short", "thru", "cold_fet"):
          if key not in refs:
              raise ValueError(f"dut requires deembedding_refs['{key}']")


def load_structure_config(yaml_path: str | Path) -> TestStructure:
  """
  Загрузка YAML-конфигурации тестовой структуры.

  Args:
      yaml_path: Путь к .yaml файлу.

  Returns:
      Проверенная структура TestStructure.
  """
  path = Path(yaml_path)
  if not path.is_file():
      raise FileNotFoundError(f"structure config not found: {path}")

  with path.open(encoding="utf-8") as fh:
      data = yaml.safe_load(fh)

  if not isinstance(data, dict):
      raise ValueError(f"YAML root must be a mapping: {path}")

  structure = TestStructure.from_dict(data)
  validate_structure(structure)
  return structure


def save_structure_config(structure: TestStructure, yaml_path: str | Path) -> Path:
  """
  Сохранение конфигурации в YAML.

  Args:
      structure: Проверенная структура.
      yaml_path: Путь для записи.

  Returns:
      Путь к записанному файлу.
  """
  validate_structure(structure)
  path = Path(yaml_path)
  path.parent.mkdir(parents=True, exist_ok=True)

  with path.open("w", encoding="utf-8") as fh:
      yaml.safe_dump(
          structure.to_dict(),
          fh,
          allow_unicode=True,
          sort_keys=False,
          default_flow_style=False,
      )
  return path


def create_deembedding_kit(
    base_name: str,
    technology: Technology,
    geometry: GateGeometry,
    substrate: SubstrateParams,
    vth_v: float,
    cold_margin_v: float = 0.5,
) -> dict[str, TestStructure]:
  """
  Создание полного набора структур OSL + Cold-FET для одной геометрии.

  Args:
      base_name: Базовое имя (например ``gan_4x25``).
      technology: Технология HEMT.
      geometry: Геометрия multifinger затвора.
      substrate: Параметры подложки.
      vth_v: Пороговое напряжение, В.
      cold_margin_v: Запас для Vgs в cold-режиме, В.

  Returns:
      Словарь open, short, thru, cold_fet, dut.
  """
  open_name = f"{base_name}_open"
  short_name = f"{base_name}_short"
  thru_name = f"{base_name}_thru"
  cold_name = f"{base_name}_cold_fet"
  dut_name = f"{base_name}_dut"

  osl_refs: dict[str, str] = {}
  cold_refs = {"open": open_name, "short": short_name, "thru": thru_name}
  dut_refs = {**cold_refs, "cold_fet": cold_name}

  cold_bias = describe_cold_fet_bias(vth_v=vth_v, margin_v=cold_margin_v)

  kit = {
      "open": TestStructure(
          name=open_name,
          structure_type=StructureType.OPEN,
          technology=technology,
          geometry=None,
          substrate=substrate,
          deembedding_refs=osl_refs,
      ),
      "short": TestStructure(
          name=short_name,
          structure_type=StructureType.SHORT,
          technology=technology,
          geometry=None,
          substrate=substrate,
          deembedding_refs=osl_refs,
      ),
      "thru": TestStructure(
          name=thru_name,
          structure_type=StructureType.THRU,
          technology=technology,
          geometry=None,
          substrate=substrate,
          deembedding_refs=osl_refs,
          metadata={"thru_length_um": geometry.lg_um * 4},
      ),
      "cold_fet": TestStructure(
          name=cold_name,
          structure_type=StructureType.COLD_FET,
          technology=technology,
          geometry=geometry,
          substrate=substrate,
          vth_v=vth_v,
          cold_bias=cold_bias,
          deembedding_refs=cold_refs,
      ),
      "dut": TestStructure(
          name=dut_name,
          structure_type=StructureType.DUT,
          technology=technology,
          geometry=geometry,
          substrate=substrate,
          vth_v=vth_v,
          deembedding_refs=dut_refs,
      ),
  }

  for structure in kit.values():
      validate_structure(structure)

  return kit


def write_deembedding_kit(
    directory: str | Path,
    kit: dict[str, TestStructure],
) -> list[Path]:
  """
  Запись набора структур в каталог YAML-файлов.

  Args:
      directory: Целевой каталог.
      kit: Набор из create_deembedding_kit.

  Returns:
      Список путей к записанным файлам.
  """
  out_dir = Path(directory)
  written: list[Path] = []
  for structure in kit.values():
      path = out_dir / f"{structure.name}.yaml"
      written.append(save_structure_config(structure, path))
  return written
