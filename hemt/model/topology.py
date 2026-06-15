"""
Базовая топология HEMT и система уравнений.

Шаг 2.1 (раздел 3.1) — GaN-on-SiC / GaAs pHEMT, иерархическая subckt-схема:
внешние контакты G–D–S → паразитная оболочка → intrinsic 3-портовое ядро.

После деэмбеддинга (глава 2) измерительная 2-портовая схема приводится
к эквивалентной 3-портовой intrinsic-модели с узлами gi, di, si.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from hemt.core.equivalent_circuit import ParasiticElements
from hemt.extraction.test_structures import (
    GateGeometry,
    Technology,
    TestStructure,
    load_structure_config,
    total_gate_width_um,
)

__all__ = [
    "BranchKind",
    "SubcktLevel",
    "ModelBranch",
    "NodalEquation",
    "TopologyEquations",
    "HEMTTopology",
    "build_standard_branches",
    "topology_from_structure",
    "default_gan_4x25_topology",
]


class SubcktLevel(str, Enum):
    """Уровень иерархии компактной модели."""

    PARASITIC = "parasitic"
    INTRINSIC = "intrinsic"
    TRAPS = "traps"
    THERMAL = "thermal"


class BranchKind(str, Enum):
    """Тип ветви в топологии."""

    RESISTOR = "R"
    INDUCTOR = "L"
    CAPACITOR = "C"
    CURRENT = "I"
    CHARGE = "Q"
    TRAP_RC = "trap_rc"
    THERMAL_RC = "thermal_rc"


# Внешние контакты и intrinsic-узлы (3-портовая схема после деэмбеддинга)
EXTERNAL_PORTS: tuple[str, ...] = ("G", "D", "S")
INTRINSIC_NODES: tuple[str, ...] = ("gi", "di", "si")
THERMAL_NODES: tuple[str, ...] = ("tj", "ta")
REFERENCE_NODE = "0"


@dataclass(frozen=True)
class ModelBranch:
    """
    Описание одной ветви эквивалентной схемы.

    Attributes:
        name: Имя элемента (например ``Rg``, ``Cgs``).
        kind: Физический тип ветви.
        node_pos: Узел «+» / вход тока.
        node_neg: Узел «−» / выход тока (часто ``0`` или ``S``).
        parameter: Имя параметра в словаре модели.
        value: Численное значение (СИ); ``None`` для нелинейных ветвей.
        subckt: Уровень иерархии.
        equation: Уравнение связи (для документации / netlist).
    """

    name: str
    kind: BranchKind
    node_pos: str
    node_neg: str
    parameter: str
    subckt: SubcktLevel
    equation: str
    value: float | None = None


@dataclass(frozen=True)
class NodalEquation:
    """Уравнение Кирхгофа для токов (KCL) в узле."""

    node: str
    expression: str
    terms: tuple[str, ...]


@dataclass(frozen=True)
class TopologyEquations:
    """Система уравнений топологии HEMT (§3.1)."""

    kcl: tuple[NodalEquation, ...]
    constitutive: tuple[str, ...]
    state_variables: tuple[str, ...]
    unknowns: tuple[str, ...]


@dataclass
class HEMTTopology:
    """
    Иерархическая топология компактной SPICE-модели HEMT.

    Attributes:
        name: Имя экземпляра / DUT.
        technology: Технология (GaN-on-SiC, GaAs pHEMT, …).
        geometry: Геометрия затвора Nf×Wf×Lg.
        parasitics: Паразитные элементы из экстракции (шаг 1.3).
        branches: Полный список ветвей subckt.
        vth_v: Пороговое напряжение, В.
        include_traps: Включена ли подцепь ловушек (шаг 2.4).
        include_thermal: Включена ли тепловая подцепь (шаг 2.5).
    """

    name: str
    technology: Technology
    geometry: GateGeometry
    parasitics: ParasiticElements
    branches: tuple[ModelBranch, ...]
    vth_v: float
    include_traps: bool = False
    include_thermal: bool = False
    _intermediate_nodes: tuple[str, ...] = field(default_factory=tuple, repr=False)

    @property
    def total_width_um(self) -> float:
        """Суммарная ширина затвора Nf × Wf, мкм."""
        return total_gate_width_um(self.geometry)

    def all_nodes(self) -> tuple[str, ...]:
        """Все узлы схемы (без опорного ``0``)."""
        nodes: set[str] = set(EXTERNAL_PORTS) | set(INTRINSIC_NODES)
        nodes.update(self._intermediate_nodes)
        if self.include_thermal:
            nodes.update(THERMAL_NODES)
        for br in self.branches:
            nodes.add(br.node_pos)
            if br.node_neg not in ("0",):
                nodes.add(br.node_neg)
        return tuple(sorted(nodes))

    def external_ports(self) -> tuple[str, ...]:
        return EXTERNAL_PORTS

    def intrinsic_nodes(self) -> tuple[str, ...]:
        return INTRINSIC_NODES

    def branches_by_level(self, level: SubcktLevel) -> tuple[ModelBranch, ...]:
        return tuple(b for b in self.branches if b.subckt == level)

    def nodal_connectivity(self) -> dict[str, list[str]]:
        """Смежность узлов через ветви (для визуализации)."""
        adj: dict[str, set[str]] = {n: set() for n in self.all_nodes()}
        for br in self.branches:
            a, b = br.node_pos, br.node_neg
            if b == "0":
                continue
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        return {k: sorted(v) for k, v in adj.items()}

    def kcl_equations(self) -> tuple[NodalEquation, ...]:
        """
        KCL в промежуточных и intrinsic-узлах.

        Внешние порты G, D, S — граничные условия (напряжения источников).
        Узел ``0`` — опорный.
        """
        eqs: list[NodalEquation] = []

        # Промежуточные узлы затвора и стока
        eqs.append(
            NodalEquation(
                node="g_feed",
                expression="I_Rg + I_Lg_ext = 0",
                terms=("I_Rg", "I_Lg_ext"),
            )
        )
        eqs.append(
            NodalEquation(
                node="g_int",
                expression="I_Lg_ext + I_Lg_int + I_Cpg = 0",
                terms=("I_Lg_ext", "I_Lg_int", "I_Cpg"),
            )
        )
        eqs.append(
            NodalEquation(
                node="d_feed",
                expression="I_Rd + I_Ld = 0",
                terms=("I_Rd", "I_Ld"),
            )
        )

        # Intrinsic-узлы
        eqs.append(
            NodalEquation(
                node="gi",
                expression="I_Lg_int + I_Cpg + I_Qgs + I_Qgd + I_trap_g = 0",
                terms=("I_Lg_int", "I_Cpg", "I_Qgs", "I_Qgd", "I_trap_g"),
            )
        )
        eqs.append(
            NodalEquation(
                node="di",
                expression="I_Ld + I_Cpd + I_Ids + I_Qgd + I_Qds + I_trap_d = 0",
                terms=("I_Ld", "I_Cpd", "I_Ids", "I_Qgd", "I_Qds", "I_trap_d"),
            )
        )
        eqs.append(
            NodalEquation(
                node="si",
                expression="I_Rs + I_Ids + I_Qgs + I_Qds = 0",
                terms=("I_Rs", "I_Ids", "I_Qgs", "I_Qds"),
            )
        )

        if self.include_thermal:
            eqs.append(
                NodalEquation(
                    node="tj",
                    expression="I_Rth + I_Cth = Pdiss",
                    terms=("I_Rth", "I_Cth", "Pdiss"),
                )
            )

        return tuple(eqs)

    def constitutive_relations(self) -> tuple[str, ...]:
        """Уравнения связи для ветвей (constitutive relations)."""
        linear: list[str] = []
        for br in self.branches:
            if br.kind == BranchKind.RESISTOR:
                linear.append(f"V_{br.name} = I_{br.name} * {br.parameter}")
            elif br.kind == BranchKind.INDUCTOR:
                linear.append(f"V_{br.name} = L_{br.name} * dI_{br.name}/dt")
            elif br.kind == BranchKind.CAPACITOR:
                linear.append(f"I_{br.name} = C_{br.name} * dV_{br.name}/dt")

        nonlinear = [
            "Vgs = V(gi) - V(si)",
            "Vds = V(di) - V(si)",
            "Ids = Ids(Vgs, Vds, Tj)  # шаг 2.2",
            "Qgs = Qgs(Vgs, Vds);  I_Qgs = dQgs/dt  # шаг 2.3",
            "Qgd = Qgd(Vgs, Vds);  I_Qgd = dQgd/dt",
            "Qds = Qds(Vgs, Vds);  I_Qds = dQds/dt",
        ]
        if self.include_traps:
            nonlinear.append("dQtrap/dt = (Qss - Qtrap) / tau_trap(Ec, T)  # шаг 2.4")
        if self.include_thermal:
            nonlinear.extend(
                [
                    "Pdiss = Vds * Ids",
                    "Tj = Ta + dtj;  dTj/dt = (Pdiss - dtj/Rth) / Cth  # шаг 2.5",
                ]
            )
        return tuple(linear + nonlinear)

    def equation_system(self) -> TopologyEquations:
        """Полная система уравнений для §3.1."""
        state = ["Vgs", "Vds", "Ids", "Qgs", "Qgd", "Qds"]
        unknowns = list(state)
        if self.include_traps:
            state.append("Qtrap")
            unknowns.append("Qtrap")
        if self.include_thermal:
            state.extend(["Tj", "Pdiss"])
            unknowns.extend(["Tj", "dtj"])

        return TopologyEquations(
            kcl=self.kcl_equations(),
            constitutive=self.constitutive_relations(),
            state_variables=tuple(state),
            unknowns=tuple(unknowns),
        )

    def validate(self) -> None:
        """Проверить согласованность топологии."""
        nodes = set(self.all_nodes())
        for br in self.branches:
            if br.node_pos not in nodes and br.node_pos != "0":
                raise ValueError(f"unknown node_pos {br.node_pos!r} in branch {br.name}")
            if br.node_neg not in nodes and br.node_neg not in ("0", "S"):
                raise ValueError(f"unknown node_neg {br.node_neg!r} in branch {br.name}")

        if not any(b.name == "Ids" for b in self.branches):
            raise ValueError("intrinsic branch Ids is required")

        parasitic_names = {b.name for b in self.branches_by_level(SubcktLevel.PARASITIC)}
        for required in ("Rg", "Rd", "Cpg", "Cpd"):
            if required not in parasitic_names:
                raise ValueError(f"missing parasitic branch {required}")

    def to_dataframe(self) -> pd.DataFrame:
        """Таблица ветвей для ноутбука / диссертации."""
        rows: list[dict[str, Any]] = []
        for br in self.branches:
            rows.append(
                {
                    "name": br.name,
                    "kind": br.kind.value,
                    "subckt": br.subckt.value,
                    "node_pos": br.node_pos,
                    "node_neg": br.node_neg,
                    "parameter": br.parameter,
                    "value": br.value,
                    "equation": br.equation,
                }
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "technology": self.technology.value,
            "geometry": asdict(self.geometry),
            "vth_v": self.vth_v,
            "total_width_um": self.total_width_um,
            "include_traps": self.include_traps,
            "include_thermal": self.include_thermal,
            "external_ports": list(EXTERNAL_PORTS),
            "intrinsic_nodes": list(INTRINSIC_NODES),
            "branches": [asdict(b) for b in self.branches],
        }


def build_standard_branches(
    parasitics: ParasiticElements,
    *,
    include_traps: bool = False,
    include_thermal: bool = False,
) -> tuple[ModelBranch, ...]:
    """
    Построить стандартный набор ветвей HEMT subckt.

    Топология затвора: G → Rg → Lg_ext → Lg_int → gi, с шунтом Cpg на S.
    Сток: D → Rd → Ld → di, шунт Cpd на S.
    Исток: S → Rs → si (Rs может быть 0 в 2-портовой схеме).

    Args:
        parasitics: Извлечённые паразитные элементы.
        include_traps: Добавить placeholder RC-ловушек.
        include_thermal: Добавить Rth, Cth.

    Returns:
        Кортеж ветвей всех уровней иерархии.
    """
    p = parasitics
    branches: list[ModelBranch] = [
        ModelBranch(
            name="Rg",
            kind=BranchKind.RESISTOR,
            node_pos="G",
            node_neg="g_feed",
            parameter="rg_ohm",
            value=p.rg_ohm,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Rg = I_Rg * rg_ohm",
        ),
        ModelBranch(
            name="Lg_ext",
            kind=BranchKind.INDUCTOR,
            node_pos="g_feed",
            node_neg="g_int",
            parameter="lg_ext_h",
            value=p.lg_ext_h,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Lg_ext = lg_ext_h * dI_Lg_ext/dt",
        ),
        ModelBranch(
            name="Lg_int",
            kind=BranchKind.INDUCTOR,
            node_pos="g_int",
            node_neg="gi",
            parameter="lg_int_h",
            value=p.lg_int_h,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Lg_int = lg_int_h * dI_Lg_int/dt",
        ),
        ModelBranch(
            name="Cpg",
            kind=BranchKind.CAPACITOR,
            node_pos="gi",
            node_neg="S",
            parameter="cpg_f",
            value=p.cpg_f,
            subckt=SubcktLevel.PARASITIC,
            equation="I_Cpg = cpg_f * d(V_gi - V_S)/dt",
        ),
        ModelBranch(
            name="Cpgd",
            kind=BranchKind.CAPACITOR,
            node_pos="G",
            node_neg="D",
            parameter="cpgd_f",
            value=p.cpgd_f,
            subckt=SubcktLevel.PARASITIC,
            equation="I_Cpgd = cpgd_f * d(V_G - V_D)/dt",
        ),
        ModelBranch(
            name="Rd",
            kind=BranchKind.RESISTOR,
            node_pos="D",
            node_neg="d_feed",
            parameter="rd_ohm",
            value=p.rd_ohm,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Rd = I_Rd * rd_ohm",
        ),
        ModelBranch(
            name="Ld",
            kind=BranchKind.INDUCTOR,
            node_pos="d_feed",
            node_neg="di",
            parameter="ld_h",
            value=p.ld_h,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Ld = ld_h * dI_Ld/dt",
        ),
        ModelBranch(
            name="Cpd",
            kind=BranchKind.CAPACITOR,
            node_pos="di",
            node_neg="S",
            parameter="cpd_f",
            value=p.cpd_f,
            subckt=SubcktLevel.PARASITIC,
            equation="I_Cpd = cpd_f * d(V_di - V_S)/dt",
        ),
        ModelBranch(
            name="Rs",
            kind=BranchKind.RESISTOR,
            node_pos="S",
            node_neg="si",
            parameter="rs_ohm",
            value=p.rs_ohm,
            subckt=SubcktLevel.PARASITIC,
            equation="V_Rs = I_Rs * rs_ohm",
        ),
        ModelBranch(
            name="Ids",
            kind=BranchKind.CURRENT,
            node_pos="di",
            node_neg="si",
            parameter="Ids",
            value=None,
            subckt=SubcktLevel.INTRINSIC,
            equation="Ids = Ids(Vgs, Vds, Tj)",
        ),
        ModelBranch(
            name="Qgs",
            kind=BranchKind.CHARGE,
            node_pos="gi",
            node_neg="si",
            parameter="Qgs",
            value=None,
            subckt=SubcktLevel.INTRINSIC,
            equation="I_Qgs = dQgs(Vgs,Vds)/dt",
        ),
        ModelBranch(
            name="Qgd",
            kind=BranchKind.CHARGE,
            node_pos="gi",
            node_neg="di",
            parameter="Qgd",
            value=None,
            subckt=SubcktLevel.INTRINSIC,
            equation="I_Qgd = dQgd(Vgs,Vds)/dt",
        ),
        ModelBranch(
            name="Qds",
            kind=BranchKind.CHARGE,
            node_pos="di",
            node_neg="si",
            parameter="Qds",
            value=None,
            subckt=SubcktLevel.INTRINSIC,
            equation="I_Qds = dQds(Vgs,Vds)/dt",
        ),
    ]

    if include_traps:
        branches.append(
            ModelBranch(
                name="Trap_RC",
                kind=BranchKind.TRAP_RC,
                node_pos="gi",
                node_neg="si",
                parameter="trap",
                value=None,
                subckt=SubcktLevel.TRAPS,
                equation="dQtrap/dt = (Qss - Qtrap) / tau_trap",
            )
        )

    if include_thermal:
        branches.extend(
            [
                ModelBranch(
                    name="Rth",
                    kind=BranchKind.THERMAL_RC,
                    node_pos="tj",
                    node_neg="ta",
                    parameter="rth_k_per_w",
                    value=None,
                    subckt=SubcktLevel.THERMAL,
                    equation="dtj = Pdiss * rth_k_per_w",
                ),
                ModelBranch(
                    name="Cth",
                    kind=BranchKind.THERMAL_RC,
                    node_pos="tj",
                    node_neg="ta",
                    parameter="cth_j_per_k",
                    value=None,
                    subckt=SubcktLevel.THERMAL,
                    equation="dTj/dt = (Pdiss - dtj/Rth) / Cth",
                ),
            ]
        )

    return tuple(branches)


def topology_from_structure(
    structure: TestStructure | Path | str,
    parasitics: ParasiticElements,
    *,
    include_traps: bool = False,
    include_thermal: bool = False,
) -> HEMTTopology:
    """
    Собрать топологию из конфигурации тест-структуры и экстрагированных паразитов.

    Args:
        structure: TestStructure или путь к YAML (cold_fet / dut).
        parasitics: Результат шага 1.3.
        include_traps: Включить подцепь ловушек.
        include_thermal: Включить тепловую подцепь.

    Returns:
        HEMTTopology, готовый к шагам 2.2–2.6.
    """
    if not isinstance(structure, TestStructure):
        structure = load_structure_config(structure)

    if structure.geometry is None:
        raise ValueError(f"structure {structure.name!r} has no geometry")
    if structure.vth_v is None:
        raise ValueError(f"structure {structure.name!r} has no vth_v")

    branches = build_standard_branches(
        parasitics,
        include_traps=include_traps,
        include_thermal=include_thermal,
    )

    return HEMTTopology(
        name=structure.name,
        technology=structure.technology,
        geometry=structure.geometry,
        parasitics=parasitics,
        branches=branches,
        vth_v=structure.vth_v,
        include_traps=include_traps,
        include_thermal=include_thermal,
        _intermediate_nodes=("g_feed", "g_int", "d_feed"),
    )


def default_gan_4x25_topology(
    *,
    include_traps: bool = False,
    include_thermal: bool = False,
) -> HEMTTopology:
    """Топология по умолчанию для тестов и примеров (GaN 4×25 µm)."""
    root = Path(__file__).resolve().parents[2]
    cfg = root / "data" / "structures" / "gan_4x25_cold_fet.yaml"
    parasitics = ParasiticElements(
        rg_ohm=1.5,
        rd_ohm=1.2,
        rs_ohm=0.0,
        cpg_f=80e-15,
        cpd_f=60e-15,
        cpgd_f=5e-15,
        lg_total_h=90e-12,
        lg_int_h=45e-12,
        lg_ext_h=45e-12,
        ld_h=35e-12,
        f_res_hz=28e9,
    )
    return topology_from_structure(
        cfg,
        parasitics,
        include_traps=include_traps,
        include_thermal=include_thermal,
    )
