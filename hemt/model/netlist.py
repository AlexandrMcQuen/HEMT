"""
Генерация netlist-представления полной модели HEMT.

Шаг 2.6 (раздел 3.6) — иерархическая сборка subckt для ngspice / ADS / AWR:

    HEMT_V1 (d, g, s, ta)
      ├── паразиты (Rg, Lg, Cpg, …)
      ├── HEMT_CORE (gi, di, si, tj) — Ids + Cgs/Cgd/Cds
      ├── XTRAP  TRAP_DIST
      └── XTH    THERMAL_RC
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hemt.extraction.capacitance import CapacitanceSet
from hemt.model.charges import (
    ChargeModel,
    charge_params_from_caps,
    default_gan_4x25_charge,
)
from hemt.model.dc_ids import IdsModel, ids_params_from_topology
from hemt.model.thermal import ThermalSubcircuit, default_gan_4x25_thermal
from hemt.model.topology import (
    BranchKind,
    HEMTTopology,
    SubcktLevel,
    default_gan_4x25_topology,
    topology_from_structure,
)
from hemt.model.traps import DistributedTrapModel, default_gan_4x25_traps

__all__ = [
    "HEMTCompactModel",
    "NetlistBuildOptions",
    "build_subckt",
    "write_subckt",
    "default_gan_4x25_compact_model",
    "compact_model_from_extraction",
    "netlist_param_table",
    "python_dc_reference",
]


_NODE_MAP = {"G": "g", "D": "d", "S": "s"}


@dataclass
class HEMTCompactModel:
    """Полный набор подмоделей для сборки netlist."""

    name: str
    topology: HEMTTopology
    ids: IdsModel
    charge: ChargeModel
    traps: DistributedTrapModel | None = None
    thermal: ThermalSubcircuit | None = None
    cold_bias_vgs_v: float = -3.3
    cold_bias_vds_v: float = 0.0


@dataclass(frozen=True)
class NetlistBuildOptions:
    """Опции генерации SPICE."""

    subckt_name: str = "HEMT_V1"
    include_traps: bool = True
    include_thermal: bool = True
    include_parasitic: bool = True


def _spice_node(name: str) -> str:
    return _NODE_MAP.get(name, name)


def _fmt(value: float) -> str:
    return f"{value:.6e}"


def _param_lines(model: HEMTCompactModel) -> list[str]:
    ip = model.ids.params
    cp = model.charge.params
    caps = model.charge.capacitances(model.cold_bias_vgs_v, model.cold_bias_vds_v)
    lines = [
        "* --- compact model parameters (GaN HEMT v1) ---",
        f".param hemt_vth={ip.vth_v:.6f}",
        f".param hemt_idss={ip.idss_a:.6e}",
        f".param hemt_vscale={ip.vgs_scale_v:.6f}",
        f".param hemt_vk={ip.vknee_v:.6f}",
        f".param hemt_lambda={ip.lambda_vds:.6e}",
        f".param hemt_tau_ch={ip.tau_ch_s:.6e}",
        f".param hemt_cgs={caps.cgs_f:.6e}",
        f".param hemt_cgd={caps.cgd_f:.6e}",
        f".param hemt_cds={caps.cds_f:.6e}",
        f".param hemt_kg={cp.k_g:.6f}",
        f".param hemt_kd={cp.k_d:.6f}",
    ]
    if model.thermal is not None:
        th = model.thermal
        lines.extend(
            [
                f".param hemt_rth={th.rth:.6e}",
                f".param hemt_cth={th.cth:.6e}",
                f".param hemt_alpha={th.params.alpha_per_k:.6e}",
            ]
        )
    return lines


def _parasitic_lines(topo: HEMTTopology) -> list[str]:
    lines = ["* --- parasitic network ---"]
    for br in topo.branches_by_level(SubcktLevel.PARASITIC):
        if br.value is None:
            continue
        n1 = _spice_node(br.node_pos)
        n2 = _spice_node(br.node_neg)
        val = br.value
        if br.name == "Rs" and val <= 0:
            lines.append("* Rs=0: pad s shorted to intrinsic si")
            lines.append("Rsi s si 1e-6")
            continue
        if br.kind == BranchKind.RESISTOR:
            lines.append(f"R{br.name} {n1} {n2} {_fmt(val)}")
        elif br.kind == BranchKind.INDUCTOR:
            lines.append(f"L{br.name} {n1} {n2} {_fmt(val)}")
        elif br.kind == BranchKind.CAPACITOR:
            lines.append(f"C{br.name} {n1} {n2} {_fmt(val)}")
    return lines


def _hemt_core_subckt(*, with_thermal: bool) -> list[str]:
    """Intrinsic core: Ids B-source + linear charge capacitors."""
    lines = [
        "* --- intrinsic core (Ids + charges) ---",
        ".subckt HEMT_CORE gi di si tj ta=300",
        "Vidsense di si 0",
    ]
    if with_thermal:
        ids_expr = (
            "hemt_idss*"
            "(max(V(gi,si)-hemt_vth,0)/(max(V(gi,si)-hemt_vth,0)+hemt_vscale))*"
            "tanh(max(V(di,si),0)/hemt_vk)*"
            "(1+hemt_lambda*max(V(di,si),0))*"
            "(1-hemt_alpha*(V(tj,ta)))"
        )
    else:
        ids_expr = (
            "hemt_idss*"
            "(max(V(gi,si)-hemt_vth,0)/(max(V(gi,si)-hemt_vth,0)+hemt_vscale))*"
            "tanh(max(V(di,si),0)/hemt_vk)*"
            "(1+hemt_lambda*max(V(di,si),0))"
        )
    lines.append(f"Bids di si I='{{{ids_expr}}}'")
    lines.append("Cgs gi si {hemt_cgs}")
    lines.append("Cgd gi di {hemt_cgd}")
    lines.append("Cds di si {hemt_cds}")
    lines.append(".ends HEMT_CORE")
    return lines


def _thermal_instance() -> list[str]:
    return [
        "* --- thermal feedback (Pdiss -> dT) ---",
        "Bpd pd 0 I='{max(V(di,si),0)*I(Vidsense)}'",
        "Xth pd tj ta THERMAL_RC",
    ]


def build_subckt(
    model: HEMTCompactModel,
    options: NetlistBuildOptions | None = None,
) -> str:
    """
    Собрать полный текст SPICE netlist.

    Args:
        model: Компактная модель (шаги 2.1–2.5).
        options: Опции включения подцепей.

    Returns:
        Текст .subckt для записи в файл.
    """
    opt = options or NetlistBuildOptions()
    parts: list[str] = [
        "* HEMT compact model v1 — generated by hemt.model.netlist",
        f"* Device: {model.name}",
        f"* Technology: {model.topology.technology.value}",
        "",
    ]
    parts.extend(_param_lines(model))

    if opt.include_traps and model.traps is not None:
        parts.append("")
        parts.append(model.traps.netlist_trap_subckt("TRAP_DIST"))

    if opt.include_thermal and model.thermal is not None:
        parts.append("")
        parts.append(model.thermal.netlist_thermal_subckt("THERMAL_RC"))

    parts.append("")
    parts.extend(
        _hemt_core_subckt(
            with_thermal=opt.include_thermal and model.thermal is not None,
        )
    )

    parts.append("")
    parts.append(f".subckt {opt.subckt_name} d g s ta=300")
    if opt.include_parasitic:
        parts.extend(_parasitic_lines(model.topology))
    else:
        parts.extend(
            [
                "* parasitics disabled — direct pad to intrinsic",
                "Rpad_g g gi 1e-6",
                "Rpad_d d di 1e-6",
                "Rpad_s s si 1e-6",
            ]
        )

    parts.append("Xcore gi di si tj ta HEMT_CORE")

    if opt.include_traps and model.traps is not None:
        parts.append("Xtrap gi si TRAP_DIST")

    if opt.include_thermal and model.thermal is not None:
        parts.extend(_thermal_instance())

    parts.append(f".ends {opt.subckt_name}")
    return "\n".join(parts) + "\n"


def write_subckt(
    path: str | Path,
    model: HEMTCompactModel,
    options: NetlistBuildOptions | None = None,
) -> Path:
    """Записать netlist в файл."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_subckt(model, options), encoding="utf-8")
    return out


def default_gan_4x25_compact_model() -> HEMTCompactModel:
    """Эталонная компактная модель GaN 4×25 µm."""
    from hemt.model.dc_ids import default_gan_4x25_ids

    topo = default_gan_4x25_topology()
    return HEMTCompactModel(
        name=topo.name,
        topology=topo,
        ids=default_gan_4x25_ids(),
        charge=default_gan_4x25_charge(),
        traps=default_gan_4x25_traps(),
        thermal=default_gan_4x25_thermal(),
    )


def compact_model_from_extraction(
    structure_yaml: str | Path,
    parasitics,
    *,
    capacitances: CapacitanceSet | None = None,
    traps: DistributedTrapModel | None = None,
    thermal: ThermalSubcircuit | None = None,
) -> HEMTCompactModel:
    """
    Собрать компактную модель из результатов экстракции (фаза 1).

    Args:
        structure_yaml: YAML тест-структуры.
        parasitics: ParasiticElements (шаг 1.3).
        capacitances: Ёмкости cold-FET (шаг 1.4); иначе — эталонные.
        traps: Модель ловушек (шаг 2.4).
        thermal: Тепловая подцепь (шаг 2.5).
    """
    topo = topology_from_structure(
        structure_yaml,
        parasitics,
        include_traps=traps is not None,
        include_thermal=thermal is not None,
    )
    ids = IdsModel(ids_params_from_topology(topo))
    if capacitances is not None:
        charge = ChargeModel(
            charge_params_from_caps(capacitances, vth_v=topo.vth_v, k_g=0.0, k_d=0.0)
        )
    else:
        charge = default_gan_4x25_charge()
    return HEMTCompactModel(
        name=topo.name,
        topology=topo,
        ids=ids,
        charge=charge,
        traps=traps,
        thermal=thermal,
    )


def netlist_param_table(model: HEMTCompactModel) -> dict[str, float]:
    """Словарь параметров netlist для сверки с Python."""
    caps = model.charge.capacitances(model.cold_bias_vgs_v, model.cold_bias_vds_v)
    ip = model.ids.params
    table = {
        "hemt_vth": ip.vth_v,
        "hemt_idss": ip.idss_a,
        "hemt_vscale": ip.vgs_scale_v,
        "hemt_vk": ip.vknee_v,
        "hemt_lambda": ip.lambda_vds,
        "hemt_cgs": caps.cgs_f,
        "hemt_cgd": caps.cgd_f,
        "hemt_cds": caps.cds_f,
    }
    if model.thermal is not None:
        table["hemt_rth"] = model.thermal.rth
        table["hemt_cth"] = model.thermal.cth
        table["hemt_alpha"] = model.thermal.params.alpha_per_k
    return table


def python_dc_reference(
    model: HEMTCompactModel,
    vgs_v: float,
    vds_v: float,
    *,
    delta_t_k: float = 0.0,
) -> dict[str, float]:
    """
    Эталонные значения Ids, Cgs из Python для сверки с netlist (шаг 2.7).

    Returns:
        ids_a, gm_s, gds_s, cgs_f, cgd_f, cds_f.
    """
    if model.thermal is not None:
        ids_a, gm_s, gds_s = model.thermal.evaluate_with_ids_model(
            model.ids, vgs_v, vds_v, delta_t_k
        )
    else:
        op = model.ids.evaluate(vgs_v, vds_v)
        ids_a, gm_s, gds_s = op.ids_a, op.gm_s, op.gds_s
    caps = model.charge.capacitances(vgs_v, vds_v)
    return {
        "ids_a": ids_a,
        "gm_s": gm_s,
        "gds_s": gds_s,
        "cgs_f": caps.cgs_f,
        "cgd_f": caps.cgd_f,
        "cds_f": caps.cds_f,
    }
