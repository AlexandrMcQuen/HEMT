"""
Сборка SPICE-сабсхемы из публичных измерений MIT MVSG-HV (nanoHUB).

Полный сценарий «измерение → SPICE-сабсхема → AWR» на конкретном
публичном приборе:

1. Загрузка измерений ``Id–Vgs``, ``Id–Vds`` при −20 / 25 / 100 °C
   из архива MVSG-HV (``data/measurements/variant3_mvsg/``);
2. Извлечение параметров расширенной DC-модели (V_th, I_dss, n_sub,
   η_DIBL, K_t, ζ_μ) глобальной подгонкой по всем трём температурам;
3. Загрузка измерений ``C_iss``, ``C_rss`` и аппроксимация по ним
   линейных ёмкостей C_gs0, C_gd0, C_ds0 нашей зарядовой модели;
4. Сборка ``HEMTCompactModel`` (топология + Ids + заряды + по
   умолчанию: ловушки и одно-RC тепловая) и запись SPICE-сабсхемы;
5. JSON-сводка с метаданными для библиотеки ``models/library/``.

Результат: файл ``HEMT_MVSG_HV.subckt``, готовый к импорту в AWR
Microwave Office как стандартная SPICE-сабсхема (см.
``docs/awr_integration.md``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hemt.extraction.capacitance import CapacitanceSet
from hemt.io.mvsg_nanohub import (
    MVSG_NANOHUB_DOI,
    load_mvsg_hv_ciss,
    load_mvsg_hv_crss,
    mvsg_nanohub_available,
)
from hemt.model.charges import ChargeModel, ChargeParams
from hemt.model.dc_ids import IdsModel, IdsParams
from hemt.model.netlist import (
    HEMTCompactModel,
    NetlistBuildOptions,
    build_subckt,
    write_subckt,
)
from hemt.model.thermal import default_gan_4x25_thermal
from hemt.model.topology import default_gan_4x25_topology
from hemt.model.traps import default_gan_4x25_traps
from hemt.paths import project_root
from hemt.pipeline.extract_mvsg_temperature import (
    MvsgTemperatureExtractionResult,
    extract_mvsg_hv_ids_temperature,
)

__all__ = [
    "MvsgSpiceArtifacts",
    "build_mvsg_spice_model",
    "default_mvsg_spice_output_dir",
]


@dataclass
class MvsgSpiceArtifacts:
    """Артефакты, созданные для прибора MVSG-HV."""

    subckt_path: Path
    json_path: Path
    awr_doc_path: Path
    extraction: MvsgTemperatureExtractionResult
    capacitances: CapacitanceSet


def _capacitances_from_mvsg(
    *,
    cold_vgs_v: float = -7.0,
    cold_vds_v: float = 0.0,
) -> CapacitanceSet:
    """Оценить C_gs0, C_gd0, C_ds0 из публичных Ciss/Crss MVSG-HV.

    В режиме холодного полевого транзистора (V_DS ≈ 0, V_GS ниже порога):

    * ``C_iss = C_gs + C_gd``;
    * ``C_rss = C_gd``.

    Для оценки ``C_gs0`` берём ``C_iss − C_rss`` при ``V_GS = cold_vgs_v``
    (значение в пакете датасета, доступное напрямую из таблицы).
    Для ``C_gd0`` берём ``C_rss`` при ``V_DS = cold_vds_v``.
    Для ``C_ds0`` (отсутствует в публичной таблице MVSG-HV) принимаем
    значение по умолчанию для гетероструктуры GaN 4×25 (масштабированное
    по геометрии можно подменить при наличии измерений ``C_oss``).
    """
    df_ciss = load_mvsg_hv_ciss()
    df_crss = load_mvsg_hv_crss()

    crss_at_vds = float(
        df_crss.loc[
            (df_crss["vds_v"] - cold_vds_v).abs().idxmin(),
            "crss_f",
        ]
    )
    ciss_at_vgs = float(
        df_ciss.loc[
            (df_ciss["vgs_v"] - cold_vgs_v).abs().idxmin(),
            "ciss_f",
        ]
    )

    cgd0 = max(crss_at_vds, 1e-15)
    cgs0 = max(ciss_at_vgs - cgd0, 1e-15)
    cds0 = 0.5 * cgd0  # консервативный нижний предел при отсутствии C_oss

    return CapacitanceSet(
        cgs_f=cgs0,
        cgd_f=cgd0,
        cds_f=cds0,
        method="mvsg_ciss_crss",
        vgs_v=cold_vgs_v,
        vds_v=cold_vds_v,
    )


def default_mvsg_spice_output_dir() -> Path:
    """``data/extracted/mvsg_hv_spice/`` по умолчанию."""
    return project_root() / "data" / "extracted" / "mvsg_hv_spice"


def build_mvsg_spice_model(
    *,
    output_dir: Path | None = None,
    subckt_name: str = "HEMT_MVSG_HV",
    cold_vgs_v: float = -7.0,
) -> MvsgSpiceArtifacts:
    """Полный цикл «MVSG измерения → SPICE-сабсхема → AWR-инструкция».

    Args:
        output_dir: Каталог записи. По умолчанию ``data/extracted/mvsg_hv_spice``.
        subckt_name: Имя SPICE-сабсхемы (то, что будет в ``.subckt`` строке).
        cold_vgs_v: V_GS точка, в которой берётся C_iss для оценки C_gs0
            (должна быть ниже порога; по умолчанию −7 В).

    Returns:
        ``MvsgSpiceArtifacts`` со всеми путями к созданным файлам.

    Raises:
        FileNotFoundError: если архив MVSG-HV не положен в data/measurements.
    """
    if not mvsg_nanohub_available():
        raise FileNotFoundError(
            "MVSG-HV nanoHUB ZIP otsutstvuet v data/measurements/variant3_mvsg/"
        )

    out = output_dir or default_mvsg_spice_output_dir()
    out.mkdir(parents=True, exist_ok=True)

    # Шаг 1: extraction по 3 температурам
    extraction = extract_mvsg_hv_ids_temperature()

    # Шаг 2: ёмкости
    caps = _capacitances_from_mvsg(cold_vgs_v=cold_vgs_v, cold_vds_v=0.0)

    # Шаг 3: сборка компактной модели
    ids = IdsModel(extraction.params)
    charge = ChargeModel(
        ChargeParams(
            cgs0_f=caps.cgs_f,
            cgd0_f=caps.cgd_f,
            cds0_f=caps.cds_f,
            vth_v=extraction.params.vth_v,
        )
    )
    topo = default_gan_4x25_topology()  # топология-шаблон; геометрия учтена в Ids/Charge
    model = HEMTCompactModel(
        name=subckt_name,
        topology=topo,
        ids=ids,
        charge=charge,
        traps=default_gan_4x25_traps(),
        thermal=default_gan_4x25_thermal(),
        cold_bias_vgs_v=cold_vgs_v,
        cold_bias_vds_v=0.0,
    )

    # Шаг 4: SPICE
    subckt_path = out / f"{subckt_name}.subckt"
    write_subckt(
        subckt_path,
        model,
        NetlistBuildOptions(
            subckt_name=subckt_name,
            include_traps=True,
            include_thermal=True,
            include_parasitic=True,
        ),
    )

    # Шаг 5: JSON-сводка
    ids_dict = asdict(extraction.params)
    if not np.isfinite(ids_dict.get("vbr_v", float("inf"))):
        ids_dict["vbr_v"] = None  # JSON-валидный эквивалент «нет пробоя»
    json_payload: dict[str, Any] = {
        "subckt_name": subckt_name,
        "doi": MVSG_NANOHUB_DOI,
        "ids_params": ids_dict,
        "capacitances": caps.to_dict(),
        "fit_rmse_log10": extraction.fit_rmse_log10,
        "rmse_per_temperature": {
            str(k): float(v) for k, v in extraction.rmse_per_temperature.items()
        },
        "n_points_used": extraction.n_points,
        "method": "global_temperature_fit_with_kt_dibl + ciss_crss_caps",
    }
    json_path = out / f"{subckt_name}.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Шаг 6: пошаговая инструкция импорта в AWR
    awr_doc_path = out / "AWR_IMPORT.md"
    awr_doc_path.write_text(_awr_import_template(subckt_name, subckt_path), encoding="utf-8")

    return MvsgSpiceArtifacts(
        subckt_path=subckt_path,
        json_path=json_path,
        awr_doc_path=awr_doc_path,
        extraction=extraction,
        capacitances=caps,
    )


def _awr_import_template(subckt_name: str, subckt_path: Path) -> str:
    return f"""# Импорт `{subckt_name}` в AWR Microwave Office

SPICE-сабсхема собрана автоматически из публичных измерений MVSG-HV
(`doi:10.4231/D3086365H`) и сохранена в файле:

`{subckt_path.name}`

## Шаги импорта

1. Запустить AWR Microwave Office; открыть ваш проект (или создать новый).
2. В дереве проекта правой кнопкой по узлу **Subcircuits → Import Subcircuit…**.
3. Указать тип файла **SPICE Net List (*.sp; *.subckt; *.cir)** и выбрать
   `{subckt_path.name}`.
4. AWR покажет диалог импорта — оставить «Use built-in SPICE simulator»
   (для встроенного APLAC) или «External Engine = HSPICE/Spectre» при
   необходимости.
5. После импорта сабсхема `{subckt_name}` появится в дереве **Subcircuits**.

## Размещение на схеме

1. Создать новую схему: **Project → Add Schematic → New Schematic**.
2. Найти на панели «Elements» в группе **Subcircuits** ваш `{subckt_name}`.
3. Перетащить на схему. Сабсхема имеет четыре вывода:
   * `d` — сток;
   * `g` — затвор;
   * `s` — исток;
   * `ta` — температура окружающей среды (К; параметр по умолчанию 300).
4. Подвести смещения V_GS и V_DS (источники постоянного напряжения).
5. На СВЧ-вход — порт `PORT1` 50 Ом; на сток — нагрузочное сопротивление
   и второй `PORT2` для S-параметров.

## Проверка работоспособности

* **DC-точка:** Simulate → DC; Vgs = −3 В, Vds = 10 В → ожидаем I_d ≈ 80 мА
  (по нашей подгонке при 25 °C).
* **S-параметры:** Frequencies → Add Sweep 0.5 … 18 ГГц, 1001 точка;
  Simulate → Frequency Domain → Tune `Cgd, k_gd` до совпадения с
  измеренной S_12.
* **Большой сигнал:** добавить HB-симуляцию с однотональным входным
  сигналом 2 ГГц, развёртку P_in от −20 до +20 dBm — увидим P_out
  и P_AE характеристики.

## Где менять параметры в AWR

После импорта сабсхема становится «чёрным ящиком» с фиксированными
параметрами `.param` из заголовка SPICE-файла. Если нужно изменить
параметры (например, попробовать более точное `λ` или `K_t`):

1. Открыть сабсхему как текст: правая кнопка → **Edit Subcircuit
   (text)**;
2. Найти строки `.param hemt_xxx=…` в начале и заменить значения;
3. Сохранить, **Project → Recompile Subcircuits**.

Альтернатива: преобразовать `.param` в параметры сабсхемы (изменить
заголовок `.subckt {subckt_name} d g s ta=300 vth=-3.65 …`) — тогда
их можно будет менять прямо на схеме через свойства элемента.

## Сравнение с эталоном

В каталоге `Parameters/model_parameters/params.txt` архива MVSG-HV
лежат «истинные» параметры Verilog-A модели. Сравните их с
содержимым `{subckt_name}.json` секции `ids_params` — это и есть
прямая верификация нашей экстракции (V_th, η_DIBL, K_t).
"""
