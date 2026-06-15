"""
Адаптер для измерений из TCAD (Sentaurus, Silvaco Atlas, Cogenda Genius, …).

Идея проста: TCAD пакет выгружает те же типы файлов, что и реальный
лабораторный стенд (Touchstone .s2p и табличные CSV), поэтому достаточно
поместить их в каталог проекта с фиксированными именами — и весь пайплайн
извлечения параметров (``hemt.pipeline.extract_all``) запустится без
изменений.

Поддерживаемые входные форматы:

* ``.s2p`` — S-параметры (Touchstone). Sentaurus сохраняет их прямо
  через ``Mixed-Mode → Touchstone``; Silvaco — через ``MIXEDMODE`` +
  ``LOG OUTFILE``; Cogenda Genius — через ``RFExport``.
* ``.csv`` — постоянноточные I-V (``pulse_width_s, vgs_v, vds_v, id_a``).
  Получается из развёрток в TCAD (или их экспорта в Excel→CSV).
* ``.csv`` — переходные DT(t) для извлечения тепловой постоянной времени
  (``time_s, delta_t_k``).

Структура каталога (см. ``ensure_tcad_layout``):

::

    data/measurements/<имя_прибора>/
        s_params/
            <имя_прибора>_open.s2p
            <имя_прибора>_short.s2p
            <имя_прибора>_cold_fet.s2p
        iv/
            <имя_прибора>_pulsed_iv.csv
        thermal/
            <имя_прибора>_ir_transient.csv

Использование (Python):

    >>> from hemt.io.tcad_adapter import build_tcad_rig
    >>> from hemt.pipeline.extract_all import extract_from_rig
    >>> with build_tcad_rig("my_gan_4x25") as rig:
    ...     result = extract_from_rig(rig)

Через CLI:

    hemt-extract extract -d my_gan_4x25 \\
        --data data/measurements/my_gan_4x25 \\
        --rig-config configs/tcad_rig.yaml
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from hemt.io.instruments import (
    InstrumentMode,
    InstrumentRig,
    InstrumentRigConfig,
    MockHarmonicAnalyzer,
    MockIRCamera,
    MockPulsedIV,
    MockVNA,
    HarmonicMeasureConfig,
)
from hemt.paths import project_root

__all__ = [
    "TcadLayout",
    "default_tcad_root",
    "tcad_kit_paths",
    "ensure_tcad_layout",
    "tcad_layout_status",
    "build_tcad_rig",
    "TCAD_README_TEMPLATE",
]


@dataclass(frozen=True)
class TcadLayout:
    """Карта файлов одного TCAD-эксперимента."""

    kit: str
    root: Path
    s_open: Path
    s_short: Path
    s_cold_fet: Path
    pulsed_iv: Path
    ir_transient: Path

    def all_paths(self) -> dict[str, Path]:
        return {
            "s_open": self.s_open,
            "s_short": self.s_short,
            "s_cold_fet": self.s_cold_fet,
            "pulsed_iv": self.pulsed_iv,
            "ir_transient": self.ir_transient,
        }


def default_tcad_root() -> Path:
    """Каталог по умолчанию для TCAD-выгрузок: ``data/measurements``."""
    return project_root() / "data" / "measurements"


def tcad_kit_paths(kit: str, root: Path | None = None) -> TcadLayout:
    """Вернуть пути ко всем файлам одного TCAD-набора."""
    base = (root or default_tcad_root()) / kit
    return TcadLayout(
        kit=kit,
        root=base,
        s_open=base / "s_params" / f"{kit}_open.s2p",
        s_short=base / "s_params" / f"{kit}_short.s2p",
        s_cold_fet=base / "s_params" / f"{kit}_cold_fet.s2p",
        pulsed_iv=base / "iv" / f"{kit}_pulsed_iv.csv",
        ir_transient=base / "thermal" / f"{kit}_ir_transient.csv",
    )


def ensure_tcad_layout(kit: str, root: Path | None = None) -> TcadLayout:
    """Создать пустую структуру каталогов и положить README-шаблон.

    Это удобно перед тем, как переносить TCAD-выгрузки: достаточно вызвать
    функцию один раз и поместить файлы в подсказанные пути.
    """
    layout = tcad_kit_paths(kit, root=root)
    layout.root.mkdir(parents=True, exist_ok=True)
    (layout.root / "s_params").mkdir(exist_ok=True)
    (layout.root / "iv").mkdir(exist_ok=True)
    (layout.root / "thermal").mkdir(exist_ok=True)
    readme = layout.root / "README_TCAD.md"
    if not readme.is_file():
        readme.write_text(
            TCAD_README_TEMPLATE.format(kit=kit), encoding="utf-8"
        )
    return layout


def tcad_layout_status(
    kit: str,
    root: Path | None = None,
    *,
    required: Iterable[str] = ("s_open", "s_short", "s_cold_fet", "pulsed_iv"),
) -> dict[str, dict[str, object]]:
    """Проверить, какие файлы уже есть.

    ``ir_transient`` по умолчанию не требуется (тепловая подмодель —
    дополнительный этап). Возвращает словарь ``{role: {path, exists, size_bytes}}``.
    """
    layout = tcad_kit_paths(kit, root=root)
    status: dict[str, dict[str, object]] = {}
    for role, p in layout.all_paths().items():
        ok = p.is_file()
        status[role] = {
            "path": str(p),
            "exists": ok,
            "size_bytes": p.stat().st_size if ok else 0,
            "required": role in set(required),
        }
    return status


def build_tcad_rig(
    kit: str,
    *,
    root: Path | None = None,
    harmonic: HarmonicMeasureConfig | None = None,
) -> InstrumentRig:
    """Собрать ``InstrumentRig`` поверх TCAD-выгрузок.

    Args:
        kit: Имя устройства, оно же префикс файлов.
        root: Корневой каталог измерений. По умолчанию ``data/measurements``.
        harmonic: Конфигурация HB-тонов (TCAD редко выгружает гармоники,
            поэтому используется аналитический mock; на качестве экстракции
            паразитов и DC это не сказывается).

    Returns:
        ``InstrumentRig`` в режиме ``MOCK`` (файловый источник данных).

    Raises:
        FileNotFoundError: Если хотя бы один обязательный файл отсутствует.
    """
    layout = tcad_kit_paths(kit, root=root)
    status = tcad_layout_status(kit, root=root)
    missing = [
        role for role, info in status.items()
        if info["required"] and not info["exists"]
    ]
    if missing:
        details = "\n".join(
            f"  - {role}: {status[role]['path']}" for role in missing
        )
        raise FileNotFoundError(
            f"TCAD layout incomplete for kit '{kit}'. Missing required files:\n{details}\n"
            f"Run hemt.io.tcad_adapter.ensure_tcad_layout('{kit}') and place files there."
        )

    cfg = InstrumentRigConfig(
        name=f"tcad_{kit}",
        kit=kit,
        mode=InstrumentMode.MOCK,
        data_root=layout.root,
    )

    ir_camera = (
        MockIRCamera(layout.ir_transient)
        if layout.ir_transient.is_file()
        else _FallbackIR()
    )
    return InstrumentRig(
        config=cfg,
        vna=MockVNA(layout.s_cold_fet),
        pulsed_iv=MockPulsedIV(layout.pulsed_iv),
        harmonic=MockHarmonicAnalyzer(harmonic),
        ir_camera=ir_camera,
        _kit_paths={
            "open": layout.s_open,
            "short": layout.s_short,
            "cold_fet": layout.s_cold_fet,
            "pulsed_iv": layout.pulsed_iv,
            "ir_transient": layout.ir_transient,
        },
    )


class _FallbackIR:
    """Заглушка ИК-камеры: возвращает один отсчёт с ΔT=0 при отсутствии файла.

    Этого достаточно, чтобы пайплайн извлечения паразитов и DC работал без
    тепловой подмодели; запускайте extract с ``--no-thermal``, если хотите
    избежать этого ответвления полностью.
    """

    def measure_transient(self):
        import pandas as pd

        return pd.DataFrame({"time_s": [0.0, 1.0e-6], "delta_t_k": [0.0, 0.0]})


TCAD_README_TEMPLATE = """# TCAD measurement layout: `{kit}`

Этот каталог принимает выгрузки из TCAD (Sentaurus, Silvaco Atlas,
Cogenda Genius) для дальнейшего пропуска через `hemt-extract`. Структура
файлов совпадает с той, что используется реальным лабораторным стендом —
нужно лишь подставить экспортированные TCAD-файлы.

## Что положить

| Роль | Путь | Содержимое |
|------|------|------------|
| Open | `s_params/{kit}_open.s2p` | S-параметры открытой структуры (контактные площадки и подводящие линии без транзистора) |
| Short | `s_params/{kit}_short.s2p` | S-параметры короткозамкнутой структуры |
| Cold-FET | `s_params/{kit}_cold_fet.s2p` | S-параметры холодного полевого транзистора (V_DS = 0, V_GS ≤ V_th) |
| Pulsed I-V | `iv/{kit}_pulsed_iv.csv` | Pulsed/DC I-V; столбцы: `pulse_width_s, vgs_v, vds_v, id_a` |
| ΔT(t) | `thermal/{kit}_ir_transient.csv` | (опц.) Переходный нагрев; столбцы: `time_s, delta_t_k` |

Если ΔT(t) отсутствует, используйте `extract --no-thermal`.

## Где это в TCAD

* **Sentaurus Device** (Synopsys): см. `Sentaurus → Mixed-Mode → AC Sweep`
  для S-параметров, `Inspect → save_csv` для I-V, `transient_thermo.cmd`
  для ΔT(t).
* **Silvaco Atlas**: блок `MIXEDMODE` + `.S2P` файл (LOG SECTION),
  встроенные команды `solve` для I-V, расширение `LATTICE_HEAT` для ΔT(t).
* **Cogenda Genius**: `genius -RFExport` для S-параметров, стандартные
  ASCII-выгрузки I-V и `Transient` для теплового анализа.

## Запуск экстракции

```bash
hemt-extract extract -d {kit} --data data/measurements/{kit} --export-model
hemt-extract validate-dc -d {kit}
```

## Сверка с истиной

Если в TCAD-симуляции были заданы известные физические параметры
(подвижность, концентрация легирования, ширина запрещённой зоны и т.п.),
их следует записать в `truth.json` рядом с этим README — в этом случае
скрипт `scripts/reports/comprehensive_report.py` автоматически добавит
секцию сравнения «истина (TCAD) ↔ извлечённые параметры».
"""
