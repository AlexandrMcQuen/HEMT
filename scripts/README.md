# Скрипты HEMT Toolkit

Запуск из **корня репозитория** (`d:\HEMT`):

```bash
.venv\Scripts\activate
python scripts/<папка>/<файл>.py
```

У каждого `.py` в начале файла — подробная подпись (что / зачем / где в коде).

## Каталог файлов

### `extraction/` — экстракция (глава 2)

| Файл | Назначение | Библиотека |
|------|------------|------------|
| `structures.py` | YAML тест-структур, de-embed kit | `hemt/extraction/test_structures.py` |
| `deembedding.py` | Open-short деэмбеддинг S-params | `hemt/extraction/deembedding.py` |
| `parasitic_rlc.py` | Rg, Lg, Cpg, Cpd | `hemt/extraction/parasitic_rlc.py` |
| `capacitance.py` | Cgs, Cgd, Cds, гармоники | `hemt/extraction/capacitance.py` |
| `traps.py` | Экстракция ловушек | `hemt/extraction/traps.py` |
| `thermal.py` | Rth, Cth из pulsed IV | `hemt/extraction/thermal.py` |
| `run_pipeline.py` | Весь pipeline гл. 2 разом | `hemt/extraction/chapter2_pipeline.py` |

### `model/` — компактная модель (глава 3)

| Файл | Назначение | Библиотека |
|------|------------|------------|
| `topology.py` | Иерархия subckt | `hemt/model/topology.py` |
| `dc_ids.py` | Ids(Vgs,Vds) | `hemt/model/dc_ids.py` |
| `charges.py` | Cgs(V), Cgd(V) | `hemt/model/charges.py` |
| `traps.py` | Подцепь ловушек | `hemt/model/traps.py` |
| `thermal.py` | Тепловая RC-подцепь | `hemt/model/thermal.py` |
| `netlist.py` | Сборка HEMT_V1 | `hemt/model/netlist.py` |
| `dc_validation.py` | Python vs netlist | `hemt/model/validate_dc.py` |

### `validation/` — верификация (глава 4)

| Файл | Назначение | Библиотека |
|------|------------|------------|
| `instruments.py` | Mock VNA+SMU | `hemt/io/instruments.py` |
| `extract_all.py` | Только синтетика → `data/extracted/gan_4x25/` | `hemt/pipeline/extract_all.py` |
| **`run_extraction.py`** | **Синтетика + MVSG-HV IV** | `extract_all` + `extract_mvsg_hv` |
| `devices.py` | Реестр gan_4x25 / gan_8x50 | `hemt/validation/devices.py` |
| `metrics.py` | Ошибки S-params | `hemt/validation/metrics.py` |
| `circuits.py` | PA 2-stage + mixer | `hemt/circuits/` |

### `reports/` — отчёты → `reports/`

| Файл | Выход | Библиотека |
|------|-------|------------|
| `validation_report.py` | `reports/validation/` | `hemt/pipeline/validation_report.py` |
| `external_validation.py` | `reports/external_validation/` | `hemt/pipeline/external_validation.py` |
| `comprehensive_report.py` | `reports/comprehensive/` | `hemt/pipeline/comprehensive_report.py` |

### `deployment/` — внедрение (глава 5)

| Файл | Назначение | Библиотека |
|------|------------|------------|
| `cli.py` | CLI `hemt-extract` | `hemt/cli.py` |
| `library.py` | Сборка `models/library/` | `hemt/model/library.py` |
| `awr_import.py` | Инструкция импорта в AWR | `hemt/model/library.py` |

### `applications/pa_25ghz/`

| Файл | Назначение |
|------|------------|
| `run_pa_example.py` | PA 25 ГГц, Pin–Pout, PAE |
| `pa_design.yaml` | Спецификация PA (устройства, частота, цели) |

---

## Порядок запуска

1. `extraction/*` → понять модули по отдельности → `run_pipeline.py`
2. `model/*` → `netlist.py` → `dc_validation.py`
3. **`validation/run_extraction.py`** → `reports/comprehensive_report.py`
4. `deployment/library.py` → `awr_import.py`
5. `applications/pa_25ghz/run_pa_example.py`

Подробнее: [docs/USER_GUIDE_RU.md](../docs/USER_GUIDE_RU.md).
