# HEMT Toolkit

Программный комплекс для кандидатской диссертации:

**«Разработка эффективных SPICE-моделей новых активных элементов
монолитных интегральных схем СВЧ и методов извлечения их параметров»**

## Назначение

Пакет на Python, реализующий полный цикл исследования и моделирования
HEMT-приборов:

- извлечение паразитных и внутренних параметров из электрических измерений;
- сборка компактной SPICE-модели с физически согласованным набором
  подмоделей (заряды по Максвеллу, расширенный ток стока, ловушки,
  тепловая инерция);
- верификация на синтетических, открытых публичных и (по необходимости)
  собственных измеренных данных;
- автоматизация цепочки «измерение → параметры → SPICE-сабсхема → AWR».

## Ключевая научная новизна

| № | Положение | Реализация |
|---|---|---|
| 1 | Раздельное извлечение внутренней и внешней индуктивностей затвора по резонансу | `hemt/extraction/parasitic_rlc.py` |
| 2 | Симметрический по Максвеллу зарядовый описатель прибора через функцию коэнергии | `hemt/model/charges.py` |
| 3 | Извлечение R_s из прямосмещённого холодного полевого транзистора (улучшение Dambrine) | `hemt/extraction/dambrine.py` |
| 4 | Распределение постоянных времени ловушек методом NNLS с регуляризацией Тихонова | `hemt/extraction/traps.py` |
| 5 | Многосекционная фостерова тепловая подмодель и проверка самосогласованности | `hemt/core/foster_thermal.py`, `hemt/validation/self_consistency.py` |
| 6 | Расширенная компактная модель тока стока: подпорог, DIBL, температурный сдвиг, мягкий пробой | `hemt/model/dc_ids.py` |

Подробное описание — [`docs/NOVELTY.md`](docs/NOVELTY.md).
Положения, выносимые на защиту — [`docs/thesis_defense_points.md`](docs/thesis_defense_points.md).
Литературный обзор (HTML, ~42 страницы) — [`docs/literature_review/index.html`](docs/literature_review/index.html).

## Структура проекта

```
HEMT/
├── hemt/                   # Библиотека Python
│   ├── core/               #   ParasiticElements, ThermalParams, FosterThermalParams
│   ├── model/              #   dc_ids, charges, traps, thermal, netlist, library
│   ├── extraction/         #   deembedding, parasitic_rlc, dambrine, capacitance, traps, thermal
│   ├── pipeline/           #   extract_all, отчёты, MVSG-HV валидация
│   ├── io/                 #   Touchstone, MVSG-HV, внешние датасеты, синтетика
│   ├── validation/         #   Метрики, самосогласованность, реестр устройств
│   └── circuits/           #   Тестовые цепи: усилитель мощности, смеситель
├── tests/                  # 107 тестов (минимум 100 базовых, +7 регрессия MVSG-HV)
├── scripts/                # Готовые скрипты этапов
├── data/                   # Данные:
│   ├── synthetic/          #   Сгенерированные S-параметры и I-V
│   ├── measurements/       #   Реальные измерения (MVSG-HV nanoHUB)
│   └── extracted/          #   Результаты подгонки
├── models/library/         # Библиотека извлечённых SPICE-моделей
├── reports/                # Сгенерированные отчёты
└── docs/                   # Документация
```

## Установка

```bash
cd d:\HEMT
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Быстрый старт

```bash
# Полная экстракция и публикация в библиотеку
hemt-extract extract -d gan_4x25 --export-model

# Проверка совпадения Python и SPICE-сабсхемы по постоянному току
hemt-extract validate-dc -d gan_4x25

# Валидация на публичных измерениях MIT MVSG-HV (3 температуры)
hemt-extract mvsg-validate

# Сводный отчёт
python scripts/reports/comprehensive_report.py
```

Сводный отчёт сохраняется в `reports/comprehensive/REPORT.md`.

## Запуск тестов

```bash
python -m pytest tests/ -v
```

107 тестов проходят за ~1 секунду; они покрывают каждое из положений
независимыми проверками с заранее заданным «истинным» решением.

## Уровни верификации

| Уровень | Источник данных | Что проверяется |
|---|---|---|
| 1. Математика | Аналитические производные сравниваются с численными | Максвелл, g_m, g_ds, чувствительность NNLS |
| 2. Синтетика | Генерация в `hemt.io.synthetic_sparams` с известным «истинным» решением | Все методы извлечения |
| 3. Публичные измерения | MIT MVSG-HV (`doi:10.4231/D3086365H`) | DC при 3-х температурах |
| 4. Самосогласованность | Сравнение восстановленной Y-матрицы с исходной | Полный конвейер |
| 5. TCAD (опц.) | Виртуальный измерительный стенд (Sentaurus, Silvaco) | Физика устройства |

## CLI команды

| Команда | Что делает |
|---|---|
| `hemt-extract devices` | Список приборов из реестра |
| `hemt-extract extract -d <id>` | Полное извлечение параметров |
| `hemt-extract validate-dc -d <id>` | Сравнение Python и SPICE-сабсхемы |
| `hemt-extract mvsg-validate` | Валидация DC на публичных измерениях MVSG-HV (3 температуры) |
| `hemt-extract awr-build` | Полный цикл: измерения → SPICE-сабсхема → инструкция AWR |
| `hemt-extract tcad-init <kit>` | Создать каталог для TCAD-выгрузки одного устройства |
| `hemt-extract tcad-status <kit>` | Проверить полноту TCAD-файлов |
| `hemt-extract library list` | Список SPICE-моделей в библиотеке |
| `hemt-extract library publish -d <id>` | Сборка и публикация модели |

## Цикл «измерение → AWR»

См. подробное руководство [`docs/awr_integration.md`](docs/awr_integration.md).
Полный цикл одной командой:

```bash
hemt-extract awr-build
```

Результат — три файла в `data/extracted/mvsg_hv_spice/`:
* `HEMT_MVSG_HV.subckt` — SPICE-сабсхема для импорта в AWR;
* `HEMT_MVSG_HV.json` — все извлечённые параметры;
* `AWR_IMPORT.md` — пошаговая инструкция импорта в Microwave Office.

## Зависимости

Минимальные: NumPy, SciPy, Pandas, scikit-rf, openpyxl. Полный список —
`requirements.txt`. Версия Python ≥ 3.10.

## Лицензия

Учебно-исследовательский проект (кандидатская диссертация).
Содержащиеся в `data/measurements/variant3_mvsg/` материалы MVSG-HV
распространяются по [условиям nanoHUB](data/measurements/variant3_mvsg/unpacked/10_4231_D3086365H/LICENSE.txt).
#   H E M T  
 