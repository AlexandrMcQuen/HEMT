# Библиотека компактных моделей HEMT

**Шаг 4.2 (глава 5)** — JSON-параметры + SPICE `.subckt` по технологиям.

## Структура

```
library/
├── library.yaml          # индекс записей
├── gan/                  # GaN-on-SiC
│   ├── gan_4x25_hemt.json
│   └── gan_4x25_hemt.subckt
├── gaas/                 # GaAs pHEMT (заготовка)
└── inp/                  # InP HEMT (заготовка)
```

## CLI

```bash
hemt-extract library list
hemt-extract library show -i gan_4x25
hemt-extract library publish -d gan_8x50
hemt-extract library build
```

## Python API

```python
from hemt.model.library import build_library, get_library_entry, load_library_json

build_library()
entry = get_library_entry("gan_4x25")
params = load_library_json(entry)
```

## Формат JSON

- `name`, `technology`, `geometry`, `vth_v`, `netlist_params`
- `library` — метаданные публикации (device_id, toolkit_version, extraction_stages)

SPICE: иерархический subckt `HEMT_V1` (см. `hemt/model/netlist.py`).
