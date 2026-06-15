# PA 25 ГГц

| Файл | Что делает | Где в коде |
|------|------------|------------|
| `run_pa_example.py` | Pin–Pout, PAE, IP3, rolloff; JSON-отчёт | `hemt/circuits/pa_25ghz.py` |
| `pa_design.yaml` | Частота, устройства driver/PA, целевые метрики | читается `load_pa_spec()` |

Используется в: `scripts/reports/comprehensive_report.py` (секция `06_pa_25ghz`).

```bash
python scripts/applications/pa_25ghz/run_pa_example.py
```

[← Навигатор](../../README.md)
