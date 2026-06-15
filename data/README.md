# Данные HEMT Toolkit

## Что хранится

| Путь | Назначение |
|------|------------|
| `synthetic/` | Синтетические измерения gan_4x25/8x50 (S2P, IV, thermal) — полный extract_all |
| `measurements/variant3_mvsg/10_4231_D3086365H.zip` | Реальные IV MVSG-HV (nanoHUB, doi:10.4231/D3086365H) |
| `instruments/mock_gan_4x25.yaml` | Конфиг mock-стенда для extract_all |
| `extracted/` | **Результаты экстракции** (создаётся скриптами) |

## Экстракция

```bash
python scripts/validation/run_extraction.py
```

→ `extracted/gan_4x25/params.json` (синтетика)  
→ `extracted/mvsg_hv/ids_params.json` (реальные IV)

## Графики

```bash
python scripts/reports/comprehensive_report.py
```

→ `reports/comprehensive/REPORT.md`
