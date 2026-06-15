# Внедрение (глава 5)

| Файл | Что делает | Библиотека | Когда запускать |
|------|------------|------------|-----------------|
| `cli.py` | Точка входа `hemt-extract` | `hemt/cli.py` | extract / validate-dc |
| `library.py` | Сборка `models/library/` | `hemt/model/library.py` | перед AWR и PA |
| `awr_import.py` | Пути и шаги импорта в AWR | `models/library/` | после library + validate-dc |

Документация AWR: [docs/ads_awr_integration.md](../../docs/ads_awr_integration.md).

[← Навигатор](../README.md)
