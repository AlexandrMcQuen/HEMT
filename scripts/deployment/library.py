"""
library.py — библиотека моделей для AWR

Что делает: build/show индекса models/library/ (gan_4x25, gan_8x50).
Зачем: §5.2 — готовые subckt+JSON для САПР.
Код библиотеки: hemt/model/library.py
Используется в: awr_import.py, pa_25ghz, hemt-extract library build

Запуск:
    python scripts/deployment/library.py
"""

from hemt.model.library import (
    build_library,
    entries_table_rows,
    load_library_index,
)


def main() -> None:
    index = load_library_index()
    print("Model library:", index.yaml_path)
    print(f"Version: {index.version}")
    for tech, label in index.technologies.items():
        print(f"  {tech}: {label}")

    print("\nEntries:")
    for row in entries_table_rows(index):
        status = "OK" if row["json_exists"] and row["subckt_exists"] else "BUILD"
        print(f"  {row['id']} [{row['technology']}] {status}")

    missing = [r["id"] for r in entries_table_rows(index) if not r["subckt_exists"]]
    if missing:
        print(f"\nBuilding missing models: {', '.join(missing)}")
        build_library()

    print("\nAfter build:")
    for row in entries_table_rows(load_library_index()):
        ok = row["json_exists"] and row["subckt_exists"]
        print(f"  {row['id']}: json={row['json_exists']}, subckt={row['subckt_exists']}")


if __name__ == "__main__":
    main()
