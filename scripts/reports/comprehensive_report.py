"""
comprehensive_report.py — полный сводный отчёт

Что делает: синтетика + внешние данные + Id(Vds) + MVSG + PA 25 ГГц.
Зачем: один запуск — все графики и таблицы для диссертации.
Код библиотеки: hemt/pipeline/comprehensive_report.py
Выход: reports/comprehensive/REPORT.md

Запуск:
    python scripts/reports/comprehensive_report.py
"""

from hemt.pipeline.comprehensive_report import generate_comprehensive_report


def main() -> None:
    report = generate_comprehensive_report()
    print(f"Comprehensive report: {report.output_dir}")
    print(f"  Sections: {len(report.sections)}")
    print(f"  Figures: {len(report.figure_paths)}")
    print(f"  Index: {report.output_dir / 'REPORT.md'}")
    for key, val in report.sections.items():
        if isinstance(val, dict) and "skipped" not in val:
            print(f"  {key}: OK")
        elif isinstance(val, dict) and "skipped" in val:
            print(f"  {key}: SKIPPED ({val['skipped']})")


if __name__ == "__main__":
    main()
