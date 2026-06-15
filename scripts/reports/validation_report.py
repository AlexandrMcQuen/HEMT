"""
validation_report.py — краткий отчёт синтетики

Что делает: таблицы и графики экстракция vs эталон, Python vs netlist (gan_4x25).
Зачем: материал для диссертации — базовая верификация на синтетике.
Код библиотеки: hemt/pipeline/validation_report.py
Выход: reports/validation/gan_4x25/

Запуск:
    python scripts/reports/validation_report.py
"""

from hemt.pipeline.validation_report import generate_validation_report


def main() -> None:
    report = generate_validation_report("gan_4x25")
    print(f"Validation report: {report.output_dir}")
    print(f"  DC validation: {'PASS' if report.dc_passed else 'FAIL'}")
    print(f"  max Ids error: {report.max_ids_err_pct * 100:.3f}%")
    print(f"  max Cgs error: {report.max_cgs_err_pct * 100:.3f}%")
    print(f"  mean extraction error: {report.extraction_table['error_pct'].mean():.2f}%")
    print("\nFiles:")
    for p in sorted(report.output_dir.glob("*")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
