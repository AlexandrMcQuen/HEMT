"""
external_validation.py — верификация на открытых данных

Что делает: 3 варианта — CGH40010 S-params, TLN2 IV, MVSG-HV nanoHUB.
Зачем: сравнение с реальными/публичными измерениями из интернета.
Код библиотеки: hemt/pipeline/external_validation.py
Выход: reports/external_validation/

Запуск:
    python scripts/reports/external_validation.py
"""

from hemt.pipeline.external_validation import run_all_external_validation


def main() -> None:
    report = run_all_external_validation()
    print(f"External validation report: {report.output_dir}\n")
    for v in report.variants:
        status = "PASS" if v.passed else "FAIL"
        print(f"Variant {v.variant}: {status} — {v.title}")
        for k, val in v.summary.items():
            print(f"  {k}: {val}")
        if v.notes:
            print(f"  note: {v.notes}")
        print()
    n_pass = sum(1 for v in report.variants if v.passed)
    print(f"Total: {n_pass}/{len(report.variants)} passed")


if __name__ == "__main__":
    main()
