"""
run_pa_example.py — PA 25 ГГц (двухкаскадный)

Что делает: Pin–Pout, PAE, IP3, rolloff по частоте; экспорт JSON.
Зачем: §5.4 — прикладной пример СВЧ на библиотеке моделей.
Код библиотеки: hemt/circuits/pa_25ghz.py, pa_design.yaml
Используется в: comprehensive_report (секция 06_pa_25ghz)

Запуск:
    python scripts/applications/pa_25ghz/run_pa_example.py
"""

from pathlib import Path

from hemt.paths import project_root

from hemt.circuits.pa_25ghz import export_pa_results, load_pa_spec, run_pa_25ghz_design


def main() -> None:
    root = project_root()
    spec = load_pa_spec(Path(__file__).parent / "pa_design.yaml")
    result = run_pa_25ghz_design(spec)

    print(f"PA design: {spec.name} @ {spec.freq_center_ghz} GHz")
    print(f"  Band: {spec.band_ghz[0]:.0f}-{spec.band_ghz[1]:.0f} GHz")
    print(f"  Driver: {spec.driver_id}  Power: {spec.power_id}")
    print(f"  Gain (SS): {result.pa_sim.gain_small_signal_db:.1f} dB")
    print(f"  P1dB in/out: {result.pa_sim.p1db_in_dbm:.2f} / {result.pa_sim.p1db_out_dbm:.2f} dBm")
    print(f"  PAE @ P1dB: {result.pa_sim.pae_at_p1db_pct:.1f} %")
    print(f"  IP3 in: {result.ip3_in_dbm:.1f} dBm")
    print(f"  Targets met: {result.targets_met}")
    print(f"  Metrics PASS: {result.metrics_report_pass}")

    print("\n  Gain vs frequency (rolloff estimate):")
    for fp in result.freq_points:
        print(
            f"    {fp.freq_ghz:5.1f} GHz: "
            f"G={fp.gain_with_rolloff_db:5.1f} dB (rolloff {fp.rolloff_db:+.2f} dB)"
        )

    print("\n  Library models for AWR:")
    for key, path in result.library_paths.items():
        if path.is_file():
            print(f"    {key}: {path.relative_to(root)}")
        else:
            print(f"    {key}: MISSING — run hemt-extract library build")

    out = export_pa_results(result, Path(__file__).parent / "output" / "pa_25ghz_results.json")
    print(f"\n  Report: {out.relative_to(root)}")
    print("\n  AWR: place two HEMT_V1 (driver + PA) or use docs/ads_awr_integration.md")


if __name__ == "__main__":
    main()
