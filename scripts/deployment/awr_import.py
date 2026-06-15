"""
awr_import.py — собрать SPICE-сабсхему и инструкцию для AWR Microwave Office.

Что делает:
    1. Запускает полную подгонку расширенной DC-модели по публичным
       измерениям MIT MVSG-HV (если архив есть в data/measurements/);
    2. Извлекает линейные ёмкости из таблиц C_iss/C_rss;
    3. Записывает SPICE-сабсхему (.subckt) в data/extracted/mvsg_hv_spice/;
    4. Создаёт пошаговую инструкцию импорта AWR_IMPORT.md.

Если архив MVSG-HV отсутствует, скрипт печатает понятную ошибку
и пути, куда положить данные.

Эквивалент CLI:
    hemt-extract awr-build

Запуск:
    python scripts/deployment/awr_import.py
"""

from __future__ import annotations

import sys

from hemt.io.mvsg_nanohub import mvsg_nanohub_available
from hemt.pipeline.build_mvsg_spice import (
    build_mvsg_spice_model,
    default_mvsg_spice_output_dir,
)


def main() -> int:
    if not mvsg_nanohub_available():
        print(
            "MVSG-HV nanoHUB ZIP otsutstvuet v "
            "data/measurements/variant3_mvsg/10_4231_D3086365H.zip\n"
            "Skachat': https://nanohub.org/publications/73/supportingdocs/1",
            file=sys.stderr,
        )
        return 1

    out = default_mvsg_spice_output_dir()
    art = build_mvsg_spice_model(output_dir=out)

    p = art.extraction.params
    caps = art.capacitances
    print("AWR / Microwave Office: SPICE subckt sgenerirovan")
    print(f"  Subckt: {art.subckt_path}")
    print(f"  JSON:   {art.json_path}")
    print(f"  Guide:  {art.awr_doc_path}")
    print()
    print("Izvlechjonnye parametry:")
    print(f"  Vth        = {p.vth_v:.3f} V")
    print(f"  Idss       = {p.idss_a:.3f} A")
    print(f"  lambda     = {p.lambda_vds:.4f}")
    print(f"  n_sub      = {p.n_sub:.3f}")
    print(f"  eta_DIBL   = {p.dibl_eta:.4f}")
    print(f"  Kt         = {p.kt_v_per_k * 1000:.2f} mV/K")
    print(f"  zeta_mu    = {p.mu_temp_exponent:.2f}")
    print(f"  Cgs0/Cgd0/Cds0 = {caps.cgs_f * 1e15:.0f}/{caps.cgd_f * 1e15:.0f}/{caps.cds_f * 1e15:.0f} fF")
    print(f"  RMSE log10 = {art.extraction.fit_rmse_log10:.4f} (~{(10 ** art.extraction.fit_rmse_log10 - 1) * 100:.1f}% rel.)")
    print()
    print("Sledujushchee: otkrojte AWR i sledujte instrukcii v AWR_IMPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
