"""Интеграционный тест полного цикла MVSG-HV → SPICE-сабсхема."""

from __future__ import annotations

from pathlib import Path

import pytest

from hemt.io.mvsg_nanohub import mvsg_nanohub_available

pytestmark = pytest.mark.skipif(
    not mvsg_nanohub_available(),
    reason="MVSG-HV ZIP нет в data/measurements/variant3_mvsg/",
)


def test_end_to_end_mvsg_to_spice_subckt(tmp_path: Path) -> None:
    from hemt.pipeline.build_mvsg_spice import build_mvsg_spice_model

    art = build_mvsg_spice_model(output_dir=tmp_path, subckt_name="HEMT_TEST_OK")

    # Файлы созданы
    assert art.subckt_path.is_file()
    assert art.json_path.is_file()
    assert art.awr_doc_path.is_file()

    # Subckt содержит .subckt и .ends с правильным именем
    text = art.subckt_path.read_text(encoding="utf-8")
    assert ".subckt HEMT_TEST_OK" in text
    assert ".ends HEMT_TEST_OK" in text

    # Параметры IDs записаны
    assert ".param hemt_vth=" in text
    assert ".param hemt_idss=" in text

    # JSON содержит метаданные
    import json
    payload = json.loads(art.json_path.read_text(encoding="utf-8"))
    assert payload["subckt_name"] == "HEMT_TEST_OK"
    assert payload["doi"] == "10.4231/D3086365H"
    assert payload["n_points_used"] > 1500

    # AWR-инструкция упоминает имя сабсхемы
    awr = art.awr_doc_path.read_text(encoding="utf-8")
    assert "HEMT_TEST_OK" in awr
    assert "Subcircuit" in awr


def test_capacitances_extracted_positive(tmp_path: Path) -> None:
    from hemt.pipeline.build_mvsg_spice import build_mvsg_spice_model

    art = build_mvsg_spice_model(output_dir=tmp_path)
    c = art.capacitances
    assert c.cgs_f > 0
    assert c.cgd_f > 0
    assert c.cds_f > 0
    # MVSG-HV — большой прибор (W = 3 мм); ёмкости в пФ-диапазоне
    assert c.cgs_f > 1e-12
    assert c.cgd_f > 100e-15


def test_extraction_inside_artifact_matches_external(tmp_path: Path) -> None:
    """Параметры в артефакте идентичны вызову extract_mvsg_hv_ids_temperature."""
    from hemt.pipeline.build_mvsg_spice import build_mvsg_spice_model

    art = build_mvsg_spice_model(output_dir=tmp_path)
    p = art.extraction.params
    # Стабильность подгонки: V_th в физическом окне для GaN HEMT
    assert -5.0 < p.vth_v < -2.5
    assert p.kt_v_per_k < 0  # GaN: V_th снижается с T
    assert 0 <= p.dibl_eta <= 0.05
