"""Тесты адаптера TCAD-выгрузок (`hemt.io.tcad_adapter`)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from hemt.io.tcad_adapter import (
    build_tcad_rig,
    ensure_tcad_layout,
    tcad_kit_paths,
    tcad_layout_status,
)


def test_kit_paths_uses_kit_as_prefix(tmp_path: Path) -> None:
    layout = tcad_kit_paths("my_dev", root=tmp_path)
    assert layout.s_open.name == "my_dev_open.s2p"
    assert layout.s_short.name == "my_dev_short.s2p"
    assert layout.s_cold_fet.name == "my_dev_cold_fet.s2p"
    assert layout.pulsed_iv.name == "my_dev_pulsed_iv.csv"
    assert layout.ir_transient.name == "my_dev_ir_transient.csv"
    assert layout.s_open.parent.name == "s_params"
    assert layout.pulsed_iv.parent.name == "iv"
    assert layout.ir_transient.parent.name == "thermal"


def test_ensure_layout_creates_dirs_and_readme(tmp_path: Path) -> None:
    layout = ensure_tcad_layout("k1", root=tmp_path)
    assert layout.root.is_dir()
    assert (layout.root / "s_params").is_dir()
    assert (layout.root / "iv").is_dir()
    assert (layout.root / "thermal").is_dir()
    readme = layout.root / "README_TCAD.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    assert "k1" in text


def test_status_reports_required_optional(tmp_path: Path) -> None:
    ensure_tcad_layout("k2", root=tmp_path)
    status = tcad_layout_status("k2", root=tmp_path)
    required_roles = {r for r, info in status.items() if info["required"]}
    optional_roles = {r for r, info in status.items() if not info["required"]}
    assert required_roles == {"s_open", "s_short", "s_cold_fet", "pulsed_iv"}
    assert optional_roles == {"ir_transient"}
    for info in status.values():
        assert info["exists"] is False
        assert info["size_bytes"] == 0


def test_build_tcad_rig_raises_when_files_missing(tmp_path: Path) -> None:
    ensure_tcad_layout("k3", root=tmp_path)
    with pytest.raises(FileNotFoundError) as exc_info:
        build_tcad_rig("k3", root=tmp_path)
    msg = str(exc_info.value)
    assert "k3" in msg
    assert "s_open" in msg


def test_status_shows_real_files(tmp_path: Path) -> None:
    layout = ensure_tcad_layout("k4", root=tmp_path)
    layout.s_open.write_text("# fake .s2p")
    layout.pulsed_iv.write_text("pulse_width_s,vgs_v,vds_v,id_a\n0,0,1,0\n")
    status = tcad_layout_status("k4", root=tmp_path)
    assert status["s_open"]["exists"] is True
    assert status["s_open"]["size_bytes"] > 0
    assert status["pulsed_iv"]["exists"] is True
    assert status["s_short"]["exists"] is False  # пока не положили
