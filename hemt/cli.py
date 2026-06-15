"""
CLI для автоматизированной экстракции — глава 5, раздел 5.1.

Точка входа: ``hemt-extract`` (см. ``pyproject.toml``).

Примеры::

    hemt-extract devices
    hemt-extract extract --device gan_4x25 --data data/synthetic --output data/extracted/gan_4x25
    hemt-extract extract -d gan_8x50 --export-model --library models/library/gan
    hemt-extract validate-dc --device gan_4x25
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from hemt import __version__
from hemt.io.instruments import create_mock_rig, load_rig_config
from hemt.pipeline.extract_all import (
    ExtractionPipelineConfig,
    extract_all,
    extract_from_rig,
    extraction_to_compact_model,
    save_extraction_result,
)
from hemt.validation.devices import (
    ensure_device_synthetic_data,
    get_device,
    list_device_ids,
    load_device_catalog,
)

__all__ = [
    "build_parser",
    "main",
    "cmd_devices",
    "cmd_extract",
    "cmd_validate_dc",
    "cmd_library",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_data_root() -> Path:
    return _project_root() / "data" / "synthetic"


def _default_output_dir(kit: str) -> Path:
    return _project_root() / "data" / "extracted" / kit


def _default_library_dir(technology: str) -> Path:
    tech = technology.replace("_on_", "_").split("_")[0]
    return _project_root() / "models" / "library" / tech


def build_parser() -> argparse.ArgumentParser:
    """Построить argparse для ``hemt-extract``."""
    parser = argparse.ArgumentParser(
        prog="hemt-extract",
        description="HEMT Toolkit — экстракция параметров и экспорт компактной модели",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_devices = sub.add_parser("devices", help="Список приборов из devices.yaml")
    p_devices.add_argument(
        "--yaml",
        type=Path,
        default=None,
        help="Путь к devices.yaml (по умолчанию hemt/validation/devices.yaml)",
    )

    p_extract = sub.add_parser("extract", help="Полный pipeline экстракции")
    p_extract.add_argument(
        "-d",
        "--device",
        required=True,
        help="ID прибора из каталога (gan_4x25, gan_8x50, ...)",
    )
    p_extract.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Корень измерений (по умолчанию data/synthetic)",
    )
    p_extract.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Каталог вывода params.json",
    )
    p_extract.add_argument(
        "--rig-config",
        type=Path,
        default=None,
        help="YAML конфигурации установки (mock_gan_4x25.yaml)",
    )
    p_extract.add_argument(
        "--ensure-data",
        action="store_true",
        help="Сгенерировать недостающие synthetic-файлы для kit",
    )
    p_extract.add_argument(
        "--export-model",
        action="store_true",
        help="Экспортировать .subckt и JSON в models/library",
    )
    p_extract.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Каталог библиотеки моделей (при --export-model)",
    )
    p_extract.add_argument(
        "--no-traps",
        action="store_true",
        help="Пропустить экстракцию ловушек",
    )
    p_extract.add_argument(
        "--no-thermal",
        action="store_true",
        help="Пропустить тепловую подцепь",
    )
    p_extract.add_argument(
        "--no-harmonic",
        action="store_true",
        help="Пропустить HB-ёмкости",
    )
    p_extract.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Только пути к выходным файлам",
    )

    p_val = sub.add_parser(
        "validate-dc",
        help="Верификация DC Python vs netlist для извлечённой модели",
    )
    p_val.add_argument(
        "-d",
        "--device",
        default="gan_4x25",
        help="ID прибора (по умолчанию gan_4x25)",
    )
    p_val.add_argument(
        "--extracted",
        type=Path,
        default=None,
        help="Каталог с params.json после extract",
    )
    p_val.add_argument(
        "--rtol",
        type=float,
        default=0.01,
        help="Допуск относительной ошибки Ids/Cgs (по умолчанию 0.01)",
    )
    p_val.add_argument(
        "-q",
        "--quiet",
        action="store_true",
    )

    p_lib = sub.add_parser("library", help="Библиотека компактных моделей")
    lib_sub = p_lib.add_subparsers(dest="library_command", metavar="ACTION")

    p_lib_list = lib_sub.add_parser("list", help="Список записей library.yaml")
    p_lib_list.add_argument(
        "--technology",
        default=None,
        help="Фильтр: gan, gaas, inp",
    )

    p_lib_show = lib_sub.add_parser("show", help="Детали одной записи")
    p_lib_show.add_argument("-i", "--id", required=True, help="ID записи (gan_4x25)")

    p_lib_publish = lib_sub.add_parser("publish", help="Экстракция + публикация в библиотеку")
    p_lib_publish.add_argument(
        "-d",
        "--device",
        required=True,
        help="ID прибора из devices.yaml",
    )
    p_lib_publish.add_argument("--data", type=Path, default=None)
    p_lib_publish.add_argument("--library", type=Path, default=None)
    p_lib_publish.add_argument("-q", "--quiet", action="store_true")

    p_lib_build = lib_sub.add_parser("build", help="Собрать все модели из devices.yaml")
    p_lib_build.add_argument("--data", type=Path, default=None)
    p_lib_build.add_argument("--library", type=Path, default=None)
    p_lib_build.add_argument("-q", "--quiet", action="store_true")

    p_tcad = sub.add_parser(
        "tcad-init",
        help="Создать структуру каталогов для TCAD-выгрузки одного прибора",
    )
    p_tcad.add_argument(
        "kit",
        help="Имя устройства (используется как префикс файлов)",
    )
    p_tcad.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Корневой каталог измерений (по умолчанию data/measurements)",
    )

    p_tcad_status = sub.add_parser(
        "tcad-status",
        help="Проверить полноту TCAD-выгрузки",
    )
    p_tcad_status.add_argument("kit", help="Имя устройства")
    p_tcad_status.add_argument("--root", type=Path, default=None)

    p_mvsg = sub.add_parser(
        "mvsg-validate",
        help="Валидация модели на публичных измерениях MVSG-HV (3 температуры)",
    )
    p_mvsg.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=[-20.0, 25.0, 100.0],
        help="Температуры в °C (по умолчанию -20 25 100)",
    )
    p_mvsg.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Каталог вывода (по умолчанию data/extracted/mvsg_hv_temperature)",
    )
    p_mvsg.add_argument("-q", "--quiet", action="store_true")

    p_awr = sub.add_parser(
        "awr-build",
        help="Полный цикл: MVSG-HV измерения → SPICE-сабсхема → инструкция AWR",
    )
    p_awr.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Каталог вывода (по умолчанию data/extracted/mvsg_hv_spice)",
    )
    p_awr.add_argument(
        "--subckt-name",
        default="HEMT_MVSG_HV",
        help="Имя SPICE-сабсхемы (по умолчанию HEMT_MVSG_HV)",
    )
    p_awr.add_argument("-q", "--quiet", action="store_true")

    return parser


def cmd_devices(args: argparse.Namespace) -> int:
    """Вывести каталог приборов."""
    catalog = load_device_catalog(args.yaml)
    for device_id in list_device_ids(catalog):
        d = get_device(device_id, catalog)
        print(
            f"{d.id}: {d.geometry.nf}x{d.geometry.wf_um:.0f} um, "
            f"W={d.total_width_um:.0f} um, status={d.data_status}"
        )
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    """Запустить pipeline экстракции."""
    catalog = load_device_catalog()
    device = get_device(args.device, catalog)
    kit = device.kit
    data_root = Path(args.data).resolve() if args.data else _default_data_root()
    output_dir = Path(args.output).resolve() if args.output else _default_output_dir(kit)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ensure_data:
        ensure_device_synthetic_data(device, synthetic_root=data_root, catalog=catalog)

    config = ExtractionPipelineConfig(
        kit=kit,
        include_traps=not args.no_traps,
        include_thermal=not args.no_thermal,
        include_harmonic=not args.no_harmonic,
    )

    if args.rig_config:
        rig_cfg = load_rig_config(Path(args.rig_config).resolve())
        with create_mock_rig(
            rig_cfg.kit,
            data_root=rig_cfg.resolved_data_root(),
            name=rig_cfg.name,
        ) as rig:
            result = extract_from_rig(rig, config)
    else:
        result = extract_all(kit, data_root=data_root, config=config)

    json_path = save_extraction_result(result, output_dir / "params.json")

    subckt_path: Path | None = None
    lib_json_path: Path | None = None
    if args.export_model:
        from hemt.model.library import get_library_entry, load_library_index, publish_model

        lib_root = (
            Path(args.library).resolve().parent
            if args.library and args.library.name in ("gan", "gaas", "inp")
            else (Path(args.library).resolve() if args.library else _project_root() / "models" / "library")
        )
        model = extraction_to_compact_model(result)
        index_path = lib_root / "library.yaml"
        try:
            entry = get_library_entry(device.id, load_library_index(index_path))
        except (KeyError, FileNotFoundError):
            from hemt.model.library import LibraryEntry, technology_folder

            tech = technology_folder(device.technology)
            entry = LibraryEntry(
                id=device.id,
                kit=device.kit,
                technology=tech,
                device_id=device.id,
                json_relpath=f"{tech}/{device.kit}_hemt.json",
                subckt_relpath=f"{tech}/{device.kit}_hemt.subckt",
            )
        paths = publish_model(
            model,
            entry,
            library_root=lib_root,
            result=result,
            device=device,
        )
        subckt_path = paths["subckt"]
        lib_json_path = paths["json"]

    if args.quiet:
        print(json_path)
        if subckt_path is not None:
            print(subckt_path)
        if lib_json_path is not None:
            print(lib_json_path)
        return 0

    print(f"HEMT extract: {kit}")
    print(f"  Stages: {', '.join(s.value for s in result.stages_completed)}")
    print(f"  Source: {result.source}")
    pe = result.parasitic.elements
    cc = result.capacitance_cold
    print(f"  Rg={pe.rg_ohm:.2f} Ohm, Cgs={cc.cgs_f * 1e15:.1f} fF")
    print(f"  Saved: {json_path}")
    if subckt_path is not None:
        print(f"  Subckt: {subckt_path}")
    if lib_json_path is not None:
        print(f"  Library: {lib_json_path}")
    return 0


def cmd_validate_dc(args: argparse.Namespace) -> int:
    """Верификация DC для модели, собранной из экстракции."""
    from hemt.model.validate_dc import run_chapter3_gate

    catalog = load_device_catalog()
    device = get_device(args.device, catalog)
    kit = device.kit

    extracted_dir = (
        Path(args.extracted).resolve()
        if args.extracted
        else _default_output_dir(kit)
    )
    params_json = extracted_dir / "params.json"
    if not params_json.is_file():
        if not args.quiet:
            print(f"params.json not found at {params_json}, running extract...", file=sys.stderr)
        extract_all(kit, config=ExtractionPipelineConfig(kit=kit))

    result = extract_all(kit)
    model = extraction_to_compact_model(result)
    gate = run_chapter3_gate(model, rtol=args.rtol)

    if args.quiet:
        print("PASS" if gate.passed else "FAIL")
        return 0 if gate.passed else 1

    print(f"DC validation: {kit}")
    print(f"  max |dIds|/Ids = {gate.max_ids_rel_err * 100:.3f}%")
    print(f"  max |dCgs|/Cgs = {gate.max_cgs_rel_err * 100:.3f}%")
    print(f"  Criterion rtol={args.rtol * 100:.1f}%: {'PASS' if gate.passed else 'FAIL'}")
    return 0 if gate.passed else 1


def cmd_library(args: argparse.Namespace) -> int:
    """Управление библиотекой моделей."""
    from hemt.model.library import (
        build_library,
        default_library_root,
        entries_table_rows,
        get_library_entry,
        list_library_entries,
        load_library_index,
        load_library_json,
        publish_device,
    )

    action = args.library_command
    if action is None:
        print("usage: hemt-extract library {list,show,publish,build}", file=sys.stderr)
        return 2

    lib_root = Path(args.library).resolve() if getattr(args, "library", None) else default_library_root()
    data_root = Path(args.data).resolve() if getattr(args, "data", None) else _default_data_root()

    if action == "list":
        index = load_library_index(lib_root / "library.yaml")
        for entry in list_library_entries(technology=args.technology, index=index):
            row = next(r for r in entries_table_rows(index) if r["id"] == entry.id)
            ok = "ok" if row["json_exists"] and row["subckt_exists"] else "missing"
            print(f"{entry.id} [{entry.technology}] {ok}: {entry.description}")
        return 0

    if action == "show":
        entry = get_library_entry(args.id, load_library_index(lib_root / "library.yaml"))
        payload = load_library_json(entry, lib_root)
        print(f"ID: {entry.id}, kit: {entry.kit}, tech: {entry.technology}")
        print(f"JSON:   {entry.json_path(lib_root)}")
        print(f"Subckt: {entry.subckt_path(lib_root)}")
        geom = payload.get("geometry", {})
        print(f"Geometry: {geom.get('nf')}x{geom.get('wf_um')} um, Vth={payload.get('vth_v')} V")
        if "library" in payload:
            lib = payload["library"]
            print(f"Published: {lib.get('published_utc', 'n/a')}, source={lib.get('source')}")
        return 0

    if action == "publish":
        paths = publish_device(
            args.device,
            data_root=data_root,
            library_root=lib_root,
        )
        if args.quiet:
            print(paths["json"])
            print(paths["subckt"])
        else:
            print(f"Published {args.device} -> {paths['json'].parent}")
        return 0

    if action == "build":
        written = build_library(data_root=data_root, library_root=lib_root)
        if args.quiet:
            for paths in written:
                print(paths["json"])
                print(paths["subckt"])
        else:
            print(f"Built {len(written)} model(s) in {lib_root}")
        return 0

    return 2


def cmd_tcad_init(args: argparse.Namespace) -> int:
    """Создать структуру каталогов для TCAD-выгрузки."""
    from hemt.io.tcad_adapter import ensure_tcad_layout

    layout = ensure_tcad_layout(args.kit, root=args.root)
    print(f"TCAD layout dlja '{args.kit}' sozdan v: {layout.root}")
    print("Polozhite eksportirovannye iz TCAD fajly v:")
    for role, p in layout.all_paths().items():
        print(f"  {role}: {p.relative_to(layout.root)}")
    print(f"Sm. {layout.root / 'README_TCAD.md'} - shablon i instrukcija.")
    return 0


def cmd_tcad_status(args: argparse.Namespace) -> int:
    """Проверка полноты TCAD-выгрузки."""
    from hemt.io.tcad_adapter import tcad_layout_status

    status = tcad_layout_status(args.kit, root=args.root)
    missing_required = []
    for role, info in status.items():
        mark = "OK" if info["exists"] else ("--" if not info["required"] else "MISS")
        size = f"{info['size_bytes']:>10} B" if info["exists"] else " " * 12
        req = "(required)" if info["required"] else "(optional)"
        print(f"  [{mark}] {role:12s} {req:11s} {size}  {info['path']}")
        if info["required"] and not info["exists"]:
            missing_required.append(role)
    if missing_required:
        print(f"\nMissing required: {', '.join(missing_required)}")
        return 1
    print("\nVse trebuemye fajly na meste -- mozhno zapuskat' 'hemt-extract extract'.")
    return 0


def cmd_mvsg_validate(args: argparse.Namespace) -> int:
    """Валидация на публичных измерениях MVSG-HV (nanoHUB)."""
    from hemt.pipeline.extract_mvsg_temperature import (
        default_mvsg_temperature_output_dir,
        extract_mvsg_hv_ids_temperature,
        save_mvsg_temperature_extraction,
    )

    output = (
        Path(args.output).resolve() if args.output else default_mvsg_temperature_output_dir()
    )
    result = extract_mvsg_hv_ids_temperature(temperatures_c=list(args.temperatures))
    json_path = save_mvsg_temperature_extraction(result, output)

    if args.quiet:
        print(json_path)
        return 0

    p = result.params
    print(f"MVSG-HV (doi:{result.doi}) -- {result.n_points} tochek")
    print(f"  Temperatury (degC): {result.temperatures_c}")
    print(f"  Vth(@T_ref)={p.vth_v:.3f} V, Idss={p.idss_a:.3f} A")
    print(f"  lambda={p.lambda_vds:.4f}, V_knee={p.vknee_v:.2f} V")
    print(f"  n_sub={p.n_sub:.3f}, eta_DIBL={p.dibl_eta:.4f}")
    print(f"  Kt={p.kt_v_per_k * 1000:.3f} mV/K, zeta_mu={p.mu_temp_exponent:.2f}")
    print(f"  Global RMSE log10: {result.fit_rmse_log10:.4f}")
    for t, err in result.rmse_per_temperature.items():
        rel = (10 ** err - 1) * 100
        print(f"    T={t:+.0f} degC: RMSE={err:.4f} (~{rel:.1f}% rel.)")
    print(f"  Saved: {json_path}")
    return 0


def cmd_awr_build(args: argparse.Namespace) -> int:
    """Сборка SPICE-сабсхемы из MVSG-HV для импорта в AWR."""
    from hemt.pipeline.build_mvsg_spice import (
        build_mvsg_spice_model,
        default_mvsg_spice_output_dir,
    )

    out = Path(args.output).resolve() if args.output else default_mvsg_spice_output_dir()
    art = build_mvsg_spice_model(output_dir=out, subckt_name=args.subckt_name)

    if args.quiet:
        print(art.subckt_path)
        print(art.json_path)
        print(art.awr_doc_path)
        return 0

    p = art.extraction.params
    caps = art.capacitances
    print(f"AWR-build: {args.subckt_name}")
    print(f"  Istochnik: MVSG-HV (doi:{art.extraction.doi})")
    print(f"  N tochek I-V: {art.extraction.n_points}; RMSE log10: {art.extraction.fit_rmse_log10:.4f}")
    print(f"  Vth={p.vth_v:.3f} V, Idss={p.idss_a:.3f} A")
    print(f"  Kt={p.kt_v_per_k * 1000:.2f} mV/K, eta_DIBL={p.dibl_eta:.4f}")
    print(f"  Cgs0={caps.cgs_f * 1e15:.1f} fF, Cgd0={caps.cgd_f * 1e15:.1f} fF, Cds0={caps.cds_f * 1e15:.1f} fF")
    print(f"  Subckt: {art.subckt_path}")
    print(f"  JSON:   {art.json_path}")
    print(f"  AWR:    {art.awr_doc_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    handlers = {
        "devices": cmd_devices,
        "extract": cmd_extract,
        "validate-dc": cmd_validate_dc,
        "library": cmd_library,
        "mvsg-validate": cmd_mvsg_validate,
        "tcad-init": cmd_tcad_init,
        "tcad-status": cmd_tcad_status,
        "awr-build": cmd_awr_build,
    }
    handler = handlers[args.command]
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
