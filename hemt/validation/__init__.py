"""
Верификация модели и метрики точности — глава 4.

См. docs/chapter04_validation.md
"""

from hemt.validation.devices import (
    DeviceCatalog,
    DeviceEntry,
    device_synthetic_paths,
    ensure_device_synthetic_data,
    ensure_device_structures,
    get_device,
    list_device_ids,
    load_device_catalog,
    width_scale_factor,
)
from hemt.validation.metrics import (
    MetricsReport,
    PaMetrics,
    PowerSweep,
    SParamErrorReport,
    build_metrics_report,
    build_synthetic_power_sweep,
    compute_ip3,
    compute_p1db,
    compute_pae,
    metrics_within_tolerance,
    pa_metrics_from_sweep,
    s_param_error_from_networks,
)
from hemt.validation.self_consistency import (
    SelfConsistencyReport,
    consistency_class,
    reconstruct_y_from_parasitics,
    self_consistency_report,
    y_to_s,
)

__all__ = [
    "DeviceCatalog",
    "DeviceEntry",
    "device_synthetic_paths",
    "ensure_device_synthetic_data",
    "ensure_device_structures",
    "get_device",
    "list_device_ids",
    "load_device_catalog",
    "width_scale_factor",
    "MetricsReport",
    "PaMetrics",
    "PowerSweep",
    "SParamErrorReport",
    "SelfConsistencyReport",
    "consistency_class",
    "reconstruct_y_from_parasitics",
    "self_consistency_report",
    "y_to_s",
    "build_metrics_report",
    "build_synthetic_power_sweep",
    "compute_ip3",
    "compute_p1db",
    "compute_pae",
    "metrics_within_tolerance",
    "pa_metrics_from_sweep",
    "s_param_error_from_networks",
]
