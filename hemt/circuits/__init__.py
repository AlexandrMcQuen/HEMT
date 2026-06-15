"""
Тестовые СВЧ МИС-ячейки для валидации модели — глава 4, раздел 4.5.
"""

from hemt.circuits.mixer import (
    MixerResult,
    ResistiveMixerConfig,
    conductance_from_bias,
    conversion_gain_db,
    default_gan_25ghz_mixer,
    perturb_mixer_config,
    simulate_resistive_mixer,
)
from hemt.circuits.pa_25ghz import (
    PA25GHzResult,
    PA25GHzSpec,
    build_pa_from_spec,
    export_pa_results,
    load_pa_spec,
    run_pa_25ghz_design,
)
from hemt.circuits.pa_2stage import (
    PAStageConfig,
    TwoStagePAConfig,
    TwoStagePAResult,
    cascade_ip3_in_dbm,
    cascade_small_signal_gain_db,
    default_gan_25ghz_pa,
    simulate_two_stage_pa,
    stage_from_device,
)

__all__ = [
    "PAStageConfig",
    "TwoStagePAConfig",
    "TwoStagePAResult",
    "stage_from_device",
    "cascade_small_signal_gain_db",
    "cascade_ip3_in_dbm",
    "simulate_two_stage_pa",
    "default_gan_25ghz_pa",
    "ResistiveMixerConfig",
    "MixerResult",
    "conductance_from_bias",
    "conversion_gain_db",
    "simulate_resistive_mixer",
    "default_gan_25ghz_mixer",
    "perturb_mixer_config",
    "PA25GHzResult",
    "PA25GHzSpec",
    "build_pa_from_spec",
    "export_pa_results",
    "load_pa_spec",
    "run_pa_25ghz_design",
]
