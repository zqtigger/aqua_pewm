# -*- coding: utf-8 -*-
"""Aqua-PEWM: Aquaculture Physics-aware Embodied World Model."""
from .baselines import (
    ActionConditionedGRU,
    ActionConditionedGRUEnsemble,
    ActionConditionedLSTM,
    ActionConditionedTCN,
    ActionPatchTST,
    VanillaActionTransformer,
)
from .config import AquaMPCConfig, AquaWorldModelConfig, TopologyConfig
from .encoder import WaterStateEncoder
from .model import AquaPEWM
from .mpc import SafeAquaMPPI
from .physics_bias import AquaticTransportAttentionBias, build_aquatic_prior_matrices
from .physics_eq import (
    compute_action_features,
    compute_do_sat,
    compute_nh3_fraction,
    compute_nh3_from_tan,
    compute_pka_ammonia,
    denormalize_core_state,
    inverse_normalize_core_state,
    normalize_core_state,
)
from .real_data_adapter import RealPondDatasetAdapter
from .simulator import (
    AquacultureDigitalTwin,
    IndependentAquaculturePlant,
    PerturbedAquaculturePlant,
    encode_weather_to_env,
    generate_weather_trajectory,
    make_noisy_weather_forecast,
)
from .temporal_align import MultiScaleAggregator

__all__ = [
    "TopologyConfig",
    "AquaWorldModelConfig",
    "AquaMPCConfig",
    "MultiScaleAggregator",
    "AquaticTransportAttentionBias",
    "build_aquatic_prior_matrices",
    "WaterStateEncoder",
    "AquaPEWM",
    "SafeAquaMPPI",
    "AquacultureDigitalTwin",
    "PerturbedAquaculturePlant",
    "IndependentAquaculturePlant",
    "RealPondDatasetAdapter",
    "generate_weather_trajectory",
    "encode_weather_to_env",
    "make_noisy_weather_forecast",
    "normalize_core_state",
    "inverse_normalize_core_state",
    "denormalize_core_state",
    "compute_do_sat",
    "compute_pka_ammonia",
    "compute_nh3_fraction",
    "compute_nh3_from_tan",
    "compute_action_features",
    "ActionConditionedLSTM",
    "ActionConditionedGRU",
    "ActionConditionedGRUEnsemble",
    "ActionConditionedTCN",
    "VanillaActionTransformer",
    "ActionPatchTST",
]
