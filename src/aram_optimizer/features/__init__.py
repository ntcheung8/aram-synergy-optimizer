"""Macro composition features and collinearity guard (DESIGN §6.4)."""

from aram_optimizer.features.macro import (
    MACRO_FEATURE_NAMES,
    ChampionRoleProfile,
    check_macro_collinearity,
    compute_team_macro_features,
    default_role_profile_from_tags,
)

__all__ = [
    "MACRO_FEATURE_NAMES",
    "ChampionRoleProfile",
    "check_macro_collinearity",
    "compute_team_macro_features",
    "default_role_profile_from_tags",
]
