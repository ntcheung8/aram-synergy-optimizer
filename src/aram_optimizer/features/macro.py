"""Non-linear team composition features and automated R² collinearity guard (DESIGN §6.4).

Only thresholds, ratios, and conjunctions are permitted—linear role counts and
quadratic role counts are explicitly prohibited because they are collinear with
solo champion terms or pairwise FM terms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

MACRO_FEATURE_NAMES: tuple[str, ...] = (
    "zero_frontline",
    "excess_marksmen",
    "no_hard_engage",
    "ap_ad_balance",
    "engage_and_followup",
    "carry_and_peel",
)


@dataclass(frozen=True)
class ChampionRoleProfile:
    """Compact role & damage-profile attributes used to derive non-linear team balance."""

    champion_id: int
    is_frontline: bool = False
    is_marksman: bool = False
    is_engage: bool = False
    is_aoe_followup: bool = False
    is_hypercarry: bool = False
    is_peel: bool = False
    ap_weight: float = 0.5
    ad_weight: float = 0.5


def default_role_profile_from_tags(
    champion_id: int,
    roles: Sequence[str],
    *,
    info_attack: int = 5,
    info_magic: int = 5,
    info_defense: int = 5,
) -> ChampionRoleProfile:
    """Derive a baseline ``ChampionRoleProfile`` from Data Dragon tags and info ratings."""
    role_set = {r.lower() for r in roles}
    total_offense = max(1, info_attack + info_magic)
    ap_w = info_magic / total_offense
    ad_w = info_attack / total_offense

    is_tank = "tank" in role_set
    is_fighter = "fighter" in role_set
    is_marksman = "marksman" in role_set
    is_mage = "mage" in role_set
    is_support = "support" in role_set

    return ChampionRoleProfile(
        champion_id=champion_id,
        is_frontline=is_tank or (is_fighter and info_defense >= 6),
        is_marksman=is_marksman,
        is_engage=is_tank or (is_fighter and info_defense >= 5),
        is_aoe_followup=is_mage or is_marksman,
        is_hypercarry=is_marksman or (is_mage and info_magic >= 8),
        is_peel=is_support or is_tank,
        ap_weight=ap_w,
        ad_weight=ad_w,
    )


def compute_team_macro_features(
    team_champ_ids: Sequence[int],
    profiles: Mapping[int, ChampionRoleProfile],
) -> np.ndarray:
    """Compute the 6 non-linear macro composition features for one 5-champion team."""
    team_profiles = [
        profiles.get(cid, ChampionRoleProfile(champion_id=cid)) for cid in team_champ_ids
    ]

    frontline = sum(1 for p in team_profiles if p.is_frontline)
    marksmen = sum(1 for p in team_profiles if p.is_marksman)
    engage = sum(1 for p in team_profiles if p.is_engage)
    aoe_followup = sum(1 for p in team_profiles if p.is_aoe_followup)
    hypercarry = sum(1 for p in team_profiles if p.is_hypercarry)
    peel = sum(1 for p in team_profiles if p.is_peel)

    ap_sum = sum(p.ap_weight for p in team_profiles)
    ad_sum = sum(p.ad_weight for p in team_profiles)
    dmg_total = max(1e-6, ap_sum + ad_sum)
    ap_share = ap_sum / dmg_total
    ad_share = ad_sum / dmg_total

    zero_frontline = 1.0 if frontline == 0 else 0.0
    excess_marksmen = float(max(0, marksmen - 2))
    no_hard_engage = 1.0 if engage == 0 else 0.0
    ap_ad_balance = 1.0 - abs(ap_share - ad_share)
    engage_and_followup = 1.0 if (engage >= 1 and aoe_followup >= 1) else 0.0
    carry_and_peel = 1.0 if (hypercarry >= 1 and peel >= 1) else 0.0

    return np.array(
        [
            zero_frontline,
            excess_marksmen,
            no_hard_engage,
            ap_ad_balance,
            engage_and_followup,
            carry_and_peel,
        ],
        dtype=np.float64,
    )


def compute_batch_macro_features(
    teams: np.ndarray,
    profiles: Mapping[int, ChampionRoleProfile],
) -> np.ndarray:
    """Vectorized macro feature matrix of shape ``(N, len(MACRO_FEATURE_NAMES))``."""
    n = len(teams)
    if n == 0:
        return np.empty((0, len(MACRO_FEATURE_NAMES)), dtype=np.float64)

    teams_arr = np.asarray(teams, dtype=np.int64)
    unique_ids = np.unique(teams_arr)
    max_id = int(unique_ids[-1]) + 1

    frontline_lut = np.zeros(max_id, dtype=np.float64)
    marksman_lut = np.zeros(max_id, dtype=np.float64)
    engage_lut = np.zeros(max_id, dtype=np.float64)
    aoe_lut = np.zeros(max_id, dtype=np.float64)
    carry_lut = np.zeros(max_id, dtype=np.float64)
    peel_lut = np.zeros(max_id, dtype=np.float64)
    ap_lut = np.full(max_id, 0.5, dtype=np.float64)
    ad_lut = np.full(max_id, 0.5, dtype=np.float64)

    for cid in unique_ids:
        p = profiles.get(int(cid))
        if p is not None:
            frontline_lut[cid] = 1.0 if p.is_frontline else 0.0
            marksman_lut[cid] = 1.0 if p.is_marksman else 0.0
            engage_lut[cid] = 1.0 if p.is_engage else 0.0
            aoe_lut[cid] = 1.0 if p.is_aoe_followup else 0.0
            carry_lut[cid] = 1.0 if p.is_hypercarry else 0.0
            peel_lut[cid] = 1.0 if p.is_peel else 0.0
            ap_lut[cid] = p.ap_weight
            ad_lut[cid] = p.ad_weight

    frontline = frontline_lut[teams_arr].sum(axis=1)
    marksmen = marksman_lut[teams_arr].sum(axis=1)
    engage = engage_lut[teams_arr].sum(axis=1)
    aoe = aoe_lut[teams_arr].sum(axis=1)
    carry = carry_lut[teams_arr].sum(axis=1)
    peel = peel_lut[teams_arr].sum(axis=1)
    ap_sum = ap_lut[teams_arr].sum(axis=1)
    ad_sum = ad_lut[teams_arr].sum(axis=1)
    dmg_total = np.maximum(1e-6, ap_sum + ad_sum)
    ap_share = ap_sum / dmg_total
    ad_share = ad_sum / dmg_total

    return np.column_stack(
        [
            (frontline == 0.0).astype(np.float64),
            np.maximum(0.0, marksmen - 2.0),
            (engage == 0.0).astype(np.float64),
            1.0 - np.abs(ap_share - ad_share),
            ((engage >= 1.0) & (aoe >= 1.0)).astype(np.float64),
            ((carry >= 1.0) & (peel >= 1.0)).astype(np.float64),
        ]
    )


def check_macro_collinearity(
    team_champ_indices: np.ndarray,
    macro_features: np.ndarray,
    *,
    num_champions: int,
    feature_names: Sequence[str] = MACRO_FEATURE_NAMES,
    max_r2: float = 0.95,
) -> dict[str, float]:
    """CI collinearity guard (DESIGN §6.4): regress each macro feature on champion one-hots.

    Raises ``ValueError`` if any macro feature achieves ``R² > max_r2``, which
    indicates it is effectively linear in champion indicators and would collapse
    into solo weights ``w_i`` in M2.
    """
    n_rows = team_champ_indices.shape[0]
    if n_rows < 2:
        raise ValueError("Need at least 2 team rows to run collinearity R² check")

    one_hot = np.zeros((n_rows, num_champions), dtype=np.float64)
    row_idx = np.arange(n_rows)[:, None]
    one_hot[row_idx, team_champ_indices] = 1.0

    # Because every team has sum(x_i) = 5, an intercept is already in the column span.
    r2_by_feature: dict[str, float] = {}
    violations: list[str] = []

    for col_idx, name in enumerate(feature_names):
        y = macro_features[:, col_idx].astype(np.float64)
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot < 1e-12:
            # Constant feature on this sample; report R² = 0.0 (not linearly confounded)
            r2_by_feature[name] = 0.0
            continue

        coef, *_ = np.linalg.lstsq(one_hot, y, rcond=None)
        y_hat = one_hot @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        r2_by_feature[name] = r2
        if r2 > max_r2:
            violations.append(f"{name} (R²={r2:.4f} > {max_r2})")

    if violations:
        raise ValueError(
            "Macro feature collinearity violation (DESIGN §6.4): "
            + ", ".join(violations)
            + ". Remove linear role counts or quadratic terms."
        )

    return r2_by_feature
