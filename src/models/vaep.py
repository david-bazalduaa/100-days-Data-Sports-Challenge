"""Simplified VAEP (Valuing Actions by Estimating Probabilities) module.

Day 56: Simplified VAEP Action Valuation Model.
Phase 3: Predictive Modeling, Calibration & Simulation.

This module converts StatsBomb event streams into a simplified SPADL on-ball
action representation, engineers mirrored spatial-contextual game-state features,
and constructs non-leaking k-action horizon labels (`scores` and `concedes`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "football" / "vaep_model.joblib"
)
PITCH_LENGTH: float = 120.0
PITCH_WIDTH: float = 80.0
GOAL_X: float = 120.0
GOAL_Y: float = 40.0
OWN_GOAL_X: float = 0.0
OWN_GOAL_Y: float = 40.0

ACTIVE_GK_TYPES: frozenset[str] = frozenset(
    {
        "Shot Saved",
        "Collected",
        "Keeper Sweeper",
        "Punch",
        "Save",
        "Penalty Saved",
        "Smother",
        "Shot Saved to Post",
        "Shot Saved Off Target",
    }
)

SUCCESS_OUTCOMES_TACKLE_INT: frozenset[str] = frozenset(
    {
        "Won",
        "Success In Play",
        "Success Out",
    }
)

SUCCESS_OUTCOMES_GK: frozenset[str] = frozenset(
    {
        "Success",
        "In Play Safe",
        "Touched Out",
        "Claim",
        "Clear",
        "Saved Twice",
        "Punched out",
        "Collected Twice",
        "Won",
        "Success In Play",
    }
)

ACTION_TYPE_MAP: dict[str, int] = {
    "pass": 0,
    "carry": 1,
    "shot": 2,
    "dribble": 3,
    "tackle": 4,
    "interception": 5,
    "clearance": 6,
    "block": 7,
    "recovery": 8,
    "keeper_action": 9,
    "miscontrol": 10,
    "dispossessed": 11,
    "foul": 12,
    "own_goal": 13,
}


def _extract_xy(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Extract (x, y) float arrays from a Series of 2D/3D coordinate sequences."""
    n = len(series)
    xs = np.full(n, np.nan, dtype=np.float64)
    ys = np.full(n, np.nan, dtype=np.float64)
    for idx, val in enumerate(series):
        if val is not None and not (isinstance(val, float) and np.isnan(val)) and len(val) >= 2:
            xs[idx] = float(val[0])
            ys[idx] = float(val[1])
    return xs, ys


def _dist_and_angle_to_point(
    x: np.ndarray, y: np.ndarray, target_x: float, target_y: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Euclidean distance and absolute angle (radians) to a pitch target."""
    dx = target_x - x
    dy = target_y - y
    dist = np.hypot(dx, dy)
    angle = np.abs(np.arctan2(dy, np.where(dx == 0.0, 1e-6, dx)))
    return dist, angle


def convert_events_to_spadl(events_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw StatsBomb events into a simplified chronological SPADL table.

    Passive events (`Ball Receipt*`, `Pressure`, `Shot Faced`), penalty shootouts
    (`period >= 5`), and post-goal leakage events (`Goal Conceded`, `Penalty Conceded`)
    are excluded. Coordinates follow StatsBomb's left-to-right convention for the
    acting team (`120 x 80`, attacking toward `x = 120`).

    Parameters
    ----------
    events_df : pd.DataFrame
        Raw StatsBomb events dataframe.

    Returns
    -------
    pd.DataFrame
        Chronologically ordered on-ball actions with unified `action_type`,
        `success`, spatial start/end coordinates, and goal indicators.
    """
    df = events_df[events_df["period"] < 5].copy()

    t = df["type"]
    is_pass = t == "Pass"
    is_carry = t == "Carry"
    is_shot = t == "Shot"
    is_dribble = t == "Dribble"
    is_tackle = (t == "Duel") & (df["duel_type"] == "Tackle")
    is_interception = t == "Interception"
    is_clearance = t == "Clearance"
    is_block = t == "Block"
    is_recovery = t == "Ball Recovery"
    is_gk = (t == "Goal Keeper") & (df["goalkeeper_type"].isin(ACTIVE_GK_TYPES))
    is_miscontrol = t == "Miscontrol"
    is_dispossessed = t == "Dispossessed"
    is_foul = t == "Foul Committed"
    is_own_goal = t == "Own Goal Against"

    keep_mask = (
        is_pass
        | is_carry
        | is_shot
        | is_dribble
        | is_tackle
        | is_interception
        | is_clearance
        | is_block
        | is_recovery
        | is_gk
        | is_miscontrol
        | is_dispossessed
        | is_foul
        | is_own_goal
    )
    df = df.loc[keep_mask].sort_values(["match_id", "period", "index"]).reset_index(drop=True)

    # Map unified SPADL action type
    t_sub = df["type"]
    action_type = np.select(
        [
            t_sub == "Pass",
            t_sub == "Carry",
            t_sub == "Shot",
            t_sub == "Dribble",
            t_sub == "Duel",
            t_sub == "Interception",
            t_sub == "Clearance",
            t_sub == "Block",
            t_sub == "Ball Recovery",
            t_sub == "Goal Keeper",
            t_sub == "Miscontrol",
            t_sub == "Dispossessed",
            t_sub == "Foul Committed",
            t_sub == "Own Goal Against",
        ],
        [
            "pass",
            "carry",
            "shot",
            "dribble",
            "tackle",
            "interception",
            "clearance",
            "block",
            "recovery",
            "keeper_action",
            "miscontrol",
            "dispossessed",
            "foul",
            "own_goal",
        ],
        default="other",
    )

    # Unified binary success flag (1 = action succeeded, 0 = failed/lost/conceded)
    success = np.zeros(len(df), dtype=np.int8)
    success[action_type == "pass"] = (
        df.loc[action_type == "pass", "pass_outcome"].isna().astype(np.int8)
    )
    success[action_type == "carry"] = 1
    success[action_type == "shot"] = (
        df.loc[action_type == "shot", "shot_outcome"] == "Goal"
    ).astype(np.int8)
    success[action_type == "dribble"] = (
        df.loc[action_type == "dribble", "dribble_outcome"] == "Complete"
    ).astype(np.int8)
    success[action_type == "tackle"] = (
        df.loc[action_type == "tackle", "duel_outcome"]
        .isin(SUCCESS_OUTCOMES_TACKLE_INT)
        .astype(np.int8)
    )
    success[action_type == "interception"] = (
        df.loc[action_type == "interception", "interception_outcome"]
        .isin(SUCCESS_OUTCOMES_TACKLE_INT)
        .astype(np.int8)
    )
    success[action_type == "clearance"] = 1
    success[action_type == "block"] = 1
    success[action_type == "recovery"] = 1
    success[action_type == "keeper_action"] = (
        df.loc[action_type == "keeper_action", "goalkeeper_outcome"]
        .isin(SUCCESS_OUTCOMES_GK)
        .astype(np.int8)
    )

    # Extract start & end coordinates
    start_x, start_y = _extract_xy(df["location"])
    pass_ex, pass_ey = _extract_xy(df["pass_end_location"])
    carry_ex, carry_ey = _extract_xy(df["carry_end_location"])
    shot_ex, shot_ey = _extract_xy(df["shot_end_location"])
    gk_ex, gk_ey = _extract_xy(df["goalkeeper_end_location"])

    end_x = start_x.copy()
    end_y = start_y.copy()
    for mask_arr, ex, ey in [
        (action_type == "pass", pass_ex, pass_ey),
        (action_type == "carry", carry_ex, carry_ey),
        (action_type == "shot", shot_ex, shot_ey),
        (action_type == "keeper_action", gk_ex, gk_ey),
    ]:
        valid_end = mask_arr & np.isfinite(ex) & np.isfinite(ey)
        end_x[valid_end] = ex[valid_end]
        end_y[valid_end] = ey[valid_end]

    # Guard against rare missing coordinates
    valid_coords = np.isfinite(start_x) & np.isfinite(start_y)
    is_goal_scored = ((action_type == "shot") & (df["shot_outcome"] == "Goal")).astype(np.int8)
    is_own_goal_flag = (action_type == "own_goal").astype(np.int8)
    is_penalty = ((action_type == "shot") & (df["shot_type"] == "Penalty")).astype(np.int8)
    under_pressure = df["under_pressure"].fillna(False).astype(np.int8)
    time_seconds = (df["minute"].astype(float) * 60.0) + df["second"].astype(float)

    spadl = pd.DataFrame(
        {
            "event_id": df["id"].values,
            "match_id": df["match_id"].values,
            "period": df["period"].astype(np.int8).values,
            "index": df["index"].values,
            "time_seconds": time_seconds.values,
            "minute": df["minute"].astype(np.int16).values,
            "second": df["second"].astype(np.int8).values,
            "possession": df["possession"].values,
            "team_id": df["team_id"].values,
            "team": df["team"].values,
            "player_id": df["player_id"].values,
            "player": df["player"].values,
            "action_type": action_type,
            "action_type_id": pd.Series(action_type).map(ACTION_TYPE_MAP).astype(np.int8).values,
            "success": success,
            "start_x": np.clip(start_x, 0.0, PITCH_LENGTH),
            "start_y": np.clip(start_y, 0.0, PITCH_WIDTH),
            "end_x": np.clip(end_x, 0.0, PITCH_LENGTH),
            "end_y": np.clip(end_y, 0.0, PITCH_WIDTH),
            "under_pressure": under_pressure.values,
            "is_penalty": is_penalty,
            "is_goal": is_goal_scored,
            "is_own_goal": is_own_goal_flag,
        }
    )

    return spadl.loc[valid_coords].reset_index(drop=True)


def build_vaep_features(actions_df: pd.DataFrame) -> pd.DataFrame:
    """Build mirrored spatial-contextual game-state features for VAEP models.

    Captures the current action (`a_i`) plus the two preceding actions (`a_{i-1}`,
    `a_{i-2}`) within the same `(match_id, period)`. Whenever possession changes
    (`team_id[i] != team_id[i-lag]`), previous coordinates are mirrored via
    `(120 - x, 80 - y)` into the acting team's left-to-right frame of reference.

    Parameters
    ----------
    actions_df : pd.DataFrame
        Output of `convert_events_to_spadl`.

    Returns
    -------
    pd.DataFrame
        Numeric feature matrix aligned row-for-row with `actions_df`.
    """
    df = actions_df
    sx = df["start_x"].to_numpy(dtype=np.float64)
    sy = df["start_y"].to_numpy(dtype=np.float64)
    ex = df["end_x"].to_numpy(dtype=np.float64)
    ey = df["end_y"].to_numpy(dtype=np.float64)

    start_dist_goal, start_angle_goal = _dist_and_angle_to_point(sx, sy, GOAL_X, GOAL_Y)
    end_dist_goal, end_angle_goal = _dist_and_angle_to_point(ex, ey, GOAL_X, GOAL_Y)
    end_dist_own_goal, _ = _dist_and_angle_to_point(ex, ey, OWN_GOAL_X, OWN_GOAL_Y)

    dx = ex - sx
    dy = ey - sy
    movement = np.hypot(dx, dy)
    goal_dist_delta = start_dist_goal - end_dist_goal  # positive = moved closer to opponent goal

    feats = pd.DataFrame(
        {
            "action_type_id": df["action_type_id"].astype(np.int8).values,
            "success": df["success"].astype(np.int8).values,
            "under_pressure": df["under_pressure"].astype(np.int8).values,
            "is_penalty": df["is_penalty"].astype(np.int8).values,
            "period": df["period"].astype(np.int8).values,
            "time_seconds": df["time_seconds"].astype(np.float32).values,
            "start_x": sx,
            "start_y": sy,
            "end_x": ex,
            "end_y": ey,
            "dx": dx,
            "dy": dy,
            "movement": movement,
            "start_dist_goal": start_dist_goal,
            "start_angle_goal": start_angle_goal,
            "end_dist_goal": end_dist_goal,
            "end_angle_goal": end_angle_goal,
            "end_dist_own_goal": end_dist_own_goal,
            "goal_dist_delta": goal_dist_delta,
        },
        index=df.index,
    )

    # Add previous 1 and 2 action context strictly within (match_id, period)
    grp = df.groupby(["match_id", "period"], sort=False)
    cur_team = df["team_id"].to_numpy()
    cur_time = df["time_seconds"].to_numpy(dtype=np.float64)

    for lag in (1, 2):
        prev_team = grp["team_id"].shift(lag).to_numpy()
        has_prev = pd.notna(prev_team)
        same_team = np.where(has_prev, (prev_team == cur_team).astype(np.int8), -1)

        prev_type = grp["action_type_id"].shift(lag).fillna(-1).to_numpy(dtype=np.int8)
        prev_succ = grp["success"].shift(lag).fillna(-1).to_numpy(dtype=np.int8)

        raw_pex = grp["end_x"].shift(lag).to_numpy(dtype=np.float64)
        raw_pey = grp["end_y"].shift(lag).to_numpy(dtype=np.float64)

        # Mirror coordinates into acting team's attacking frame if team switched
        need_mirror = has_prev & (prev_team != cur_team)
        pex = np.where(need_mirror, PITCH_LENGTH - raw_pex, raw_pex)
        pey = np.where(need_mirror, PITCH_WIDTH - raw_pey, raw_pey)
        pex = np.where(has_prev, pex, sx)
        pey = np.where(has_prev, pey, sy)

        prev_dist_goal, _ = _dist_and_angle_to_point(pex, pey, GOAL_X, GOAL_Y)
        prev_time = grp["time_seconds"].shift(lag).to_numpy(dtype=np.float64)
        dt = np.where(has_prev, np.maximum(0.0, cur_time - prev_time), 0.0)
        speed_from_prev = np.hypot(sx - pex, sy - pey) / np.maximum(dt, 0.5)

        feats[f"prev{lag}_same_team"] = same_team
        feats[f"prev{lag}_action_type_id"] = prev_type
        feats[f"prev{lag}_success"] = prev_succ
        feats[f"prev{lag}_end_x"] = pex
        feats[f"prev{lag}_end_y"] = pey
        feats[f"prev{lag}_dist_goal"] = prev_dist_goal
        feats[f"prev{lag}_dt"] = dt
        feats[f"prev{lag}_speed"] = speed_from_prev

    return feats


def create_vaep_labels(actions_df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Create binary k-action horizon labels (`scores` and `concedes`) per action.

    For action `i` executed by team `T` within `(match_id, period)`:
    - `scores[i] = 1` if team `T` scores a goal (regular shot goal or opponent own goal)
      within the inclusive window `[i, i + k - 1]` inside the same period.
    - `concedes[i] = 1` if the opposing team scores within `[i, i + k - 1]` inside
      the same period.

    Parameters
    ----------
    actions_df : pd.DataFrame
        Output of `convert_events_to_spadl`.
    k : int, default=10
        Look-ahead action window size (inclusive of current action).

    Returns
    -------
    pd.DataFrame
        DataFrame with integer columns `scores` and `concedes`.
    """
    if k < 1:
        raise ValueError("Horizon `k` must be >= 1.")

    n = len(actions_df)
    scores = np.zeros(n, dtype=np.int8)
    concedes = np.zeros(n, dtype=np.int8)

    # Identify who scored on each row: regular goal -> acting team; own goal -> opponent team
    for _, grp in actions_df.groupby(["match_id", "period"], sort=False):
        idxs = grp.index.to_numpy()
        teams = grp["team_id"].to_numpy()
        goals = grp["is_goal"].to_numpy()
        own_goals = grp["is_own_goal"].to_numpy()
        m = len(idxs)

        for pos in range(m):
            if goals[pos] == 1:
                scoring_team = teams[pos]
            elif own_goals[pos] == 1:
                # Own goal benefits the opponent of the acting team
                scoring_team = None
                conceding_team = teams[pos]
            else:
                continue

            win_start = max(0, pos - k + 1)
            win_idxs = idxs[win_start : pos + 1]
            win_teams = teams[win_start : pos + 1]

            if goals[pos] == 1:
                scores[win_idxs[win_teams == scoring_team]] = 1
                concedes[win_idxs[win_teams != scoring_team]] = 1
            else:
                concedes[win_idxs[win_teams == conceding_team]] = 1
                scores[win_idxs[win_teams != conceding_team]] = 1

    return pd.DataFrame({"scores": scores, "concedes": concedes}, index=actions_df.index)


def resolve_xgb_device(prefer_cuda: bool = True) -> str:
    """Detect whether XGBoost CUDA acceleration is available; fallback cleanly to CPU."""
    if not prefer_cuda:
        return "cpu"
    try:
        probe_x = np.zeros((16, 2), dtype=np.float32)
        probe_y = np.array([0, 1] * 8, dtype=np.int32)
        XGBClassifier(
            n_estimators=2, max_depth=2, tree_method="hist", device="cuda", verbosity=0
        ).fit(probe_x, probe_y)
        return "cuda"
    except Exception:
        return "cpu"


def build_vaep_classifier(
    device: str = "auto",
    random_state: int = 42,
    **overrides: Any,
) -> XGBClassifier:
    """Create a regularized histogram XGBClassifier tuned for rare-event calibration.

    Uses GPU (`device="cuda"`, `tree_method="hist"`) when available, or full
    multi-threaded CPU (`n_jobs=-1`) otherwise. Preserves natural class priors
    (`scale_pos_weight=1.0`) so predicted probabilities remain directly additive
    and subtractable in VAEP deltas.
    """
    resolved_device = resolve_xgb_device(prefer_cuda=True) if device == "auto" else device
    params: dict[str, Any] = {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "scale_pos_weight": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": resolved_device,
        "n_jobs": -1,
        "random_state": random_state,
        "verbosity": 0,
    }
    params.update(overrides)
    return XGBClassifier(**params)


def compute_vaep_values(
    actions_df: pd.DataFrame,
    p_scores: np.ndarray,
    p_concedes: np.ndarray,
) -> pd.DataFrame:
    """Compute VAEP offensive, defensive, and total values per action.

    Handles possession switches (`team_id[i] != team_id[i-1]`) by swapping
    previous scoring and conceding probabilities into the acting team's frame,
    and resets previous probabilities to `0.0` at period kickoffs or immediately
    following a goal/own goal so kickoff passes receive no phantom credit.

    Parameters
    ----------
    actions_df : pd.DataFrame
        Chronologically ordered SPADL dataframe from `convert_events_to_spadl`.
    p_scores : np.ndarray
        Predicted `P(scores within k actions)` for each action state.
    p_concedes : np.ndarray
        Predicted `P(concedes within k actions)` for each action state.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned with `actions_df` containing `p_scores`, `p_concedes`,
        `offensive_value`, `defensive_value`, and `vaep_value`.
    """
    ps = np.clip(np.asarray(p_scores, dtype=np.float64), 0.0, 1.0)
    pc = np.clip(np.asarray(p_concedes, dtype=np.float64), 0.0, 1.0)

    tmp = pd.DataFrame(
        {
            "match_id": actions_df["match_id"].values,
            "period": actions_df["period"].values,
            "team_id": actions_df["team_id"].values,
            "is_goal_event": (
                (actions_df["is_goal"] == 1) | (actions_df["is_own_goal"] == 1)
            ).values,
            "ps": ps,
            "pc": pc,
        },
        index=actions_df.index,
    )

    grp = tmp.groupby(["match_id", "period"], sort=False)
    prev_team = grp["team_id"].shift(1).to_numpy()
    prev_ps = grp["ps"].shift(1).to_numpy()
    prev_pc = grp["pc"].shift(1).to_numpy()
    prev_was_goal = grp["is_goal_event"].shift(1).fillna(False).to_numpy(dtype=bool)

    is_reset = pd.isna(prev_team) | prev_was_goal
    same_team = (~is_reset) & (prev_team == tmp["team_id"].to_numpy())

    aligned_prev_ps = np.where(is_reset, 0.0, np.where(same_team, prev_ps, prev_pc))
    aligned_prev_pc = np.where(is_reset, 0.0, np.where(same_team, prev_pc, prev_ps))

    offensive_value = ps - aligned_prev_ps
    defensive_value = -(pc - aligned_prev_pc)
    vaep_value = offensive_value + defensive_value

    return pd.DataFrame(
        {
            "p_scores": ps,
            "p_concedes": pc,
            "offensive_value": offensive_value,
            "defensive_value": defensive_value,
            "vaep_value": vaep_value,
        },
        index=actions_df.index,
    )


def aggregate_player_vaep(
    valued_actions: pd.DataFrame,
    minutes_df: pd.DataFrame,
    min_minutes: float = 180.0,
) -> pd.DataFrame:
    """Aggregate player-level VAEP metrics and normalize per 90 minutes.

    Parameters
    ----------
    valued_actions : pd.DataFrame
        SPADL actions concatenated with `compute_vaep_values` outputs.
    minutes_df : pd.DataFrame
        Player metadata table containing `player_id`, `player_name`, `team_name`,
        `primary_position`, `position_group`, and `total_minutes_played`.
    min_minutes : float, default=180.0
        Minimum tournament minutes required for Per-90 rankings.

    Returns
    -------
    pd.DataFrame
        Qualified players with total and per-90 offensive, defensive, and total VAEP.
    """
    valid = valued_actions[valued_actions["player_id"].notna()].copy()
    agg = valid.groupby("player_id", as_index=False).agg(
        n_actions=("event_id", "count"),
        offensive_vaep=("offensive_value", "sum"),
        defensive_vaep=("defensive_value", "sum"),
        total_vaep=("vaep_value", "sum"),
        vaep_non_shot=(
            "vaep_value",
            lambda s: float(s[valid.loc[s.index, "action_type"] != "shot"].sum()),
        ),
    )

    meta_cols = [
        "player_id",
        "player_name",
        "team_name",
        "matches_played",
        "primary_position",
        "position_group",
        "total_minutes_played",
    ]
    meta = minutes_df[[c for c in meta_cols if c in minutes_df.columns]].drop_duplicates(
        "player_id"
    )
    merged = meta.merge(agg, on="player_id", how="inner")
    merged = merged[merged["total_minutes_played"] >= min_minutes].copy()

    scale_90 = 90.0 / merged["total_minutes_played"]
    merged["offensive_vaep_p90"] = merged["offensive_vaep"] * scale_90
    merged["defensive_vaep_p90"] = merged["defensive_vaep"] * scale_90
    merged["vaep_p90"] = merged["total_vaep"] * scale_90
    merged["vaep_non_shot_p90"] = merged["vaep_non_shot"] * scale_90
    merged["vaep_per_100_actions"] = (
        merged["total_vaep"] / np.maximum(merged["n_actions"], 1) * 100.0
    )
    return merged.sort_values("vaep_p90", ascending=False).reset_index(drop=True)


class SimplifiedVAEPModel:
    """Reusable end-to-end Simplified VAEP action valuation pipeline."""

    def __init__(
        self,
        k: int = 10,
        device: str = "auto",
        calibrate_concedes: bool = True,
        random_state: int = 42,
    ) -> None:
        """Initialize Simplified VAEP horizon, compute device, and calibration flags."""
        self.k = k
        self.device = resolve_xgb_device(prefer_cuda=True) if device == "auto" else device
        self.calibrate_concedes = calibrate_concedes
        self.random_state = random_state
        self.scores_model: XGBClassifier | None = None
        self.concedes_model: XGBClassifier | None = None
        self.concedes_calibrator: LogisticRegression | None = None
        self.feature_names_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y_scores: np.ndarray,
        y_concedes: np.ndarray,
        oof_concedes_probs: np.ndarray | None = None,
    ) -> SimplifiedVAEPModel:
        """Fit scoring and conceding GBDT classifiers (plus optional Platt scaling)."""
        X_f32 = X.astype(np.float32)
        self.feature_names_ = list(X.columns)

        self.scores_model = build_vaep_classifier(
            device=self.device, random_state=self.random_state
        )
        self.scores_model.fit(X_f32, np.asarray(y_scores, dtype=np.int32))

        self.concedes_model = build_vaep_classifier(
            device=self.device, random_state=self.random_state + 1
        )
        self.concedes_model.fit(X_f32, np.asarray(y_concedes, dtype=np.int32))

        if self.calibrate_concedes and oof_concedes_probs is not None:
            p_oof = np.clip(np.asarray(oof_concedes_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
            logits = np.log(p_oof / (1.0 - p_oof)).reshape(-1, 1)
            self.concedes_calibrator = LogisticRegression(C=10.0).fit(
                logits, np.asarray(y_concedes, dtype=np.int32)
            )
        return self

    def predict_probabilities(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated `(p_scores, p_concedes)` probability arrays."""
        if self.scores_model is None or self.concedes_model is None:
            raise RuntimeError("SimplifiedVAEPModel must be fitted before prediction.")
        if X.empty:
            raise ValueError(
                "Input VAEP feature DataFrame is empty; at least one action is required."
            )
        missing_cols = [col for col in self.feature_names_ if col not in X.columns]
        if missing_cols:
            raise ValueError(f"Missing required VAEP feature columns: {missing_cols}")
        X_f32 = X[self.feature_names_].astype(np.float32)
        p_scores = self.scores_model.predict_proba(X_f32)[:, 1]
        p_concedes_raw = self.concedes_model.predict_proba(X_f32)[:, 1]
        if self.concedes_calibrator is not None:
            p_c = np.clip(p_concedes_raw, 1e-6, 1.0 - 1e-6)
            logits = np.log(p_c / (1.0 - p_c)).reshape(-1, 1)
            p_concedes = self.concedes_calibrator.predict_proba(logits)[:, 1]
        else:
            p_concedes = p_concedes_raw
        return np.clip(p_scores, 0.0, 1.0), np.clip(p_concedes, 0.0, 1.0)

    def value_actions(
        self, actions_df: pd.DataFrame, X: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Score every SPADL action with offensive, defensive, and total VAEP deltas."""
        feats = build_vaep_features(actions_df) if X is None else X
        ps, pc = self.predict_probabilities(feats)
        return pd.concat(
            [
                actions_df.reset_index(drop=True),
                compute_vaep_values(actions_df, ps, pc).reset_index(drop=True),
            ],
            axis=1,
        )

    def save(self, path: str | Path) -> Path:
        """Persist fitted VAEP model artifact via joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path | None = None) -> SimplifiedVAEPModel:
        """Load a persisted SimplifiedVAEPModel from disk."""
        target = Path(path) if path is not None else DEFAULT_MODEL_PATH
        if not target.exists():
            raise FileNotFoundError(f"SimplifiedVAEPModel artifact not found at: {target}")
        obj = joblib.load(target)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SimplifiedVAEPModel, got {type(obj).__name__}.")
        return obj
