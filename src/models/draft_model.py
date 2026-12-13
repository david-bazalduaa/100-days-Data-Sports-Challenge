"""Production training, calibration, and inference module for NFL DraftEdge (w_av/yr)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.validation.temporal_cv import SeasonBasedSplit

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "nfl" / "draft_model.joblib"
)
TEAM_NORMALIZATION_MAP: dict[str, str] = {"STL": "LAR", "SDG": "LAC", "OAK": "LVR"}
CAPITAL_FEATURES: tuple[str, ...] = ("log_pick", "draft_value_curve")
QUALITY_STARTER_THRESHOLD: float = 3.0
BUST_THRESHOLD: float = 1.0
STAR_THRESHOLD: float = 6.0
RISK_TIER_NAMES: tuple[str, ...] = ("Bust", "Backup/Depth", "Solid Starter", "Star")
RISK_TIER_PROB_COLS: tuple[str, ...] = (
    "prob_bust",
    "prob_backup",
    "prob_solid_starter",
    "prob_star",
)

DRAFT_NUMERIC_FEATURES: tuple[str, ...] = (
    "pick",
    "round",
    "log_pick",
    "draft_value_curve",
    "age_at_draft",
    "is_young_prospect",
    "ht_inches_z",
    "wt_z",
    "forty_z",
    "vertical_z",
    "broad_jump_z",
    "bench_z",
    "cone_z",
    "shuttle_z",
    "speed_score_z",
    "explosiveness_z",
    "agility_z",
    "athletic_composite_z",
    "has_combine_data",
    "combine_drills_completed",
    "is_power5",
    "conference_strength",
    "school_prior_picks_rate",
)
DRAFT_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "pos_group",
    "conference_group",
    "school_tier",
    "draft_day",
    "team_norm",
)
ALL_MODEL_FEATURES: tuple[str, ...] = DRAFT_NUMERIC_FEATURES + DRAFT_CATEGORICAL_FEATURES

DRAFT_ZSCORE_FEATURES: tuple[str, ...] = (
    "ht_inches_z",
    "wt_z",
    "forty_z",
    "vertical_z",
    "broad_jump_z",
    "bench_z",
    "cone_z",
    "shuttle_z",
    "speed_score_z",
    "explosiveness_z",
    "agility_z",
    "athletic_composite_z",
)
DRAFT_FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "pick": (1.0, 300.0),
    "round": (1.0, 7.0),
    "log_pick": (0.0, 6.0),
    "draft_value_curve": (0.05, 1.0),
    "age_at_draft": (18.0, 32.0),
    "is_young_prospect": (0.0, 1.0),
    "has_combine_data": (0.0, 1.0),
    "combine_drills_completed": (0.0, 8.0),
    "is_power5": (0.0, 1.0),
    "conference_strength": (0.0, 5.0),
    "school_prior_picks_rate": (0.0, 20.0),
    **{col: (-8.0, 8.0) for col in DRAFT_ZSCORE_FEATURES},
}
REQUIRED_ARTIFACT_KEYS: tuple[str, ...] = (
    "capital_model",
    "residual_model",
    "q10_model",
    "q90_model",
    "hit_model",
    "cat_categories",
    "feature_names",
    "metadata",
)

DEFAULT_RESIDUAL_PARAMS: dict[str, Any] = {
    "n_estimators": 120,
    "max_depth": 3,
    "learning_rate": 0.02,
    "min_child_weight": 60,
    "reg_lambda": 40.0,
    "reg_alpha": 2.0,
    "subsample": 0.80,
    "colsample_bytree": 0.75,
}
DEFAULT_QUANTILE_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.03,
    "min_child_weight": 60,
    "reg_lambda": 30.0,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
}
DEFAULT_HIT_PARAMS: dict[str, Any] = {
    "n_estimators": 140,
    "max_depth": 3,
    "learning_rate": 0.025,
    "min_child_weight": 45,
    "reg_lambda": 25.0,
    "reg_alpha": 1.0,
    "subsample": 0.80,
    "colsample_bytree": 0.75,
}


def _coerce_prospects_to_dataframe(
    prospects: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Normalize supported prospect inputs into a clean DataFrame copy."""
    if isinstance(prospects, pd.DataFrame):
        return prospects.copy()
    if isinstance(prospects, Mapping):
        return pd.DataFrame([dict(prospects)])
    if isinstance(prospects, Sequence) and not isinstance(prospects, (str, bytes)):
        return pd.DataFrame([dict(row) for row in prospects])
    raise TypeError(
        "prospects must be a pandas DataFrame, a single feature mapping, or a sequence of mappings."
    )


def prepare_draft_features(
    prospects: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    cat_categories: Mapping[str, Sequence[Any]] | None = None,
    feature_ranges: Mapping[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Validate required Draft schema, finite domain bounds, and categorical encodings without leakage."""
    df = _coerce_prospects_to_dataframe(prospects)
    if df.empty:
        raise ValueError("Input prospects container is empty; at least one prospect is required.")

    if "pick" not in df.columns:
        raise ValueError("Missing required 'pick' column for draft capital baseline.")

    pick_vals = pd.to_numeric(df["pick"], errors="coerce")
    pick_lo, pick_hi = (feature_ranges or DRAFT_FEATURE_RANGES).get("pick", (1.0, 300.0))
    if (
        not np.isfinite(pick_vals.to_numpy(dtype=float)).all()
        or (pick_vals < pick_lo).any()
        or (pick_vals > pick_hi).any()
    ):
        raise ValueError(
            f"Feature 'pick' must contain finite values within [{pick_lo}, {pick_hi}]."
        )

    if "log_pick" not in df.columns:
        df["log_pick"] = np.log(pick_vals)
    if "draft_value_curve" not in df.columns:
        df["draft_value_curve"] = pick_vals ** (-0.40)

    if "team_norm" not in df.columns:
        raw_team = df["team"] if "team" in df.columns else pd.Series("UNKNOWN", index=df.index)
        df["team_norm"] = raw_team.fillna("UNKNOWN").astype(str).replace(TEAM_NORMALIZATION_MAP)
    else:
        df["team_norm"] = (
            df["team_norm"].fillna("UNKNOWN").astype(str).replace(TEAM_NORMALIZATION_MAP)
        )

    missing_cols = [col for col in ALL_MODEL_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required draft model feature columns: {missing_cols}")

    active_ranges = dict(DRAFT_FEATURE_RANGES)
    if feature_ranges is not None:
        active_ranges.update(feature_ranges)

    prepared = df[list(ALL_MODEL_FEATURES)].copy()
    for col in DRAFT_NUMERIC_FEATURES:
        values = pd.to_numeric(prepared[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Numeric feature '{col}' contains NaN or non-finite values.")
        if col in active_ranges:
            lo, hi = active_ranges[col]
            if (values < lo).any() or (values > hi).any():
                raise ValueError(
                    f"Numeric feature '{col}' contains values outside valid NFL bounds [{lo}, {hi}]."
                )
        prepared[col] = values

    for col in DRAFT_CATEGORICAL_FEATURES:
        series_str = prepared[col].astype("object").fillna("UNKNOWN").astype(str)
        if cat_categories is not None and col in cat_categories:
            cats = list(cat_categories[col])
            prepared[col] = pd.Categorical(series_str, categories=cats)
        else:
            cats = sorted(set(series_str.unique()) | {"UNKNOWN"})
            prepared[col] = pd.Categorical(series_str, categories=cats)

    return prepared


def _build_xgb_regressor(
    params: Mapping[str, Any],
    objective: str = "reg:squarederror",
    quantile_alpha: float | None = None,
    seed: int = 42,
) -> xgb.XGBRegressor:
    """Construct a CPU multi-threaded XGBRegressor with categorical histogram support."""
    kwargs: dict[str, Any] = {
        **params,
        "objective": objective,
        "enable_categorical": True,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": seed,
    }
    if quantile_alpha is not None:
        kwargs["quantile_alpha"] = float(quantile_alpha)
    return xgb.XGBRegressor(**kwargs)


def _fit_stage_estimators(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    residual_params: Mapping[str, Any],
    hit_threshold: float,
    seed: int,
) -> dict[str, Any]:
    """Fit capital baseline, residual GBDT, quantile bands, and starter-hit classifier."""
    capital_model = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))])
    capital_model.fit(X_tr[list(CAPITAL_FEATURES)], y_tr)
    base_tr = capital_model.predict(X_tr[list(CAPITAL_FEATURES)])
    res_tr = y_tr - base_tr

    residual_model = _build_xgb_regressor(residual_params, seed=seed).fit(X_tr, res_tr)
    q10_model = _build_xgb_regressor(
        DEFAULT_QUANTILE_PARAMS, objective="reg:quantileerror", quantile_alpha=0.10, seed=seed
    ).fit(X_tr, res_tr)
    q90_model = _build_xgb_regressor(
        DEFAULT_QUANTILE_PARAMS, objective="reg:quantileerror", quantile_alpha=0.90, seed=seed
    ).fit(X_tr, res_tr)

    y_hit_tr = (y_tr >= hit_threshold).astype(np.int64)
    hit_model = xgb.XGBClassifier(
        **DEFAULT_HIT_PARAMS,
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    hit_model.fit(X_tr, y_hit_tr)

    return {
        "capital_model": capital_model,
        "residual_model": residual_model,
        "q10_model": q10_model,
        "q90_model": q90_model,
        "hit_model": hit_model,
    }


def _raw_stage_predict(estimators: Mapping[str, Any], X_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Generate uncalibrated capital baseline, DraftEdge delta, quantile intervals, and hit probs."""
    base = estimators["capital_model"].predict(X_df[list(CAPITAL_FEATURES)]).astype(np.float64)
    delta = estimators["residual_model"].predict(X_df).astype(np.float64)
    raw_pred = base + delta
    raw_p10 = base + estimators["q10_model"].predict(X_df).astype(np.float64)
    raw_p90 = base + estimators["q90_model"].predict(X_df).astype(np.float64)
    raw_p10, raw_p90 = np.minimum(raw_p10, raw_p90), np.maximum(raw_p10, raw_p90)
    raw_hit_prob = np.clip(
        estimators["hit_model"].predict_proba(X_df)[:, 1].astype(np.float64), 1e-6, 1.0 - 1e-6
    )
    return {
        "base": base,
        "delta": delta,
        "raw_pred": raw_pred,
        "raw_p10": raw_p10,
        "raw_p90": raw_p90,
        "raw_hit_prob": raw_hit_prob,
    }


def _apply_calibrators(
    raw_out: Mapping[str, np.ndarray],
    reg_calibrator: IsotonicRegression | None,
    hit_calibrator: LogisticRegression | None,
) -> dict[str, np.ndarray]:
    """Apply post-hoc monotonic regression calibration and Platt starter-hit calibration."""
    if reg_calibrator is not None:
        pred_wav = np.clip(reg_calibrator.predict(raw_out["raw_pred"]), 0.0, None)
    else:
        pred_wav = np.clip(raw_out["raw_pred"], 0.0, None)

    pred_p10 = np.clip(np.minimum(raw_out["raw_p10"], pred_wav), 0.0, None)
    pred_p90 = np.maximum(raw_out["raw_p90"], pred_wav)

    if hit_calibrator is not None:
        logits_hit = logit(np.clip(raw_out["raw_hit_prob"], 1e-6, 1.0 - 1e-6))[:, None]
        prob_hit = np.clip(hit_calibrator.predict_proba(logits_hit)[:, 1], 0.0, 1.0)
    else:
        prob_hit = raw_out["raw_hit_prob"]

    return {
        "capital_baseline_wav_yr": raw_out["base"],
        "draft_edge_delta": raw_out["delta"],
        "pred_wav_per_yr": pred_wav,
        "pred_p10": pred_p10,
        "pred_p90": pred_p90,
        "prob_quality_starter": prob_hit,
    }


def compute_binary_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    """Compute quantile-binned Expected Calibration Error for binary probabilities."""
    pt, pp = calibration_curve(
        y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6), n_bins=n_bins, strategy="quantile"
    )
    return float(np.mean(np.abs(pt - pp)))


def compute_multiclass_brier(y_tier: np.ndarray, tier_probs: np.ndarray) -> float:
    """Compute multi-class Brier score across mutually exclusive career outcome tiers."""
    one_hot = np.eye(len(RISK_TIER_NAMES), dtype=np.float64)[np.asarray(y_tier, dtype=np.int64)]
    return float(np.mean(np.sum((np.asarray(tier_probs, dtype=np.float64) - one_hot) ** 2, axis=1)))


def assign_risk_tier_indices(y_wav: np.ndarray) -> np.ndarray:
    """Map continuous w_av/yr outcomes into discrete risk tier indices (0=Bust .. 3=Star)."""
    vals = np.asarray(y_wav, dtype=np.float64)
    return np.select(
        [vals < BUST_THRESHOLD, vals < QUALITY_STARTER_THRESHOLD, vals < STAR_THRESHOLD],
        [0, 1, 2],
        default=3,
    ).astype(np.int64)


def _build_tier_meta_features(
    pred_wav: np.ndarray,
    pred_p10: np.ndarray,
    pred_p90: np.ndarray,
    prob_hit: np.ndarray,
) -> np.ndarray:
    """Construct compact meta-features capturing level, asymmetry, spread, and starter odds."""
    mu = np.asarray(pred_wav, dtype=np.float64)
    p10 = np.asarray(pred_p10, dtype=np.float64)
    p90 = np.asarray(pred_p90, dtype=np.float64)
    p_hit = np.clip(np.asarray(prob_hit, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    spread = np.maximum(p90 - p10, 0.25)
    return np.column_stack([mu, np.log1p(np.maximum(mu, 0.0)), p10, p90, logit(p_hit), spread])


def _fit_conditional_tier_models(X_meta: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit Bayesian-chained conditional tier heads anchored on Quality Starter probability."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    non_hit_mask = y_arr < QUALITY_STARTER_THRESHOLD
    hit_mask = y_arr >= QUALITY_STARTER_THRESHOLD

    y_bust_cond = (y_arr[non_hit_mask] < BUST_THRESHOLD).astype(np.int64)
    y_star_cond = (y_arr[hit_mask] >= STAR_THRESHOLD).astype(np.int64)

    bust_prior = float(np.mean(y_bust_cond)) if non_hit_mask.any() else 0.60
    star_prior = float(np.mean(y_star_cond)) if hit_mask.any() else 0.22

    bust_pipe: Pipeline | None = None
    if int(non_hit_mask.sum()) >= 30 and len(np.unique(y_bust_cond)) == 2:
        bust_pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=0.5, max_iter=500)),
            ]
        ).fit(X_meta[non_hit_mask], y_bust_cond)

    star_pipe: Pipeline | None = None
    if int(hit_mask.sum()) >= 30 and len(np.unique(y_star_cond)) == 2:
        star_pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=0.5, max_iter=500)),
            ]
        ).fit(X_meta[hit_mask], y_star_cond)

    return {
        "bust_given_non_starter": bust_pipe,
        "star_given_starter": star_pipe,
        "bust_conditional_prior": bust_prior,
        "star_conditional_prior": star_prior,
    }


def _predict_tier_probabilities(
    pred_wav: np.ndarray,
    pred_p10: np.ndarray,
    pred_p90: np.ndarray,
    prob_hit: np.ndarray,
    tier_models: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Compute simplex-normalized tier probabilities respecting P(Starter)+P(Star) == prob_hit."""
    p_hit = np.clip(np.asarray(prob_hit, dtype=np.float64), 0.0, 1.0)
    n_rows = len(p_hit)
    if tier_models is not None:
        X_meta = _build_tier_meta_features(pred_wav, pred_p10, pred_p90, p_hit)
        bust_model = tier_models.get("bust_given_non_starter")
        star_model = tier_models.get("star_given_starter")
        if bust_model is not None:
            cond_bust = bust_model.predict_proba(X_meta)[:, 1]
        else:
            cond_bust = np.full(
                n_rows, float(tier_models.get("bust_conditional_prior", 0.60)), dtype=np.float64
            )
        if star_model is not None:
            cond_star = star_model.predict_proba(X_meta)[:, 1]
        else:
            cond_star = np.full(
                n_rows, float(tier_models.get("star_conditional_prior", 0.22)), dtype=np.float64
            )
    else:
        cond_bust = 1.0 / (
            1.0 + np.exp((np.asarray(pred_wav, dtype=np.float64) - BUST_THRESHOLD) / 0.65)
        )
        cond_star = 1.0 / (
            1.0 + np.exp((STAR_THRESHOLD - np.asarray(pred_wav, dtype=np.float64)) / 1.10)
        )

    cond_bust = np.clip(np.asarray(cond_bust, dtype=np.float64), 0.0, 1.0)
    cond_star = np.clip(np.asarray(cond_star, dtype=np.float64), 0.0, 1.0)

    p_non_starter = 1.0 - p_hit
    p_bust = p_non_starter * cond_bust
    p_backup = np.maximum(0.0, p_non_starter - p_bust)
    p_star = p_hit * cond_star
    p_starter = np.maximum(0.0, p_hit - p_star)

    prob_matrix = np.column_stack([p_bust, p_backup, p_starter, p_star])
    row_sums = np.maximum(prob_matrix.sum(axis=1, keepdims=True), 1e-12)
    prob_matrix /= row_sums
    tier_idx = np.argmax(prob_matrix, axis=1)
    most_likely = np.asarray([RISK_TIER_NAMES[int(i)] for i in tier_idx], dtype=object)

    return {
        "prob_bust": prob_matrix[:, 0],
        "prob_backup": prob_matrix[:, 1],
        "prob_solid_starter": prob_matrix[:, 2],
        "prob_star": prob_matrix[:, 3],
        "most_likely_tier": most_likely,
    }


def train_draft_model(
    draft_df: pd.DataFrame,
    residual_params: Mapping[str, Any] | None = None,
    min_train_seasons: int = 4,
    hit_threshold: float = QUALITY_STARTER_THRESHOLD,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    """Train, chronologically validate, calibrate, and package the DraftEdge artifact bundle."""
    params = dict(residual_params) if residual_params is not None else dict(DEFAULT_RESIDUAL_PARAMS)
    df_sorted = draft_df.sort_values(["season", "pick"]).reset_index(drop=True)
    X_all = prepare_draft_features(df_sorted)
    cat_categories = {col: list(X_all[col].cat.categories) for col in DRAFT_CATEGORICAL_FEATURES}
    y_all = df_sorted["target_wav_per_yr"].to_numpy(dtype=np.float64)

    cv = SeasonBasedSplit(min_train_seasons=min_train_seasons, val_seasons=1, time_col="season")
    n_rows = len(df_sorted)
    oof_base = np.full(n_rows, np.nan)
    oof_delta = np.full(n_rows, np.nan)
    oof_raw = np.full(n_rows, np.nan)
    oof_cal = np.full(n_rows, np.nan)
    oof_p10 = np.full(n_rows, np.nan)
    oof_p90 = np.full(n_rows, np.nan)
    oof_hit_raw = np.full(n_rows, np.nan)
    oof_hit_cal = np.full(n_rows, np.nan)

    # Strict chronological OOF pass; post-hoc calibrators fit exclusively on past OOF folds
    prior_oof_indices: list[int] = []
    for tr_idx, va_idx in cv.split(df_sorted):
        est_fold = _fit_stage_estimators(
            X_all.iloc[tr_idx],
            y_all[tr_idx],
            residual_params=params,
            hit_threshold=hit_threshold,
            seed=seed,
        )
        raw_va = _raw_stage_predict(est_fold, X_all.iloc[va_idx])

        reg_cal_fold: IsotonicRegression | None = None
        hit_cal_fold: LogisticRegression | None = None
        if len(prior_oof_indices) >= 500:
            p_idx = np.asarray(prior_oof_indices, dtype=np.int64)
            reg_cal_fold = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip").fit(
                oof_raw[p_idx], y_all[p_idx]
            )
            hit_cal_fold = LogisticRegression(C=1.0, max_iter=500).fit(
                logit(oof_hit_raw[p_idx])[:, None], (y_all[p_idx] >= hit_threshold).astype(np.int64)
            )

        cal_va = _apply_calibrators(raw_va, reg_cal_fold, hit_cal_fold)
        oof_base[va_idx] = cal_va["capital_baseline_wav_yr"]
        oof_delta[va_idx] = cal_va["draft_edge_delta"]
        oof_raw[va_idx] = raw_va["raw_pred"]
        oof_cal[va_idx] = cal_va["pred_wav_per_yr"]
        oof_p10[va_idx] = cal_va["pred_p10"]
        oof_p90[va_idx] = cal_va["pred_p90"]
        oof_hit_raw[va_idx] = raw_va["raw_hit_prob"]
        oof_hit_cal[va_idx] = cal_va["prob_quality_starter"]
        prior_oof_indices.extend(va_idx.tolist())

    oof_mask = ~np.isnan(oof_raw)
    y_oof = y_all[oof_mask]
    y_hit_oof = (y_oof >= hit_threshold).astype(np.int64)
    raw_clipped = np.clip(oof_raw[oof_mask], 0.0, None)
    cal_mask = oof_mask & ~np.isnan(oof_cal)

    rmse_raw = root_mean_squared_error(y_oof, oof_raw[oof_mask])
    rmse_clip = root_mean_squared_error(y_oof, raw_clipped)
    rmse_iso = root_mean_squared_error(y_all[cal_mask], oof_cal[cal_mask])
    use_isotonic_calibrator = rmse_iso <= rmse_clip

    # Fit final post-hoc calibrators on full OOF predictions (strictly out-of-sample relative to base fit)
    final_reg_cal = (
        IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip").fit(
            oof_raw[oof_mask], y_oof
        )
        if use_isotonic_calibrator
        else None
    )
    final_hit_cal = LogisticRegression(C=1.0, max_iter=500).fit(
        logit(oof_hit_raw[oof_mask])[:, None], y_hit_oof
    )

    final_estimators = _fit_stage_estimators(
        X_all, y_all, residual_params=params, hit_threshold=hit_threshold, seed=seed
    )

    pred_oof_final = oof_cal[oof_mask] if use_isotonic_calibrator else raw_clipped
    X_meta_oof = _build_tier_meta_features(
        pred_oof_final, oof_p10[oof_mask], oof_p90[oof_mask], oof_hit_cal[oof_mask]
    )
    oof_seasons = df_sorted.loc[oof_mask, "season"].to_numpy()
    unique_oof_seasons = np.sort(np.unique(oof_seasons))
    oof_tier_probs = np.full((len(y_oof), len(RISK_TIER_NAMES)), np.nan, dtype=np.float64)
    oof_most_likely = np.empty(len(y_oof), dtype=object)
    tier_cal_mask = np.zeros(len(y_oof), dtype=bool)

    for season_val in unique_oof_seasons:
        va_s = oof_seasons == season_val
        tr_s = oof_seasons < season_val
        if int(tr_s.sum()) >= 400:
            fold_tier_models = _fit_conditional_tier_models(X_meta_oof[tr_s], y_oof[tr_s])
            tier_cal_mask[va_s] = True
        else:
            fold_tier_models = None
        tier_out_s = _predict_tier_probabilities(
            pred_oof_final[va_s],
            oof_p10[oof_mask][va_s],
            oof_p90[oof_mask][va_s],
            oof_hit_cal[oof_mask][va_s],
            tier_models=fold_tier_models,
        )
        oof_tier_probs[va_s] = np.column_stack([tier_out_s[col] for col in RISK_TIER_PROB_COLS])
        oof_most_likely[va_s] = tier_out_s["most_likely_tier"]

    final_tier_models = _fit_conditional_tier_models(X_meta_oof, y_oof)
    tier_eval_idx = tier_cal_mask if tier_cal_mask.any() else np.ones(len(y_oof), dtype=bool)
    y_tier_eval = assign_risk_tier_indices(y_oof[tier_eval_idx])
    probs_tier_eval = np.clip(oof_tier_probs[tier_eval_idx], 1e-6, 1.0)
    probs_tier_eval /= probs_tier_eval.sum(axis=1, keepdims=True)

    oof_metrics: dict[str, float] = {
        "n_oof": int(oof_mask.sum()),
        "rmse_capital_baseline": root_mean_squared_error(y_oof, oof_base[oof_mask]),
        "mae_capital_baseline": mean_absolute_error(y_oof, oof_base[oof_mask]),
        "r2_capital_baseline": r2_score(y_oof, oof_base[oof_mask]),
        "rmse_raw": rmse_raw,
        "rmse": rmse_iso if use_isotonic_calibrator else rmse_clip,
        "mae": mean_absolute_error(y_oof, pred_oof_final),
        "r2": r2_score(y_oof, pred_oof_final),
        "p10_p90_coverage": float(
            np.mean((y_oof >= oof_p10[oof_mask]) & (y_oof <= oof_p90[oof_mask]))
        ),
        "starter_brier_raw": float(brier_score_loss(y_hit_oof, oof_hit_raw[oof_mask])),
        "starter_brier": float(brier_score_loss(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_log_loss": float(log_loss(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_roc_auc": float(roc_auc_score(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_ece": compute_binary_ece(y_hit_oof, oof_hit_cal[oof_mask]),
        "tier_multiclass_log_loss": float(
            log_loss(y_tier_eval, probs_tier_eval, labels=[0, 1, 2, 3])
        ),
        "tier_multiclass_brier": compute_multiclass_brier(y_tier_eval, probs_tier_eval),
        "bust_roc_auc": float(roc_auc_score((y_tier_eval == 0).astype(int), probs_tier_eval[:, 0])),
        "bust_ece": compute_binary_ece((y_tier_eval == 0).astype(int), probs_tier_eval[:, 0]),
        "star_roc_auc": float(roc_auc_score((y_tier_eval == 3).astype(int), probs_tier_eval[:, 3])),
        "star_ece": compute_binary_ece((y_tier_eval == 3).astype(int), probs_tier_eval[:, 3]),
    }

    oof_df = df_sorted.loc[
        oof_mask,
        [
            "season",
            "pick",
            "round",
            "pfr_player_name",
            "team",
            "position",
            "pos_group",
            "college",
            "age_at_draft",
            "has_combine_data",
            "w_av_clean",
            "eligible_seasons",
            "target_wav_per_yr",
        ],
    ].copy()
    oof_df["capital_baseline_wav_yr"] = oof_base[oof_mask]
    oof_df["draft_edge_delta"] = oof_delta[oof_mask]
    oof_df["pred_raw_wav_yr"] = oof_raw[oof_mask]
    oof_df["pred_wav_per_yr"] = pred_oof_final
    oof_df["pred_p10"] = oof_p10[oof_mask]
    oof_df["pred_p90"] = oof_p90[oof_mask]
    oof_df["prob_quality_starter"] = oof_hit_cal[oof_mask]
    for col_idx, col_name in enumerate(RISK_TIER_PROB_COLS):
        oof_df[col_name] = oof_tier_probs[:, col_idx]
    oof_df["most_likely_tier"] = oof_most_likely
    oof_df["residual_actual_minus_pred"] = oof_df["target_wav_per_yr"] - oof_df["pred_wav_per_yr"]
    oof_df["residual_vs_capital"] = oof_df["target_wav_per_yr"] - oof_df["capital_baseline_wav_yr"]

    artifact: dict[str, Any] = {
        **final_estimators,
        "reg_calibrator": final_reg_cal,
        "hit_calibrator": final_hit_cal,
        "tier_models": final_tier_models,
        "use_isotonic_calibrator": use_isotonic_calibrator,
        "feature_names": list(ALL_MODEL_FEATURES),
        "numeric_features": list(DRAFT_NUMERIC_FEATURES),
        "categorical_features": list(DRAFT_CATEGORICAL_FEATURES),
        "feature_ranges": dict(DRAFT_FEATURE_RANGES),
        "cat_categories": cat_categories,
        "residual_params": params,
        "hit_threshold": hit_threshold,
        "risk_tier_thresholds": {
            "bust_lt": BUST_THRESHOLD,
            "quality_starter_gte": hit_threshold,
            "star_gte": STAR_THRESHOLD,
        },
        "metadata": {
            "model_name": "nfl_draft_edge_residual_xgb",
            "model_version": "1.1.0",
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "seasons_trained": sorted(df_sorted["season"].unique().tolist()),
            "n_train_picks": int(len(df_sorted)),
            "calibration_mode": "isotonic_clipped"
            if use_isotonic_calibrator
            else "zero_clipped_plus_oof_platt_hit",
            "oof_metrics": oof_metrics,
        },
    }
    return artifact, oof_df, oof_metrics


def save_draft_artifact(artifact: Mapping[str, Any], model_path: str | Path | None = None) -> Path:
    """Persist trained DraftEdge artifact bundle and clear cached loaders."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(artifact), target)
    _load_cached_artifact.cache_clear()
    _load_cached_residual_explainer.cache_clear()
    return target


@lru_cache(maxsize=4)
def _load_cached_artifact(resolved_path: str) -> dict[str, Any]:
    """Load and validate a serialized DraftEdge artifact bundle from disk."""
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"DraftEdge model artifact not found at: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not set(REQUIRED_ARTIFACT_KEYS).issubset(artifact.keys()):
        missing = (
            sorted(set(REQUIRED_ARTIFACT_KEYS) - set(artifact.keys()))
            if isinstance(artifact, dict)
            else list(REQUIRED_ARTIFACT_KEYS)
        )
        raise ValueError(f"Invalid DraftEdge artifact structure at {path}; missing keys: {missing}")
    return artifact


@lru_cache(maxsize=4)
def _load_cached_residual_explainer(resolved_path: str) -> shap.TreeExplainer:
    """Construct and cache a SHAP TreeExplainer for the residual XGBoost model."""
    artifact = _load_cached_artifact(resolved_path)
    return shap.TreeExplainer(artifact["residual_model"])


def load_draft_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return the cached DraftEdge model bundle for the specified or default artifact path."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_cached_artifact(str(target.resolve()))


def _get_residual_explainer(model_path: str | Path | None = None) -> shap.TreeExplainer:
    """Return the cached SHAP TreeExplainer matching the specified or default artifact path."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_cached_residual_explainer(str(target.resolve()))


def get_draft_model_metadata(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return structured deployment metadata, thresholds, and OOF evaluation metrics from the artifact."""
    artifact = load_draft_artifact(model_path=model_path)
    metadata = dict(artifact.get("metadata", {}))
    return {
        **metadata,
        "feature_names": list(artifact.get("feature_names", ALL_MODEL_FEATURES)),
        "risk_tier_thresholds": dict(
            artifact.get(
                "risk_tier_thresholds",
                {
                    "bust_lt": BUST_THRESHOLD,
                    "quality_starter_gte": QUALITY_STARTER_THRESHOLD,
                    "star_gte": STAR_THRESHOLD,
                },
            )
        ),
        "has_tier_models": "tier_models" in artifact and artifact["tier_models"] is not None,
        "has_feature_ranges": "feature_ranges" in artifact
        and artifact["feature_ranges"] is not None,
    }


def predict_draft_value(
    prospects: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict cohort-adjusted w_av/yr, P10-P90 bands, Quality Starter odds, and risk tier probabilities."""
    artifact = load_draft_artifact(model_path=model_path)
    prepared = prepare_draft_features(
        prospects,
        cat_categories=artifact["cat_categories"],
        feature_ranges=artifact.get("feature_ranges"),
    )
    raw_out = _raw_stage_predict(artifact, prepared)
    cal_out = _apply_calibrators(
        raw_out, artifact.get("reg_calibrator"), artifact.get("hit_calibrator")
    )
    tier_out = _predict_tier_probabilities(
        cal_out["pred_wav_per_yr"],
        cal_out["pred_p10"],
        cal_out["pred_p90"],
        cal_out["prob_quality_starter"],
        tier_models=artifact.get("tier_models"),
    )
    return pd.DataFrame({**cal_out, **tier_out}, index=prepared.index)


def compute_draft_shap_matrix(
    prospects: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> shap.Explanation:
    """Compute residual TreeSHAP explanations across one or more validated draft prospects."""
    artifact = load_draft_artifact(model_path=model_path)
    prepared = prepare_draft_features(
        prospects,
        cat_categories=artifact["cat_categories"],
        feature_ranges=artifact.get("feature_ranges"),
    )
    explainer = _get_residual_explainer(model_path=model_path)
    return explainer(prepared)


def _format_feature_value(row: pd.Series, feature_name: str) -> float | str:
    """Convert a prepared feature value into a JSON-serializable Python scalar."""
    if feature_name in DRAFT_NUMERIC_FEATURES:
        return float(row[feature_name])
    return str(row[feature_name])


def _extract_single_prospect_shap(
    artifact: Mapping[str, Any],
    prepared_single: pd.DataFrame,
    raw_out: Mapping[str, np.ndarray],
    cal_out: Mapping[str, np.ndarray],
    model_path: str | Path | None,
    top_k: int,
) -> dict[str, Any]:
    """Compute ranked JSON-safe SHAP drivers and the raw SHAP Explanation for one prepared prospect."""
    explainer = _get_residual_explainer(model_path=model_path)
    shap_single = explainer(prepared_single)[0]

    base_value = float(np.asarray(shap_single.base_values, dtype=np.float64).item())
    shap_values = np.asarray(shap_single.values, dtype=np.float64)
    if not np.isfinite(base_value) or not np.isfinite(shap_values).all():
        raise ValueError("SHAP attribution produced non-finite values.")

    feature_names = list(artifact.get("feature_names", ALL_MODEL_FEATURES))
    row = prepared_single.iloc[0]
    drivers: list[dict[str, float | str]] = [
        {
            "feature": col,
            "feature_value": _format_feature_value(row, col),
            "shap_value": float(phi),
        }
        for col, phi in zip(feature_names, shap_values, strict=True)
    ]

    top_positive = [
        item
        for item in sorted(drivers, key=lambda d: float(d["shap_value"]), reverse=True)
        if float(item["shap_value"]) > 0.0
    ][:top_k]
    top_negative = [
        item
        for item in sorted(drivers, key=lambda d: float(d["shap_value"]))
        if float(item["shap_value"]) < 0.0
    ][:top_k]

    delta_pred = float(cal_out["draft_edge_delta"][0])
    shap_sum = float(shap_values.sum())
    return {
        "capital_baseline_wav_yr": float(cal_out["capital_baseline_wav_yr"][0]),
        "draft_edge_delta": delta_pred,
        "raw_pred_wav_yr": float(raw_out["raw_pred"][0]),
        "pred_wav_per_yr": float(cal_out["pred_wav_per_yr"][0]),
        "shap_base_value": base_value,
        "shap_sum": shap_sum,
        "residual_reconstruction_error": float(abs((base_value + shap_sum) - delta_pred)),
        "top_positive_drivers": top_positive,
        "top_negative_drivers": top_negative,
        "shap_explanation": shap_single,
    }


def explain_prospect(
    prospect: pd.DataFrame | Mapping[str, Any],
    model_path: str | Path | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Decompose a single prospect's DraftEdge residual prediction into additive TreeSHAP drivers."""
    if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError("top_k must be a positive integer >= 1.")
    top_k_int = int(top_k)

    artifact = load_draft_artifact(model_path=model_path)
    prepared = prepare_draft_features(
        prospect,
        cat_categories=artifact["cat_categories"],
        feature_ranges=artifact.get("feature_ranges"),
    )
    if len(prepared) != 1:
        raise ValueError(
            f"explain_prospect requires exactly 1 prospect row; received {len(prepared)}."
        )

    raw_out = _raw_stage_predict(artifact, prepared)
    cal_out = _apply_calibrators(
        raw_out, artifact.get("reg_calibrator"), artifact.get("hit_calibrator")
    )
    return _extract_single_prospect_shap(
        artifact, prepared, raw_out, cal_out, model_path, top_k_int
    )


def classify_scouting_archetype(
    prob_bust: float,
    prob_quality_starter: float,
    prob_star: float,
    interval_width: float,
) -> str:
    """Assign an actionable NFL front-office risk archetype from calibrated probabilities and spread."""
    if prob_star >= 0.30 and prob_bust < 0.15:
        return "Franchise Cornerstone"
    if interval_width >= 4.5 and prob_star >= 0.12 and prob_bust >= 0.15:
        return "Boom-or-Bust Upside"
    if prob_quality_starter >= 0.45 and prob_bust < 0.25:
        return "High-Floor Starter"
    if prob_bust >= 0.55:
        return "High Bust Risk"
    if prob_quality_starter >= 0.28:
        return "Solid Value / Rotation"
    return "Developmental Depth"


def predict_draft_profile(
    prospect: pd.DataFrame | Mapping[str, Any],
    model_path: str | Path | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return a JSON-serializable prospect scouting profile combining projection, risk tiers, and SHAP drivers."""
    if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError("top_k must be a positive integer >= 1.")
    top_k_int = int(top_k)

    artifact = load_draft_artifact(model_path=model_path)
    prepared = prepare_draft_features(
        prospect,
        cat_categories=artifact["cat_categories"],
        feature_ranges=artifact.get("feature_ranges"),
    )
    if len(prepared) != 1:
        raise ValueError(
            f"predict_draft_profile requires exactly 1 prospect row; received {len(prepared)}."
        )

    raw_out = _raw_stage_predict(artifact, prepared)
    cal_out = _apply_calibrators(
        raw_out, artifact.get("reg_calibrator"), artifact.get("hit_calibrator")
    )
    tier_out = _predict_tier_probabilities(
        cal_out["pred_wav_per_yr"],
        cal_out["pred_p10"],
        cal_out["pred_p90"],
        cal_out["prob_quality_starter"],
        tier_models=artifact.get("tier_models"),
    )
    shap_out = _extract_single_prospect_shap(
        artifact, prepared, raw_out, cal_out, model_path, top_k_int
    )

    pred_p10 = float(cal_out["pred_p10"][0])
    pred_p90 = float(cal_out["pred_p90"][0])
    interval_width = float(max(0.0, pred_p90 - pred_p10))
    prob_bust = float(tier_out["prob_bust"][0])
    prob_backup = float(tier_out["prob_backup"][0])
    prob_starter = float(tier_out["prob_solid_starter"][0])
    prob_star = float(tier_out["prob_star"][0])
    prob_hit = float(cal_out["prob_quality_starter"][0])

    meta = artifact.get("metadata", {})
    return {
        "projection": {
            "capital_baseline_wav_yr": shap_out["capital_baseline_wav_yr"],
            "draft_edge_delta": shap_out["draft_edge_delta"],
            "raw_pred_wav_yr": shap_out["raw_pred_wav_yr"],
            "pred_wav_per_yr": shap_out["pred_wav_per_yr"],
            "pred_p10": pred_p10,
            "pred_p90": pred_p90,
            "interval_width": interval_width,
        },
        "risk_assessment": {
            "prob_quality_starter": prob_hit,
            "most_likely_tier": str(tier_out["most_likely_tier"][0]),
            "scouting_archetype": classify_scouting_archetype(
                prob_bust=prob_bust,
                prob_quality_starter=prob_hit,
                prob_star=prob_star,
                interval_width=interval_width,
            ),
            "tier_probabilities": {
                "bust": prob_bust,
                "backup": prob_backup,
                "solid_starter": prob_starter,
                "star": prob_star,
            },
        },
        "explanation": {
            "shap_base_value": shap_out["shap_base_value"],
            "shap_sum": shap_out["shap_sum"],
            "residual_reconstruction_error": shap_out["residual_reconstruction_error"],
            "top_positive_drivers": shap_out["top_positive_drivers"],
            "top_negative_drivers": shap_out["top_negative_drivers"],
        },
        "metadata": {
            "model_name": str(meta.get("model_name", "nfl_draft_edge_residual_xgb")),
            "model_version": str(meta.get("model_version", "1.1.0")),
            "calibration_mode": str(meta.get("calibration_mode", "unknown")),
            "risk_tier_thresholds": dict(
                artifact.get(
                    "risk_tier_thresholds",
                    {
                        "bust_lt": BUST_THRESHOLD,
                        "quality_starter_gte": QUALITY_STARTER_THRESHOLD,
                        "star_gte": STAR_THRESHOLD,
                    },
                )
            ),
        },
    }
