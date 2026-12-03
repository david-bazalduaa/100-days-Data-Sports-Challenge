"""Production training, calibration, and inference module for NFL DraftEdge (w_av/yr)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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
import xgboost as xgb

from src.validation.temporal_cv import SeasonBasedSplit

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "nfl" / "draft_model.joblib"
)
TEAM_NORMALIZATION_MAP: dict[str, str] = {"STL": "LAR", "SDG": "LAC", "OAK": "LVR"}
CAPITAL_FEATURES: tuple[str, ...] = ("log_pick", "draft_value_curve")
QUALITY_STARTER_THRESHOLD: float = 3.0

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
) -> pd.DataFrame:
    """Validate and format Draft features without target leakage."""
    df = _coerce_prospects_to_dataframe(prospects)
    if df.empty:
        raise ValueError("Input prospects container is empty; at least one prospect is required.")

    if "pick" not in df.columns:
        raise ValueError("Missing required 'pick' column for draft capital baseline.")

    pick_vals = pd.to_numeric(df["pick"], errors="coerce")
    if not np.isfinite(pick_vals.to_numpy(dtype=float)).all() or (pick_vals < 1).any():
        raise ValueError("Feature 'pick' must contain finite integer values >= 1.")

    if "log_pick" not in df.columns:
        df["log_pick"] = np.log(pick_vals)
    if "draft_value_curve" not in df.columns:
        df["draft_value_curve"] = pick_vals ** (-0.40)

    if "team_norm" not in df.columns:
        raw_team = df["team"] if "team" in df.columns else pd.Series("UNKNOWN", index=df.index)
        df["team_norm"] = raw_team.fillna("UNKNOWN").astype(str).replace(TEAM_NORMALIZATION_MAP)
    else:
        df["team_norm"] = df["team_norm"].fillna("UNKNOWN").astype(str).replace(TEAM_NORMALIZATION_MAP)

    missing_cols = [col for col in ALL_MODEL_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required draft model feature columns: {missing_cols}")

    prepared = df[list(ALL_MODEL_FEATURES)].copy()
    for col in DRAFT_NUMERIC_FEATURES:
        values = pd.to_numeric(prepared[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Numeric feature '{col}' contains NaN or non-finite values.")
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


def _build_xgb_regressor(params: Mapping[str, Any], objective: str = "reg:squarederror", quantile_alpha: float | None = None, seed: int = 42) -> xgb.XGBRegressor:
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
    raw_hit_prob = np.clip(estimators["hit_model"].predict_proba(X_df)[:, 1].astype(np.float64), 1e-6, 1.0 - 1e-6)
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
    pt, pp = calibration_curve(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6), n_bins=n_bins, strategy="quantile")
    return float(np.mean(np.abs(pt - pp)))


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
            X_all.iloc[tr_idx], y_all[tr_idx], residual_params=params, hit_threshold=hit_threshold, seed=seed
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
        IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip").fit(oof_raw[oof_mask], y_oof)
        if use_isotonic_calibrator
        else None
    )
    final_hit_cal = LogisticRegression(C=1.0, max_iter=500).fit(
        logit(oof_hit_raw[oof_mask])[:, None], y_hit_oof
    )

    final_estimators = _fit_stage_estimators(
        X_all, y_all, residual_params=params, hit_threshold=hit_threshold, seed=seed
    )

    oof_metrics: dict[str, float] = {
        "n_oof": int(oof_mask.sum()),
        "rmse_capital_baseline": root_mean_squared_error(y_oof, oof_base[oof_mask]),
        "mae_capital_baseline": mean_absolute_error(y_oof, oof_base[oof_mask]),
        "r2_capital_baseline": r2_score(y_oof, oof_base[oof_mask]),
        "rmse_raw": rmse_raw,
        "rmse": rmse_iso if use_isotonic_calibrator else rmse_clip,
        "mae": mean_absolute_error(y_oof, oof_cal[oof_mask] if use_isotonic_calibrator else raw_clipped),
        "r2": r2_score(y_oof, oof_cal[oof_mask] if use_isotonic_calibrator else raw_clipped),
        "p10_p90_coverage": float(np.mean((y_oof >= oof_p10[oof_mask]) & (y_oof <= oof_p90[oof_mask]))),
        "starter_brier_raw": float(brier_score_loss(y_hit_oof, oof_hit_raw[oof_mask])),
        "starter_brier": float(brier_score_loss(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_log_loss": float(log_loss(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_roc_auc": float(roc_auc_score(y_hit_oof, oof_hit_cal[oof_mask])),
        "starter_ece": compute_binary_ece(y_hit_oof, oof_hit_cal[oof_mask]),
    }

    oof_df = df_sorted.loc[
        oof_mask,
        ["season", "pick", "round", "pfr_player_name", "team", "position", "pos_group", "college", "age_at_draft", "has_combine_data", "w_av_clean", "eligible_seasons", "target_wav_per_yr"],
    ].copy()
    oof_df["capital_baseline_wav_yr"] = oof_base[oof_mask]
    oof_df["draft_edge_delta"] = oof_delta[oof_mask]
    oof_df["pred_raw_wav_yr"] = oof_raw[oof_mask]
    oof_df["pred_wav_per_yr"] = oof_cal[oof_mask] if use_isotonic_calibrator else raw_clipped
    oof_df["pred_p10"] = oof_p10[oof_mask]
    oof_df["pred_p90"] = oof_p90[oof_mask]
    oof_df["prob_quality_starter"] = oof_hit_cal[oof_mask]
    oof_df["residual_actual_minus_pred"] = oof_df["target_wav_per_yr"] - oof_df["pred_wav_per_yr"]
    oof_df["residual_vs_capital"] = oof_df["target_wav_per_yr"] - oof_df["capital_baseline_wav_yr"]

    artifact: dict[str, Any] = {
        **final_estimators,
        "reg_calibrator": final_reg_cal,
        "hit_calibrator": final_hit_cal,
        "use_isotonic_calibrator": use_isotonic_calibrator,
        "feature_names": list(ALL_MODEL_FEATURES),
        "numeric_features": list(DRAFT_NUMERIC_FEATURES),
        "categorical_features": list(DRAFT_CATEGORICAL_FEATURES),
        "cat_categories": cat_categories,
        "residual_params": params,
        "hit_threshold": hit_threshold,
        "metadata": {
            "model_name": "nfl_draft_edge_residual_xgb",
            "model_version": "1.0.0",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "seasons_trained": sorted(df_sorted["season"].unique().tolist()),
            "n_train_picks": int(len(df_sorted)),
            "calibration_mode": "isotonic_clipped" if use_isotonic_calibrator else "zero_clipped_plus_oof_platt_hit",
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
    return target


@lru_cache(maxsize=4)
def _load_cached_artifact(resolved_path: str) -> dict[str, Any]:
    """Load and validate a serialized DraftEdge artifact bundle from disk."""
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"DraftEdge model artifact not found at: {path}")
    artifact = joblib.load(path)
    required = {"capital_model", "residual_model", "q10_model", "q90_model", "hit_model", "cat_categories"}
    if not isinstance(artifact, dict) or not required.issubset(artifact.keys()):
        raise ValueError(f"Invalid DraftEdge artifact structure at: {path}")
    return artifact


def load_draft_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return the cached DraftEdge model bundle for the specified or default artifact path."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_cached_artifact(str(target.resolve()))


def predict_draft_value(
    prospects: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict cohort-adjusted w_av/yr, DraftEdge delta, P10-P90 bands, and Quality Starter probability."""
    artifact = load_draft_artifact(model_path=model_path)
    prepared = prepare_draft_features(prospects, cat_categories=artifact["cat_categories"])
    raw_out = _raw_stage_predict(artifact, prepared)
    cal_out = _apply_calibrators(raw_out, artifact.get("reg_calibrator"), artifact.get("hit_calibrator"))
    return pd.DataFrame(cal_out, index=prepared.index)
