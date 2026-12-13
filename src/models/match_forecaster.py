"""Out-of-Time Temporal Stacking & Match Forecaster (1/X/2 Football Outcomes).

This module provides leak-free probabilistic evaluation metrics and temporal
out-of-fold (OOF) Level-0 prediction generators combining four diverse model
families:
- Dynamic pre-match Elo probabilities (``elo``)
- Bivariate Poisson Monte Carlo simulation priors (``montecarlo``)
- Regularized Multinomial Logistic Regression (``logistic``)
- Regularized Gradient-Boosted Trees via LightGBM (``lightgbm``)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.simulator import MatchSimulator
from src.validation.temporal_cv import ExpandingWindowSplit

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "football" / "match_forecaster.joblib"
)
OUTCOME_CLASSES: tuple[int, int, int] = (0, 1, 2)
OUTCOME_LABELS: tuple[str, str, str] = ("1", "X", "2")
BASE_MODEL_NAMES: tuple[str, ...] = ("elo", "montecarlo", "logistic", "lightgbm")

DEFAULT_FEATURE_COLS: tuple[str, ...] = (
    "elo_diff_pre",
    "home_elo_pre",
    "away_elo_pre",
    "is_knockout",
    "home_rolling_xg_for",
    "home_rolling_xg_against",
    "away_rolling_xg_for",
    "away_rolling_xg_against",
    "xg_diff",
    "xg_against_diff",
    "net_xg_diff",
    "ppda_diff",
    "field_tilt_diff",
    "home_is_back3",
    "away_is_back3",
    "back3_diff",
    "same_formation",
)


def validate_probability_matrix(
    y_prob: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Validate and row-normalize a 3-class (1/X/2) probability matrix.

    Parameters
    ----------
    y_prob : np.ndarray
        Predicted probability array of shape ``(n_samples, 3)`` ordered as
        ``[P(Home), P(Draw), P(Away)]``.
    eps : float, default=1e-12
        Numerical stability floor applied before renormalization.

    Returns
    -------
    np.ndarray
        Strictly finite, non-negative, row-normalized float64 array of shape
        ``(n_samples, 3)``.
    """
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected probability matrix of shape (n, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability matrix contains NaN or infinite values.")
    if np.any(arr < -1e-9):
        raise ValueError("Probability matrix contains negative entries.")

    clipped = np.clip(arr, eps, 1.0)
    row_sums = clipped.sum(axis=1, keepdims=True)
    return clipped / row_sums


def ranked_probability_score(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute mean Ranked Probability Score (RPS) for ordered 1/X/2 outcomes.

    Outcomes follow the natural football ordering ``0 (Home) < 1 (Draw) < 2 (Away)``.
    Lower RPS indicates both sharper and ordinally closer probability mass.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Integer class labels in ``{0, 1, 2}``.
    y_prob : np.ndarray of shape (n_samples, 3)
        Predicted 1/X/2 probabilities.

    Returns
    -------
    float
        Mean RPS across all matches (bounded in ``[0.0, 1.0]``).
    """
    y = np.asarray(y_true, dtype=np.int64)
    probs = validate_probability_matrix(y_prob)
    if len(y) != len(probs):
        raise ValueError("y_true and y_prob must have the same number of samples.")

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0

    cdf_pred = np.cumsum(probs, axis=1)[:, :-1]
    cdf_true = np.cumsum(one_hot, axis=1)[:, :-1]
    per_match_rps = 0.5 * np.sum((cdf_pred - cdf_true) ** 2, axis=1)
    return float(np.mean(per_match_rps))


def per_match_rps(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
) -> np.ndarray:
    """Compute match-level Ranked Probability Score vector."""
    y = np.asarray(y_true, dtype=np.int64)
    probs = validate_probability_matrix(y_prob)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    cdf_pred = np.cumsum(probs, axis=1)[:, :-1]
    cdf_true = np.cumsum(one_hot, axis=1)[:, :-1]
    return 0.5 * np.sum((cdf_pred - cdf_true) ** 2, axis=1)


def multiclass_brier_score(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute mean multi-class Brier Score across 1/X/2 outcomes."""
    y = np.asarray(y_true, dtype=np.int64)
    probs = validate_probability_matrix(y_prob)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_1x2_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
) -> dict[str, float | int | str]:
    """Compute standardized proper scoring rules for 1/X/2 match predictions."""
    y = np.asarray(y_true, dtype=np.int64)
    probs = validate_probability_matrix(y_prob)
    y_pred = np.argmax(probs, axis=1)

    return {
        "model": model_name,
        "n_matches": int(len(y)),
        "rps": ranked_probability_score(y, probs),
        "log_loss": float(log_loss(y, probs, labels=list(OUTCOME_CLASSES))),
        "brier": multiclass_brier_score(y, probs),
        "accuracy": float(accuracy_score(y, y_pred)),
    }


def load_match_stacking_dataset(
    features_path: str | Path,
    elo_path: str | Path,
) -> pd.DataFrame:
    """Load and causally join match features with pre-match Elo ratings.

    Parameters
    ----------
    features_path : str or Path
        Path to ``match_result_features.parquet``.
    elo_path : str or Path
        Path to ``elo_ratings_prematch.parquet``.

    Returns
    -------
    pd.DataFrame
        Chronologically sorted match DataFrame with pre-match Elo ratings and
        pre-match Elo 1/X/2 probabilities joined strictly on ``match_id``.
    """
    features_df = pd.read_parquet(features_path)
    elo_df = pd.read_parquet(elo_path)

    elo_cols = [
        "match_id",
        "home_elo_pre",
        "away_elo_pre",
        "elo_diff_pre",
        "is_neutral",
        "elo_prob_1",
        "elo_prob_x",
        "elo_prob_2",
    ]
    missing_elo = [c for c in elo_cols if c not in elo_df.columns]
    if missing_elo:
        raise KeyError(f"Missing required columns in Elo parquet: {missing_elo}")

    merged = features_df.merge(elo_df[elo_cols], on="match_id", how="left", validate="one_to_one")
    if merged["elo_diff_pre"].isna().any():
        n_missing = int(merged["elo_diff_pre"].isna().sum())
        raise ValueError(f"Causal Elo join failed for {n_missing} matches.")

    merged = merged.sort_values(["match_week", "kickoff_ts", "match_id"]).reset_index(drop=True)
    return merged


def compute_monte_carlo_priors(
    df: pd.DataFrame,
    n_simulations: int = 20_000,
    elo_weight: float = 0.65,
    lambda_shared: float = 0.20,
    base_goals_per_team: float = 1.30,
    elo_beta: float = 0.90,
    elo_scale: float = 400.0,
    random_state: int = 42,
) -> np.ndarray:
    """Generate causal 1/X/2 priors via Bivariate Poisson Monte Carlo simulation.

    Uses Elo-implied goal expectations blended with pre-match rolling xG attack
    and defense rates whenever prior tournament history is available; for opening
    matches without rolling xG history, falls back purely to Elo goal rates.
    """
    simulator = MatchSimulator(n_simulations=n_simulations, seed=random_state)

    elo_diff = df["elo_diff_pre"].to_numpy(dtype=np.float64)
    mu_h_elo, mu_a_elo = simulator.elo_to_goal_rates(
        elo_diff=elo_diff,
        base_goals_per_team=base_goals_per_team,
        elo_beta=elo_beta,
        elo_scale=elo_scale,
    )

    has_xg = (
        df["home_rolling_xg_for"].notna()
        & df["away_rolling_xg_against"].notna()
        & df["away_rolling_xg_for"].notna()
        & df["home_rolling_xg_against"].notna()
    ).to_numpy()

    mu_h_xg = np.where(
        has_xg,
        np.clip(
            0.5
            * (
                df["home_rolling_xg_for"].fillna(base_goals_per_team).to_numpy(dtype=np.float64)
                + df["away_rolling_xg_against"]
                .fillna(base_goals_per_team)
                .to_numpy(dtype=np.float64)
            ),
            0.25,
            3.50,
        ),
        mu_h_elo,
    )
    mu_a_xg = np.where(
        has_xg,
        np.clip(
            0.5
            * (
                df["away_rolling_xg_for"].fillna(base_goals_per_team).to_numpy(dtype=np.float64)
                + df["home_rolling_xg_against"]
                .fillna(base_goals_per_team)
                .to_numpy(dtype=np.float64)
            ),
            0.25,
            3.50,
        ),
        mu_a_elo,
    )

    sim_df = simulator.simulate_hybrid_batch(
        elo_diff=elo_diff,
        mu_home_xg=mu_h_xg,
        mu_away_xg=mu_a_xg,
        elo_weight=elo_weight,
        lambda_shared=lambda_shared,
        base_goals_per_team=base_goals_per_team,
        elo_beta=elo_beta,
        elo_scale=elo_scale,
    )
    probs = sim_df[["prob_home", "prob_draw", "prob_away"]].to_numpy(dtype=np.float64)
    return validate_probability_matrix(probs)


def build_logistic_pipeline(
    C: float = 0.20,
    random_state: int = 42,
) -> Pipeline:
    """Build a leak-free fold-internal Multinomial Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_lightgbm_pipeline(
    random_state: int = 42,
) -> Pipeline:
    """Build a strongly regularized shallow LightGBM pipeline for small-sample football folds."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "clf",
                lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=3,
                    n_estimators=45,
                    learning_rate=0.04,
                    max_depth=2,
                    num_leaves=4,
                    min_child_samples=6,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.80,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=random_state,
                    verbose=-1,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _align_class_probabilities(
    raw_probs: np.ndarray,
    model_classes: np.ndarray,
) -> np.ndarray:
    """Map predicted class probabilities onto canonical ``[0, 1, 2]`` columns."""
    aligned = np.full((raw_probs.shape[0], 3), 1e-6, dtype=np.float64)
    for col_idx, cls_id in enumerate(model_classes):
        aligned[:, int(cls_id)] = raw_probs[:, col_idx]
    return validate_probability_matrix(aligned)


def generate_temporal_oof_predictions(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = DEFAULT_FEATURE_COLS,
    time_col: str = "match_week",
    target_col: str = "target",
    min_train_size: int = 1,
    val_size: int = 1,
    step_size: int = 1,
    logistic_c: float = 0.20,
    mc_simulations: int = 20_000,
    mc_elo_weight: float = 0.65,
    mc_lambda_shared: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate strictly causal temporal OOF predictions for all four Level-0 models.

    Parameters
    ----------
    df : pd.DataFrame
        Chronologically sorted match dataset returned by ``load_match_stacking_dataset``.
    feature_cols : sequence of str, default=DEFAULT_FEATURE_COLS
        Pre-match tabular feature columns supplied to Logistic Regression and LightGBM.
    time_col : str, default="match_week"
        Ordered temporal round column for ``ExpandingWindowSplit``.
    target_col : str, default="target"
        Encoded 1/X/2 outcome column (``0=Home``, ``1=Draw``, ``2=Away``).
    min_train_size : int, default=1
        Number of initial rounds reserved before generating the first OOF validation fold.
    val_size : int, default=1
        Number of future rounds evaluated per expanding fold.
    step_size : int, default=1
        Step increment between consecutive folds.
    logistic_c : float, default=0.20
        Inverse L2 regularization strength for Logistic Regression.
    mc_simulations : int, default=20000
        Number of Monte Carlo trajectories per fixture.
    mc_elo_weight : float, default=0.65
        Weight placed on Elo-implied goal rates vs. rolling xG in hybrid simulation.
    mc_lambda_shared : float, default=0.20
        Bivariate Poisson shared covariance parameter.
    random_state : int, default=42
        Random seed for deterministic simulations and tree subsampling.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - ``oof_df``: Match-level OOF table containing metadata, ``target``, and
          ``p_{model}_{1,x,2}`` columns for ``elo``, ``montecarlo``, ``logistic``,
          and ``lightgbm``.
        - ``fold_summary_df``: Per-fold temporal audit table confirming train/val
          boundaries and zero leakage.
    """
    data = df.sort_values([time_col, "kickoff_ts", "match_id"]).reset_index(drop=True)
    missing_features = [c for c in feature_cols if c not in data.columns]
    if missing_features:
        raise KeyError(f"Missing feature columns in dataset: {missing_features}")

    elo_probs_all = validate_probability_matrix(
        data[["elo_prob_1", "elo_prob_x", "elo_prob_2"]].to_numpy(dtype=np.float64)
    )
    mc_probs_all = compute_monte_carlo_priors(
        data,
        n_simulations=mc_simulations,
        elo_weight=mc_elo_weight,
        lambda_shared=mc_lambda_shared,
        random_state=random_state,
    )

    splitter = ExpandingWindowSplit(
        min_train_size=min_train_size,
        val_size=val_size,
        step_size=step_size,
        gap=0,
        time_col=time_col,
    )

    X_all = data[list(feature_cols)]
    y_all = data[target_col].to_numpy(dtype=np.int64)

    oof_frames: list[pd.DataFrame] = []
    fold_records: list[dict[str, object]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(data), start=1):
        X_train = X_all.iloc[train_idx]
        y_train = y_all[train_idx]
        X_val = X_all.iloc[val_idx]

        train_weeks = sorted(data.iloc[train_idx][time_col].unique().tolist())
        val_weeks = sorted(data.iloc[val_idx][time_col].unique().tolist())
        if max(train_weeks) >= min(val_weeks):
            raise RuntimeError(
                f"Temporal leakage detected in fold {fold_idx}: "
                f"train_weeks={train_weeks}, val_weeks={val_weeks}."
            )

        log_pipe = build_logistic_pipeline(C=logistic_c, random_state=random_state)
        log_pipe.fit(X_train, y_train)
        log_probs = _align_class_probabilities(
            log_pipe.predict_proba(X_val),
            log_pipe.named_steps["clf"].classes_,
        )

        lgbm_pipe = build_lightgbm_pipeline(random_state=random_state)
        lgbm_pipe.fit(X_train, y_train)
        lgbm_probs = _align_class_probabilities(
            lgbm_pipe.predict_proba(X_val),
            lgbm_pipe.named_steps["clf"].classes_,
        )

        elo_probs_val = elo_probs_all[val_idx]
        mc_probs_val = mc_probs_all[val_idx]

        fold_df = data.iloc[val_idx][
            [
                "match_id",
                "match_date",
                "kickoff_ts",
                "match_week",
                "competition_stage",
                "is_knockout",
                "home_team",
                "away_team",
                "home_score",
                "away_score",
                "result_1x2",
                "target",
            ]
        ].copy()
        fold_df["oof_fold"] = fold_idx

        for model_name, probs in (
            ("elo", elo_probs_val),
            ("montecarlo", mc_probs_val),
            ("logistic", log_probs),
            ("lightgbm", lgbm_probs),
        ):
            fold_df[f"p_{model_name}_1"] = probs[:, 0]
            fold_df[f"p_{model_name}_x"] = probs[:, 1]
            fold_df[f"p_{model_name}_2"] = probs[:, 2]

        oof_frames.append(fold_df)
        fold_records.append(
            {
                "oof_fold": fold_idx,
                "train_weeks": f"{min(train_weeks)}..{max(train_weeks)}",
                "val_weeks": ",".join(str(w) for w in val_weeks),
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "elo_rps": ranked_probability_score(y_all[val_idx], elo_probs_val),
                "mc_rps": ranked_probability_score(y_all[val_idx], mc_probs_val),
                "logistic_rps": ranked_probability_score(y_all[val_idx], log_probs),
                "lightgbm_rps": ranked_probability_score(y_all[val_idx], lgbm_probs),
            }
        )

    oof_df = pd.concat(oof_frames, ignore_index=True)
    fold_summary_df = pd.DataFrame(fold_records)
    return oof_df, fold_summary_df


def extract_base_prob_dict(
    oof_df: pd.DataFrame,
    model_names: Sequence[str] = BASE_MODEL_NAMES,
) -> dict[str, np.ndarray]:
    """Extract canonical ``(n, 3)`` probability matrices keyed by base model name."""
    return {
        model_name: validate_probability_matrix(
            oof_df[[f"p_{model_name}_1", f"p_{model_name}_x", f"p_{model_name}_2"]].to_numpy(
                dtype=np.float64
            )
        )
        for model_name in model_names
    }


class SimplexMetaLearner:
    """Constrained convex simplex blender minimizing RPS or Log-Loss with L2 shrinkage.

    Learns non-negative weights summing to 1 across Level-0 base models:
    ``P_ens = sum_m w_m * P_m`` subject to ``w_m >= 0`` and ``sum(w_m) = 1``,
    regularized toward an equal-weight uniform prior to prevent small-sample
    weight collapse.
    """

    def __init__(
        self,
        model_names: Sequence[str] = BASE_MODEL_NAMES,
        loss: Literal["rps", "log_loss"] = "rps",
        l2_prior_penalty: float = 0.02,
    ) -> None:
        """Initialize simplex blender configuration and validate hyperparameters."""
        if loss not in ("rps", "log_loss"):
            raise ValueError(f"Unsupported simplex loss '{loss}'. Choose 'rps' or 'log_loss'.")
        if l2_prior_penalty < 0.0:
            raise ValueError(f"l2_prior_penalty must be non-negative, got {l2_prior_penalty}.")

        self.model_names = tuple(model_names)
        self.loss = loss
        self.l2_prior_penalty = float(l2_prior_penalty)
        self.weights_: dict[str, float] | None = None
        self._weight_vec: np.ndarray | None = None

    def fit(
        self,
        prob_dict: dict[str, np.ndarray],
        y_true: Sequence[int] | np.ndarray,
    ) -> SimplexMetaLearner:
        """Optimize simplex weights on strictly out-of-fold Level-0 predictions."""
        y = np.asarray(y_true, dtype=np.int64)
        prob_stack = np.stack(
            [validate_probability_matrix(prob_dict[m]) for m in self.model_names],
            axis=0,
        )  # shape: (n_models, n_samples, 3)
        n_models = len(self.model_names)
        uniform_prior = np.full(n_models, 1.0 / n_models, dtype=np.float64)

        def objective(weights: np.ndarray) -> float:
            """Evaluate penalized RPS or Log-Loss for candidate simplex weights."""
            blended = np.tensordot(weights, prob_stack, axes=(0, 0))
            if self.loss == "rps":
                score = ranked_probability_score(y, blended)
            else:
                score = float(
                    log_loss(y, validate_probability_matrix(blended), labels=list(OUTCOME_CLASSES))
                )
            reg = self.l2_prior_penalty * float(np.sum((weights - uniform_prior) ** 2))
            return score + reg

        result = minimize(
            objective,
            x0=uniform_prior,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"ftol": 1e-10, "maxiter": 500},
        )
        raw_w = np.clip(result.x, 0.0, 1.0)
        norm_w = raw_w / np.sum(raw_w)
        self._weight_vec = norm_w
        self.weights_ = {m: float(w) for m, w in zip(self.model_names, norm_w, strict=True)}
        return self

    def predict_proba(self, prob_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Compute convex-blended 1/X/2 probabilities from base model outputs."""
        if self._weight_vec is None:
            raise RuntimeError("SimplexMetaLearner must be fitted before calling predict_proba.")
        prob_stack = np.stack(
            [validate_probability_matrix(prob_dict[m]) for m in self.model_names],
            axis=0,
        )
        blended = np.tensordot(self._weight_vec, prob_stack, axes=(0, 0))
        return validate_probability_matrix(blended)


class LogitStackMetaLearner:
    """Regularized multinomial Logistic Regression meta-learner over log-probabilities."""

    def __init__(
        self,
        model_names: Sequence[str] = BASE_MODEL_NAMES,
        C: float = 0.25,
        random_state: int = 42,
    ) -> None:
        """Initialize multinomial log-probability stacker hyperparameters."""
        self.model_names = tuple(model_names)
        self.C = float(C)
        self.random_state = int(random_state)
        self._clf: Pipeline | None = None

    def _build_meta_features(self, prob_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Stack clipped log-probabilities from each Level-0 base model horizontally."""
        blocks = [
            np.log(np.clip(validate_probability_matrix(prob_dict[m]), 1e-4, 1.0))
            for m in self.model_names
        ]
        return np.hstack(blocks)

    def fit(
        self,
        prob_dict: dict[str, np.ndarray],
        y_true: Sequence[int] | np.ndarray,
    ) -> LogitStackMetaLearner:
        """Fit multinomial log-probability meta-learner on OOF predictions."""
        X_meta = self._build_meta_features(prob_dict)
        y = np.asarray(y_true, dtype=np.int64)
        self._clf = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "meta_clf",
                    LogisticRegression(
                        C=self.C,
                        max_iter=2000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self._clf.fit(X_meta, y)
        return self

    def predict_proba(self, prob_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Predict stacked 1/X/2 probabilities from Level-0 probability dictionary."""
        if self._clf is None:
            raise RuntimeError("LogitStackMetaLearner must be fitted before calling predict_proba.")
        X_meta = self._build_meta_features(prob_dict)
        raw_probs = self._clf.predict_proba(X_meta)
        return _align_class_probabilities(raw_probs, self._clf.named_steps["meta_clf"].classes_)


def evaluate_nested_temporal_stacking(
    oof_df: pd.DataFrame,
    model_names: Sequence[str] = BASE_MODEL_NAMES,
    time_col: str = "match_week",
    target_col: str = "target",
    min_meta_train_weeks: int = 1,
    l2_prior_penalty: float = 0.02,
    logit_c: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate meta-learners with strictly nested expanding out-of-time CV.

    Meta-weights are fitted exclusively on past OOF rounds and scored on the
    immediately subsequent OOF round to eliminate Level-1 in-sample optimism.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        - ``nested_oof_df``: Nested out-of-time predictions for every base model,
          Simple Average, Simplex RPS Stack, Simplex Log-Loss Stack, and Logit Stack.
        - ``nested_metrics_df``: Proper scoring benchmark across identical nested
          out-of-time fixtures.
        - ``fold_weights_df``: Learned Simplex RPS weights across each nested fold.
    """
    data = oof_df.sort_values([time_col, "kickoff_ts", "match_id"]).reset_index(drop=True)
    splitter = ExpandingWindowSplit(
        min_train_size=min_meta_train_weeks,
        val_size=1,
        step_size=1,
        gap=0,
        time_col=time_col,
    )

    nested_frames: list[pd.DataFrame] = []
    weight_records: list[dict[str, object]] = []
    n_models = len(model_names)

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(data), start=1):
        train_slice = data.iloc[train_idx]
        val_slice = data.iloc[val_idx]

        train_probs = extract_base_prob_dict(train_slice, model_names)
        val_probs = extract_base_prob_dict(val_slice, model_names)
        y_train = train_slice[target_col].to_numpy(dtype=np.int64)

        simple_avg = validate_probability_matrix(
            sum(val_probs[m] for m in model_names) / float(n_models)
        )

        simplex_rps = SimplexMetaLearner(
            model_names=model_names,
            loss="rps",
            l2_prior_penalty=l2_prior_penalty,
        ).fit(train_probs, y_train)
        simplex_rps_probs = simplex_rps.predict_proba(val_probs)

        simplex_ll = SimplexMetaLearner(
            model_names=model_names,
            loss="log_loss",
            l2_prior_penalty=l2_prior_penalty,
        ).fit(train_probs, y_train)
        simplex_ll_probs = simplex_ll.predict_proba(val_probs)

        logit_meta = LogitStackMetaLearner(
            model_names=model_names,
            C=logit_c,
            random_state=random_state,
        ).fit(train_probs, y_train)
        logit_probs = logit_meta.predict_proba(val_probs)

        out_fold = val_slice.copy()
        out_fold["meta_fold"] = fold_idx
        for name, probs in (
            ("simple_avg", simple_avg),
            ("simplex_rps", simplex_rps_probs),
            ("simplex_logloss", simplex_ll_probs),
            ("logit_stack", logit_probs),
        ):
            out_fold[f"p_{name}_1"] = probs[:, 0]
            out_fold[f"p_{name}_x"] = probs[:, 1]
            out_fold[f"p_{name}_2"] = probs[:, 2]

        nested_frames.append(out_fold)

        train_weeks = sorted(train_slice[time_col].unique().tolist())
        val_weeks = sorted(val_slice[time_col].unique().tolist())
        rec: dict[str, object] = {
            "meta_fold": fold_idx,
            "train_oof_weeks": f"{min(train_weeks)}..{max(train_weeks)}",
            "val_week": ",".join(str(w) for w in val_weeks),
            "n_meta_train": int(len(train_idx)),
            "n_meta_val": int(len(val_idx)),
        }
        assert simplex_rps.weights_ is not None
        for m in model_names:
            rec[f"w_{m}"] = simplex_rps.weights_[m]
        weight_records.append(rec)

    nested_oof_df = pd.concat(nested_frames, ignore_index=True)
    fold_weights_df = pd.DataFrame(weight_records)

    all_candidates = list(model_names) + [
        "simple_avg",
        "simplex_rps",
        "simplex_logloss",
        "logit_stack",
    ]
    y_nested = nested_oof_df[target_col].to_numpy(dtype=np.int64)
    metric_rows = [
        evaluate_1x2_predictions(
            y_nested,
            nested_oof_df[[f"p_{c}_1", f"p_{c}_x", f"p_{c}_2"]].to_numpy(dtype=np.float64),
            c,
        )
        for c in all_candidates
    ]
    nested_metrics_df = pd.DataFrame(metric_rows).sort_values("rps").reset_index(drop=True)
    return nested_oof_df, nested_metrics_df, fold_weights_df


class MatchForecaster:
    """Production out-of-time temporal stacking forecaster for 1/X/2 football matches.

    Training protocol (``fit``):
    1. Generates strictly causal expanding-window OOF predictions across all four
       Level-0 model families (``elo``, ``montecarlo``, ``logistic``, ``lightgbm``).
    2. Fits the Level-1 meta-learner exclusively on those OOF predictions.
    3. Refits production ``logistic`` and ``lightgbm`` pipelines on 100% of
       historical training fixtures to maximize predictive power on unseen future
       matches without introducing temporal leakage.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = DEFAULT_FEATURE_COLS,
        meta_method: Literal["simplex_rps", "simplex_logloss", "logit_stack"] = "simplex_rps",
        l2_prior_penalty: float = 0.02,
        logit_c: float = 0.25,
        logistic_c: float = 0.20,
        min_train_size: int = 1,
        mc_simulations: int = 20_000,
        mc_elo_weight: float = 0.65,
        mc_lambda_shared: float = 0.20,
        random_state: int = 42,
    ) -> None:
        """Initialize temporal stacking forecaster hyperparameters and unfitted state."""
        self.feature_cols = tuple(feature_cols)
        self.meta_method = meta_method
        self.l2_prior_penalty = float(l2_prior_penalty)
        self.logit_c = float(logit_c)
        self.logistic_c = float(logistic_c)
        self.min_train_size = int(min_train_size)
        self.mc_simulations = int(mc_simulations)
        self.mc_elo_weight = float(mc_elo_weight)
        self.mc_lambda_shared = float(mc_lambda_shared)
        self.random_state = int(random_state)

        self.logistic_model_: Pipeline | None = None
        self.lightgbm_model_: Pipeline | None = None
        self.meta_learner_: SimplexMetaLearner | LogitStackMetaLearner | None = None
        self.meta_weights_: dict[str, float] | None = None
        self.oof_df_: pd.DataFrame | None = None
        self.fold_summary_df_: pd.DataFrame | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        df: pd.DataFrame,
        time_col: str = "match_week",
        target_col: str = "target",
    ) -> MatchForecaster:
        """Fit temporal OOF meta-learner and full-history Level-0 tabular models."""
        oof_df, fold_summary_df = generate_temporal_oof_predictions(
            df,
            feature_cols=self.feature_cols,
            time_col=time_col,
            target_col=target_col,
            min_train_size=self.min_train_size,
            val_size=1,
            step_size=1,
            logistic_c=self.logistic_c,
            mc_simulations=self.mc_simulations,
            mc_elo_weight=self.mc_elo_weight,
            mc_lambda_shared=self.mc_lambda_shared,
            random_state=self.random_state,
        )
        self.oof_df_ = oof_df
        self.fold_summary_df_ = fold_summary_df

        oof_prob_dict = extract_base_prob_dict(oof_df, BASE_MODEL_NAMES)
        y_oof = oof_df[target_col].to_numpy(dtype=np.int64)

        if self.meta_method == "simplex_rps":
            meta: SimplexMetaLearner | LogitStackMetaLearner = SimplexMetaLearner(
                model_names=BASE_MODEL_NAMES,
                loss="rps",
                l2_prior_penalty=self.l2_prior_penalty,
            ).fit(oof_prob_dict, y_oof)
            self.meta_weights_ = dict(meta.weights_ or {})
        elif self.meta_method == "simplex_logloss":
            meta = SimplexMetaLearner(
                model_names=BASE_MODEL_NAMES,
                loss="log_loss",
                l2_prior_penalty=self.l2_prior_penalty,
            ).fit(oof_prob_dict, y_oof)
            self.meta_weights_ = dict(meta.weights_ or {})
        elif self.meta_method == "logit_stack":
            meta = LogitStackMetaLearner(
                model_names=BASE_MODEL_NAMES,
                C=self.logit_c,
                random_state=self.random_state,
            ).fit(oof_prob_dict, y_oof)
            self.meta_weights_ = None
        else:
            raise ValueError(f"Unsupported meta_method: {self.meta_method}")

        self.meta_learner_ = meta

        # Refit Level-0 tabular pipelines on 100% of historical matches for deployment
        X_full = df[list(self.feature_cols)]
        y_full = df[target_col].to_numpy(dtype=np.int64)

        self.logistic_model_ = build_logistic_pipeline(
            C=self.logistic_c,
            random_state=self.random_state,
        ).fit(X_full, y_full)

        self.lightgbm_model_ = build_lightgbm_pipeline(
            random_state=self.random_state,
        ).fit(X_full, y_full)

        self.is_fitted_ = True
        return self

    def predict_base_proba(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Generate Level-0 1/X/2 probability matrices for each base family."""
        if not self.is_fitted_ or self.logistic_model_ is None or self.lightgbm_model_ is None:
            raise RuntimeError("MatchForecaster must be fitted before prediction.")
        if df.empty:
            raise ValueError("Input match DataFrame is empty; at least one match is required.")

        required_cols = list(self.feature_cols) + ["elo_prob_1", "elo_prob_x", "elo_prob_2"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required MatchForecaster columns: {missing_cols}")

        X = df[list(self.feature_cols)]
        elo_probs = validate_probability_matrix(
            df[["elo_prob_1", "elo_prob_x", "elo_prob_2"]].to_numpy(dtype=np.float64)
        )
        mc_probs = compute_monte_carlo_priors(
            df,
            n_simulations=self.mc_simulations,
            elo_weight=self.mc_elo_weight,
            lambda_shared=self.mc_lambda_shared,
            random_state=self.random_state,
        )
        log_probs = _align_class_probabilities(
            self.logistic_model_.predict_proba(X),
            self.logistic_model_.named_steps["clf"].classes_,
        )
        lgbm_probs = _align_class_probabilities(
            self.lightgbm_model_.predict_proba(X),
            self.lightgbm_model_.named_steps["clf"].classes_,
        )
        return {
            "elo": elo_probs,
            "montecarlo": mc_probs,
            "logistic": log_probs,
            "lightgbm": lgbm_probs,
        }

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict stacked 1/X/2 probability matrix of shape ``(n_matches, 3)``."""
        if not self.is_fitted_ or self.meta_learner_ is None:
            raise RuntimeError("MatchForecaster must be fitted before calling predict_proba.")
        base_probs = self.predict_base_proba(df)
        return self.meta_learner_.predict_proba(base_probs)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict most likely outcome class index in ``{0, 1, 2}``."""
        return np.argmax(self.predict_proba(df), axis=1)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return structured match forecast table with 1/X/2 probabilities and calls."""
        probs = self.predict_proba(df)
        preds = np.argmax(probs, axis=1)
        id_cols = [
            c
            for c in ("match_id", "match_date", "match_week", "home_team", "away_team")
            if c in df.columns
        ]
        out = df[id_cols].copy().reset_index(drop=True)
        out["prob_1"] = probs[:, 0]
        out["prob_x"] = probs[:, 1]
        out["prob_2"] = probs[:, 2]
        out["predicted_class"] = preds
        out["predicted_1x2"] = [OUTCOME_LABELS[int(c)] for c in preds]
        return out

    def save(self, path: str | Path) -> Path:
        """Persist fitted MatchForecaster bundle to disk via joblib."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted MatchForecaster.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path | None = None) -> MatchForecaster:
        """Load a previously serialized MatchForecaster instance from disk."""
        target = Path(path) if path is not None else DEFAULT_MODEL_PATH
        if not target.exists():
            raise FileNotFoundError(f"MatchForecaster artifact not found at: {target}")
        obj = joblib.load(target)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected MatchForecaster artifact, got {type(obj).__name__}.")
        return obj
