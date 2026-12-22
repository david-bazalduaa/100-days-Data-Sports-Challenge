"""
Player Similarity Engine Module (FootballScout v2).

Phase 2 (Day 28-29) & Phase 4 (Day 71) of the 100 Days of Data & Sports Challenge.
Provides recruitment-grade vector-space player matching across football per-90 style
metrics and Phase 3 possession-value indicators (VAEP/90, xG Buildup/90). Supports
tactical weighting profiles, custom weights, cosine vs. weighted Euclidean distance,
age ceilings (max_age), and interpretable per-match trait attributions.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import RobustScaler, StandardScaler

if TYPE_CHECKING:
    from matplotlib.figure import Figure

DEFAULT_DATA_PATH: Path = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
    / "football"
    / "player_per90_metrics.parquet"
)
DEFAULT_FIGURES_DIR: Path = Path(__file__).resolve().parents[2] / "reports" / "figures"

DEFAULT_STYLE_FEATURES: list[str] = [
    "passes_completed_p90",
    "progressive_passes_p90",
    "key_passes_p90",
    "shots_p90",
    "xg_p90",
    "dribbles_completed_p90",
    "ball_recoveries_p90",
    "interceptions_p90",
    "pressures_p90",
]

VALUE_METRICS: list[str] = [
    "vaep_p90",
    "xg_buildup_p90",
]

ALL_SCOUTING_FEATURES: list[str] = [*DEFAULT_STYLE_FEATURES, *VALUE_METRICS]

METRIC_LABELS: dict[str, str] = {
    "passes_completed_p90": "Passing Volume",
    "progressive_passes_p90": "Progressive Passing",
    "key_passes_p90": "Chance Creation",
    "shots_p90": "Shot Volume",
    "xg_p90": "Shot Quality (xG)",
    "dribbles_completed_p90": "Dribbles & Ball Carrying",
    "ball_recoveries_p90": "Ball Recoveries",
    "interceptions_p90": "Interceptions",
    "pressures_p90": "Pressing Intensity",
    "vaep_p90": "VAEP Net Impact",
    "xg_buildup_p90": "xG Buildup Involvement",
}

METRIC_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {
        "passes_completed_p90": 1.0,
        "progressive_passes_p90": 1.0,
        "key_passes_p90": 1.0,
        "shots_p90": 1.0,
        "xg_p90": 1.0,
        "dribbles_completed_p90": 1.0,
        "ball_recoveries_p90": 1.0,
        "interceptions_p90": 1.0,
        "pressures_p90": 1.0,
        "vaep_p90": 1.5,
        "xg_buildup_p90": 1.25,
    },
    "progression": {
        "passes_completed_p90": 2.0,
        "progressive_passes_p90": 3.0,
        "key_passes_p90": 1.5,
        "shots_p90": 0.4,
        "xg_p90": 0.4,
        "dribbles_completed_p90": 2.0,
        "ball_recoveries_p90": 0.6,
        "interceptions_p90": 0.6,
        "pressures_p90": 0.5,
        "vaep_p90": 2.0,
        "xg_buildup_p90": 3.0,
    },
    "finishing": {
        "passes_completed_p90": 0.4,
        "progressive_passes_p90": 0.6,
        "key_passes_p90": 2.0,
        "shots_p90": 3.0,
        "xg_p90": 3.5,
        "dribbles_completed_p90": 1.5,
        "ball_recoveries_p90": 0.3,
        "interceptions_p90": 0.3,
        "pressures_p90": 0.4,
        "vaep_p90": 2.5,
        "xg_buildup_p90": 1.0,
    },
    "pressing": {
        "passes_completed_p90": 0.5,
        "progressive_passes_p90": 1.0,
        "key_passes_p90": 0.4,
        "shots_p90": 0.3,
        "xg_p90": 0.3,
        "dribbles_completed_p90": 0.5,
        "ball_recoveries_p90": 3.0,
        "interceptions_p90": 3.0,
        "pressures_p90": 3.0,
        "vaep_p90": 2.0,
        "xg_buildup_p90": 0.8,
    },
}

DistanceMetric = Literal["cosine", "euclidean"]
MetricProfile = Literal["balanced", "progression", "finishing", "pressing"]


class PlayerSimilarityEngine:
    """
    Engine for finding player archetypes and tactical replacements using vector similarity.

    Attributes:
        feature_cols (List[str]): Quantitative per-90 metrics used for style profiling.
        scaler_type (str): 'standard' for StandardScaler or 'robust' for RobustScaler.
        scaler: Fitted scikit-learn scaler instance.
        df (pd.DataFrame): Candidate player dataset with per-90 metrics.
        X_scaled (np.ndarray): Normalized multidimensional feature matrix.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        scaler_type: str = "standard",
        data_path: str | Path | None = None,
        df: pd.DataFrame | None = None,
    ) -> None:
        """Initialize the similarity engine with specified feature space and scaler.

        Args:
            feature_cols: Sequence of column names to construct the player style vector.
                When omitted, fit() uses DEFAULT_STYLE_FEATURES plus any Phase 3
                possession-value metrics (vaep_p90, xg_buildup_p90) present in the table.
            scaler_type: 'standard' (zero mean, unit variance) or 'robust' (median/IQR).
            data_path: Optional path to a .parquet dataset to auto-load and fit.
            df: Optional DataFrame to auto-fit immediately upon instantiation.
        """
        self._explicit_feature_cols: bool = feature_cols is not None
        self.feature_cols: list[str] = (
            list(feature_cols) if feature_cols is not None else list(DEFAULT_STYLE_FEATURES)
        )
        self.scaler_type = scaler_type.lower()
        if self.scaler_type == "robust":
            self.scaler: StandardScaler | RobustScaler = RobustScaler()
        elif self.scaler_type == "standard":
            self.scaler = StandardScaler()
        else:
            raise ValueError(
                f"Unsupported scaler_type '{scaler_type}'. Choose 'standard' or 'robust'."
            )

        self.df: pd.DataFrame | None = None
        self.X_scaled: np.ndarray | None = None
        self._is_fitted: bool = False

        if df is not None:
            self.fit(df)
        elif data_path is not None:
            p = Path(data_path)
            if not p.exists():
                raise FileNotFoundError(f"Player similarity dataset not found at: {p}")
            self.fit(pd.read_parquet(p))

    @property
    def df_clean(self) -> pd.DataFrame | None:
        """Convenience alias for fitted DataFrame."""
        return self.df

    @property
    def feature_vectors(self) -> np.ndarray | None:
        """Convenience alias for normalized feature matrix."""
        return self.X_scaled

    def fit(self, df: pd.DataFrame) -> PlayerSimilarityEngine:
        """Fit the scaler on the candidate player feature space.

        Args:
            df: DataFrame containing player records and per-90 metric columns.

        Returns:
            Fitted PlayerSimilarityEngine instance.
        """
        if df.empty:
            raise ValueError("Input player DataFrame is empty; at least one player is required.")

        if not self._explicit_feature_cols:
            available_value = [c for c in VALUE_METRICS if c in df.columns]
            self.feature_cols = [*DEFAULT_STYLE_FEATURES, *available_value]

        missing_cols = [c for c in self.feature_cols if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing required style feature columns: {missing_cols}")

        self.df = df.copy().reset_index(drop=True)
        raw_matrix = self.df[self.feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
        self.X_scaled = self.scaler.fit_transform(raw_matrix)
        self._is_fitted = True
        return self

    def _resolve_active_columns_and_weights(
        self,
        metric_profile: str,
        metric_weights: Mapping[str, float] | None,
        include_value_metrics: bool,
    ) -> tuple[list[int], list[str], np.ndarray]:
        """Resolve active feature indices, names, and validated positive weight vector."""
        profile_key = metric_profile.lower()
        if profile_key not in METRIC_PROFILES:
            valid = ", ".join(sorted(METRIC_PROFILES))
            raise ValueError(f"Unsupported metric_profile '{metric_profile}'. Choose from: {valid}")

        if include_value_metrics:
            active_indices = list(range(len(self.feature_cols)))
        else:
            active_indices = [
                idx for idx, col in enumerate(self.feature_cols) if col not in VALUE_METRICS
            ]
            if not active_indices:
                active_indices = list(range(len(self.feature_cols)))

        active_cols = [self.feature_cols[idx] for idx in active_indices]
        base_profile = METRIC_PROFILES[profile_key]
        weights = np.array([float(base_profile.get(col, 1.0)) for col in active_cols], dtype=float)

        if metric_weights is not None:
            if not metric_weights:
                raise ValueError("metric_weights cannot be empty when provided.")
            for key, val in metric_weights.items():
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"Weight for '{key}' must be finite and non-negative, got {val}."
                    )
            for idx, col in enumerate(active_cols):
                if col in metric_weights:
                    weights[idx] = float(metric_weights[col])

        if float(weights.sum()) <= 0.0:
            raise ValueError("Sum of active feature weights must be strictly positive.")

        return active_indices, active_cols, weights

    @staticmethod
    def _extract_top_matching_traits(
        target_z: np.ndarray,
        cand_z: np.ndarray,
        active_cols: list[str],
        weights: np.ndarray,
        distance_metric: str,
        n_traits: int = 3,
    ) -> list[str]:
        """Return human-readable names of the top aligned traits between target and candidate."""
        diffs = np.abs(target_z - cand_z)
        shared_strength = np.maximum(np.minimum(target_z, cand_z), 0.0)
        if distance_metric == "cosine":
            # Reward positive directional alignment, prioritizing shared above-average strengths
            alignment = weights * (target_z * cand_z) * (1.0 + 0.5 * shared_strength)
            order = sorted(
                range(len(active_cols)),
                key=lambda i: (
                    shared_strength[i] > 0.0,
                    alignment[i] > 0.0,
                    alignment[i],
                    -diffs[i],
                ),
                reverse=True,
            )
        else:
            # Reward high-weight metrics with small z-score gap and shared positive strength
            affinity = weights * (1.0 + 0.8 * shared_strength) / (1.0 + diffs)
            order = sorted(
                range(len(active_cols)),
                key=lambda i: (affinity[i], -diffs[i]),
                reverse=True,
            )

        top_cols = [active_cols[i] for i in order[:n_traits]]
        return [
            METRIC_LABELS.get(col, col.replace("_p90", "").replace("_", " ").title())
            for col in top_cols
        ]

    def find_similar(
        self,
        player_name: str,
        top_n: int = 5,
        same_position: bool = True,
        min_minutes: float = 200.0,
        max_age: int | None = None,
        distance_metric: DistanceMetric = "cosine",
        metric_profile: MetricProfile = "balanced",
        metric_weights: Mapping[str, float] | None = None,
        include_value_metrics: bool = True,
    ) -> pd.DataFrame:
        """Identify the top N tactical replacements using weighted similarity search.

        Args:
            player_name: Full or partial string name of the target player.
            top_n: Number of similar players to return.
            same_position: If True, restricts candidate pool to target's position_group.
            min_minutes: Minimum total minutes played required for candidate eligibility.
            max_age: Optional upper age bound (inclusive) for youth recruitment filters.
            distance_metric: 'cosine' (style shape) or 'euclidean' (magnitude-sensitive level).
            metric_profile: Tactical weighting preset ('balanced', 'progression', 'finishing',
                or 'pressing').
            metric_weights: Optional non-negative per-metric weights overriding metric_profile.
            include_value_metrics: Whether to include Phase 3 vaep_p90 and xg_buildup_p90.

        Returns:
            DataFrame of top N similar players with similarity_score, top_matching_traits,
            and per-90 style/value metrics.
        """
        if not self._is_fitted or self.df is None or self.X_scaled is None:
            raise RuntimeError("Engine must be fitted before running similarity searches.")
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}.")
        if min_minutes < 0.0:
            raise ValueError(f"min_minutes must be non-negative, got {min_minutes}.")
        metric_key = distance_metric.lower()
        if metric_key not in ("cosine", "euclidean"):
            raise ValueError(
                f"Unsupported distance_metric '{distance_metric}'. Choose 'cosine' or 'euclidean'."
            )

        active_indices, active_cols, weights = self._resolve_active_columns_and_weights(
            metric_profile=metric_profile,
            metric_weights=metric_weights,
            include_value_metrics=include_value_metrics,
        )

        # Locate target player (case-insensitive substring match)
        matches = self.df[self.df["player_name"].str.contains(player_name, case=False, na=False)]
        if matches.empty:
            raise ValueError(f"Player matching '{player_name}' not found in candidate pool.")

        target_idx = int(matches.index[0])
        target_row = self.df.loc[target_idx]

        # Build candidate mask
        mask = (self.df["total_minutes_played"] >= min_minutes) & (
            self.df["player_id"] != target_row["player_id"]
        )
        if same_position and "position_group" in self.df.columns:
            mask = mask & (self.df["position_group"] == target_row["position_group"])
        if max_age is not None:
            if max_age < 16:
                raise ValueError(f"max_age must be >= 16, got {max_age}.")
            if "age" not in self.df.columns:
                raise ValueError(
                    "Age metadata ('age' column) is not available in the fitted dataset."
                )
            mask = mask & self.df["age"].notna() & (self.df["age"] <= max_age)

        candidate_indices = self.df[mask].index.to_numpy()
        if len(candidate_indices) == 0:
            raise ValueError("No eligible candidates found matching the specified filters.")

        sqrt_w = np.sqrt(weights)
        target_z = self.X_scaled[target_idx, active_indices]
        cand_z = self.X_scaled[np.ix_(candidate_indices, active_indices)]

        target_weighted = (target_z * sqrt_w).reshape(1, -1)
        cand_weighted = cand_z * sqrt_w

        if metric_key == "cosine":
            raw_sims = cosine_similarity(target_weighted, cand_weighted)[0]
            sim_scores = np.clip(raw_sims * 100.0, -100.0, 100.0)
        else:
            weighted_sq_diff = np.sum((cand_weighted - target_weighted) ** 2, axis=1)
            weighted_rms_dist = np.sqrt(weighted_sq_diff / float(weights.sum()))
            sim_scores = np.clip(100.0 * np.exp(-weighted_rms_dist / 2.0), 0.0, 100.0)

        candidates_df = self.df.loc[candidate_indices].copy()
        candidates_df["similarity_score"] = np.round(sim_scores, 2)
        candidates_df["_cand_pos"] = np.arange(len(candidate_indices))

        ranked = candidates_df.sort_values("similarity_score", ascending=False).head(top_n).copy()
        ranked["top_matching_traits"] = [
            self._extract_top_matching_traits(
                target_z=target_z,
                cand_z=cand_z[int(pos)],
                active_cols=active_cols,
                weights=weights,
                distance_metric=metric_key,
                n_traits=3,
            )
            for pos in ranked["_cand_pos"].to_numpy()
        ]
        ranked = ranked.drop(columns=["_cand_pos"])

        meta_cols = [
            "player_name",
            "team_name",
            "primary_position",
            "position_group",
            "total_minutes_played",
            "similarity_score",
            "top_matching_traits",
        ]
        if "age" in ranked.columns:
            meta_cols.insert(4, "age")

        feature_display = [c for c in self.feature_cols if c in ranked.columns]
        res = ranked[meta_cols + feature_display].reset_index(drop=True)
        res.attrs["target_player"] = str(target_row["player_name"])
        res.attrs["target_team"] = str(target_row["team_name"])
        res.attrs["metric_profile"] = metric_profile
        res.attrs["distance_metric"] = metric_key
        res.attrs["active_features"] = active_cols
        return res

    def compare_players(self, player_a_name: str, player_b_name: str) -> pd.DataFrame:
        """
        Computes the pairwise cosine similarity and head-to-head normalized profile.

        Args:
            player_a_name: Name of player A.
            player_b_name: Name of player B.

        Returns:
            DataFrame comparing raw and standardized feature values side by side.
        """
        if not self._is_fitted or self.df is None or self.X_scaled is None:
            raise RuntimeError("Engine must be fitted before running comparisons.")

        matches_a = self.df[
            self.df["player_name"].str.contains(player_a_name, case=False, na=False)
        ]
        matches_b = self.df[
            self.df["player_name"].str.contains(player_b_name, case=False, na=False)
        ]

        if matches_a.empty:
            raise ValueError(f"Player A matching '{player_a_name}' not found.")
        if matches_b.empty:
            raise ValueError(f"Player B matching '{player_b_name}' not found.")

        idx_a = matches_a.index[0]
        idx_b = matches_b.index[0]

        row_a = self.df.loc[idx_a]
        row_b = self.df.loc[idx_b]

        vec_a = self.X_scaled[idx_a].reshape(1, -1)
        vec_b = self.X_scaled[idx_b].reshape(1, -1)

        pair_similarity = cosine_similarity(vec_a, vec_b)[0, 0] * 100.0

        comparison = pd.DataFrame(
            {
                "metric": self.feature_cols,
                f"{row_a['player_name']} (raw)": [row_a[c] for c in self.feature_cols],
                f"{row_b['player_name']} (raw)": [row_b[c] for c in self.feature_cols],
                f"{row_a['player_name']} (scaled)": vec_a[0],
                f"{row_b['player_name']} (scaled)": vec_b[0],
            }
        )
        comparison.attrs["similarity_score"] = np.round(pair_similarity, 1)
        comparison.attrs["player_a"] = row_a["player_name"]
        comparison.attrs["player_b"] = row_b["player_name"]
        return comparison


def plot_similarity_results(
    results_df: pd.DataFrame,
    target_player: str,
    save_path: str | Path | None = None,
) -> Figure:
    """
    Renders an editorial horizontal bar chart of similarity scores.

    Args:
        results_df: DataFrame returned by find_similar().
        target_player: Name of the player being searched.
        save_path: Optional file path to persist figure.

    Returns:
        Matplotlib Figure instance.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    y_labels = [f"{r['player_name']} ({r['team_name']})" for _, r in results_df.iterrows()][::-1]
    scores = results_df["similarity_score"].values[::-1]
    colors = sns.color_palette("viridis", len(scores))

    bars = ax.barh(y_labels, scores, color=colors, edgecolor="white", linewidth=0.8, height=0.6)
    ax.set_xlim(65, 100)
    ax.set_xlabel("Cosine Similarity Match (%)", fontsize=11, fontweight="bold", color="white")
    ax.set_title(
        f"{target_player}: Top Tactical Replacement Matches\n(Multidimensional Style Space Alignment)",
        fontsize=13,
        fontweight="bold",
        color="white",
        pad=12,
    )
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    for bar, score in zip(bars, scores, strict=True):
        ax.text(
            score + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}%",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="white",
        )

    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300, facecolor="#0e1117", bbox_inches="tight")
        print(f"Saved similarity plot to: {out_path}")
    return fig


def plot_head_to_head(
    comp_df: pd.DataFrame,
    player_a: str,
    player_b: str,
    save_path: str | Path | None = None,
) -> Figure:
    """
    Plots a dual horizontal diverging bar chart of standardized style metrics.

    Args:
        comp_df: DataFrame returned by compare_players().
        player_a: Target player name.
        player_b: Clone match player name.
        save_path: Optional file path to persist figure.

    Returns:
        Matplotlib Figure instance.
    """
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    metrics = comp_df["metric"].str.replace("_p90", "").str.replace("_", " ").str.title().values
    vals_a = comp_df[f"{player_a} (scaled)"].values
    vals_b = comp_df[f"{player_b} (scaled)"].values

    y_pos = np.arange(len(metrics))
    bar_width = 0.36

    ax.barh(
        y_pos - bar_width / 2,
        vals_a,
        height=bar_width,
        color="#feca57",
        label=f"{player_a} (Target)",
        edgecolor="black",
        linewidth=0.8,
    )
    ax.barh(
        y_pos + bar_width / 2,
        vals_b,
        height=bar_width,
        color="#54a0ff",
        label=f"{player_b} (Match)",
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics, fontsize=10, color="white")
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.2)
    ax.set_xlabel(
        "Standardized Metric Value (Z-Score)", fontsize=11, fontweight="bold", color="white"
    )
    sim = comp_df.attrs.get("similarity_score", 0.0)
    ax.set_title(
        f"Head-to-Head Tactical Style Alignment\n{player_a} vs. {player_b} (Match Score: {sim:.1f}%)",
        fontsize=13,
        fontweight="bold",
        color="white",
        pad=12,
    )
    ax.legend(loc="lower right", facecolor="#1a1f2c", edgecolor="#444444", fontsize=9.5)
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300, facecolor="#0e1117", bbox_inches="tight")
        print(f"Saved head-to-head plot to: {out_path}")
    return fig


def main() -> None:
    """CLI execution entrypoint for PlayerSimilarityEngine."""
    parser = argparse.ArgumentParser(description="FootballScout: Player Similarity Search Engine")
    parser.add_argument(
        "--player", type=str, default="Luka Modrić", help="Target player name to search"
    )
    parser.add_argument("--top-n", type=int, default=5, help="Number of similar players to return")
    parser.add_argument(
        "--same-position", action="store_true", default=True, help="Filter to same position group"
    )
    parser.add_argument(
        "--any-position",
        action="store_false",
        dest="same_position",
        help="Search across all outfield positions",
    )
    parser.add_argument(
        "--min-minutes", type=float, default=200.0, help="Minimum tournament minutes played"
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard", "robust"],
        help="Feature scaling method",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Generate and save PNG figures to reports/figures/",
    )
    args = parser.parse_args()

    data_path = DEFAULT_DATA_PATH
    if not data_path.exists():
        print(f"Error: Dataset not found at {data_path}. Ensure Day 27 pipeline has run.")
        return

    df = pd.read_parquet(data_path)
    engine = PlayerSimilarityEngine(scaler_type=args.scaler)
    engine.fit(df)

    print(
        f"\nSearching top {args.top_n} replacements for: '{args.player}' "
        f"(Position Filter: {args.same_position}, Min Mins: {args.min_minutes})...\n"
    )
    try:
        results = engine.find_similar(
            player_name=args.player,
            top_n=args.top_n,
            same_position=args.same_position,
            min_minutes=args.min_minutes,
        )
        target_full_name = results.attrs.get("target_player", args.player)
        print(
            results[
                [
                    "player_name",
                    "team_name",
                    "primary_position",
                    "similarity_score",
                    "total_minutes_played",
                    "passes_completed_p90",
                    "xg_p90",
                ]
            ].to_string()
        )

        if args.save_plots and len(results) > 0:
            figures_dir = DEFAULT_FIGURES_DIR
            figures_dir.mkdir(parents=True, exist_ok=True)

            # 1. Similarity ranking plot
            clean_name = target_full_name.split()[-1].lower()
            plot_similarity_results(
                results_df=results,
                target_player=target_full_name,
                save_path=figures_dir / f"player_similarity_{clean_name}.png",
            )

            # 2. Head-to-Head with top candidate
            top_candidate = results.iloc[0]["player_name"]
            comp_df = engine.compare_players(target_full_name, top_candidate)
            plot_head_to_head(
                comp_df=comp_df,
                player_a=target_full_name,
                player_b=top_candidate,
                save_path=figures_dir / f"head_to_head_{clean_name}.png",
            )
            print("\nAll figures generated and persisted successfully!")

    except Exception as exc:
        print(f"Search failed: {exc}")


if __name__ == "__main__":
    main()
