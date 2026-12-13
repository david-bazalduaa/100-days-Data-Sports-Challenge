"""Dynamic Elo power ranking engine for Football and NFL matchups.

Provides a sport-agnostic rating system supporting:
- Logistic win-expectancy probabilities with configurable scale.
- Conditional home-field advantage (disabled automatically on neutral sites).
- FiveThirtyEight-style logarithmic Margin of Victory (MOV) scaling with
  autocorrelation dampening and draw-safe multiplier handling.
- Inter-season mean regression and strict pre-match rating snapshots to
  guarantee zero look-ahead data leakage.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


class DynamicEloRating:
    """Sport-agnostic Dynamic Elo rating engine with MOV and home-field adjustments.

    Parameters
    ----------
    base_rating : float, default=1500.0
        Initial rating assigned to unseen teams and target for mean regression.
    k_factor : float, default=20.0
        Update step size (learning rate) controlling reactivity to match results.
    home_advantage : float, default=55.0
        Rating bonus added to the home side when ``is_neutral`` is False.
    scale : float, default=400.0
        Logistic scale denominator in ``1 / (1 + 10 ** (-diff / scale))``.
    use_mov : bool, default=True
        Whether to apply FiveThirtyEight logarithmic Margin of Victory scaling.
    season_regression : float, default=0.33
        Fraction in ``[0.0, 1.0]`` regressed toward ``base_rating`` between seasons.
    autocorr_base : float, default=2.2
        Base constant in the FiveThirtyEight autocorrelation dampening term.
    autocorr_slope : float, default=0.001
        Slope multiplying the winner's pre-match rating advantage.
    """

    def __init__(
        self,
        base_rating: float = 1500.0,
        k_factor: float = 20.0,
        home_advantage: float = 55.0,
        scale: float = 400.0,
        use_mov: bool = True,
        season_regression: float = 0.33,
        autocorr_base: float = 2.2,
        autocorr_slope: float = 0.001,
    ) -> None:
        """Initialize Elo parameters and validate numerical bounds."""
        if k_factor <= 0.0:
            raise ValueError(f"k_factor must be positive, got {k_factor}.")
        if home_advantage < 0.0:
            raise ValueError(f"home_advantage must be non-negative, got {home_advantage}.")
        if scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}.")
        if not 0.0 <= season_regression <= 1.0:
            raise ValueError(f"season_regression must lie in [0.0, 1.0], got {season_regression}.")
        if autocorr_base <= 0.0 or autocorr_slope < 0.0:
            raise ValueError("autocorr_base must be > 0 and autocorr_slope >= 0.")

        self.base_rating = float(base_rating)
        self.k_factor = float(k_factor)
        self.home_advantage = float(home_advantage)
        self.scale = float(scale)
        self.use_mov = bool(use_mov)
        self.season_regression = float(season_regression)
        self.autocorr_base = float(autocorr_base)
        self.autocorr_slope = float(autocorr_slope)

        self.ratings: dict[str, float] = {}
        self.games_played: dict[str, int] = {}

    def reset(self) -> None:
        """Clear stored team ratings and match counts."""
        self.ratings.clear()
        self.games_played.clear()

    def get_rating(self, team: str) -> float:
        """Return a team's current rating or ``base_rating`` if unseen."""
        return self.ratings.get(team, self.base_rating)

    def expected_score(
        self,
        home_rating: float,
        away_rating: float,
        is_neutral: bool = False,
    ) -> float:
        """Compute pre-match expected score (win probability) for the home side."""
        hfa = 0.0 if is_neutral else self.home_advantage
        rating_diff = (float(home_rating) + hfa) - float(away_rating)
        return float(1.0 / (1.0 + 10.0 ** (-rating_diff / self.scale)))

    def compute_mov_multiplier(
        self,
        margin: float,
        winner_rating_diff: float,
    ) -> float:
        """Compute FiveThirtyEight logarithmic Margin of Victory multiplier.

        Returns ``1.0`` when ``use_mov`` is False or on draws (``margin == 0``)
        so unexpected draws still update team ratings normally.
        """
        abs_margin = abs(float(margin))
        if not self.use_mov or abs_margin == 0.0:
            return 1.0

        denom = max(0.5, self.autocorr_base + self.autocorr_slope * float(winner_rating_diff))
        return float(math.log(abs_margin + 1.0) * (self.autocorr_base / denom))

    def apply_season_regression(self) -> None:
        """Regress all active team ratings toward ``base_rating`` between seasons."""
        if self.season_regression == 0.0 or not self.ratings:
            return

        keep_weight = 1.0 - self.season_regression
        revert_term = self.season_regression * self.base_rating
        for team, current_rating in self.ratings.items():
            self.ratings[team] = keep_weight * current_rating + revert_term

    def _resolve_match_outcome(
        self,
        home_score: float,
        away_score: float,
        home_rating_adj: float,
        away_rating: float,
    ) -> tuple[float, float, float]:
        """Return ``(home_actual_score, abs_margin, winner_rating_diff)``."""
        diff = float(home_score) - float(away_score)
        if diff > 0.0:
            return 1.0, diff, home_rating_adj - away_rating
        if diff < 0.0:
            return 0.0, -diff, away_rating - home_rating_adj
        return 0.5, 0.0, 0.0

    def fit_transform(
        self,
        matches_df: pd.DataFrame,
        home_col: str = "home_team",
        away_col: str = "away_team",
        home_score_col: str = "home_score",
        away_score_col: str = "away_score",
        season_col: str | None = None,
        neutral_col: str | None = None,
        sort_cols: Sequence[str] | None = None,
        reset: bool = True,
    ) -> pd.DataFrame:
        """Process matches chronologically and attach strictly pre-match Elo features.

        Pre-match ratings and win probabilities are recorded strictly before
        incorporating each match's final score, guaranteeing zero look-ahead leakage.
        """
        if matches_df.empty:
            raise ValueError("matches_df must not be empty.")

        required_cols = [home_col, away_col, home_score_col, away_score_col]
        if season_col is not None:
            required_cols.append(season_col)
        if neutral_col is not None:
            required_cols.append(neutral_col)
        if sort_cols is not None:
            required_cols.extend(sort_cols)

        missing = sorted(set(required_cols) - set(matches_df.columns))
        if missing:
            raise ValueError(f"Missing required columns in matches_df: {missing}")

        if reset:
            self.reset()

        df = (
            matches_df.sort_values(list(sort_cols)).copy().reset_index(drop=True)
            if sort_cols
            else matches_df.copy().reset_index(drop=True)
        )

        core_cols = [home_col, away_col, home_score_col, away_score_col]
        if df[core_cols].isna().any().any():
            raise ValueError("matches_df contains null values in team or score columns.")

        n_matches = len(df)
        home_pre = np.empty(n_matches, dtype=np.float64)
        away_pre = np.empty(n_matches, dtype=np.float64)
        prob_home = np.empty(n_matches, dtype=np.float64)
        home_post = np.empty(n_matches, dtype=np.float64)
        away_post = np.empty(n_matches, dtype=np.float64)

        homes = df[home_col].astype(str).to_numpy()
        aways = df[away_col].astype(str).to_numpy()
        home_scores = df[home_score_col].to_numpy(dtype=np.float64)
        away_scores = df[away_score_col].to_numpy(dtype=np.float64)
        seasons = df[season_col].to_numpy() if season_col is not None else [None] * n_matches
        neutrals = (
            df[neutral_col].fillna(False).to_numpy(dtype=bool)
            if neutral_col is not None
            else np.zeros(n_matches, dtype=bool)
        )

        prev_season = None
        for idx in range(n_matches):
            season = seasons[idx]
            if season_col is not None and prev_season is not None and season != prev_season:
                self.apply_season_regression()
            prev_season = season

            home_team = homes[idx]
            away_team = aways[idx]
            is_neutral = bool(neutrals[idx])

            r_home_pre = self.get_rating(home_team)
            r_away_pre = self.get_rating(away_team)
            p_home = self.expected_score(r_home_pre, r_away_pre, is_neutral=is_neutral)

            hfa = 0.0 if is_neutral else self.home_advantage
            s_home, margin, winner_diff = self._resolve_match_outcome(
                home_score=home_scores[idx],
                away_score=away_scores[idx],
                home_rating_adj=r_home_pre + hfa,
                away_rating=r_away_pre,
            )
            mov = self.compute_mov_multiplier(margin=margin, winner_rating_diff=winner_diff)
            delta = self.k_factor * mov * (s_home - p_home)

            r_home_post = r_home_pre + delta
            r_away_post = r_away_pre - delta

            self.ratings[home_team] = r_home_post
            self.ratings[away_team] = r_away_post
            self.games_played[home_team] = self.games_played.get(home_team, 0) + 1
            self.games_played[away_team] = self.games_played.get(away_team, 0) + 1

            home_pre[idx] = r_home_pre
            away_pre[idx] = r_away_pre
            prob_home[idx] = p_home
            home_post[idx] = r_home_post
            away_post[idx] = r_away_post

        df["home_elo_pre"] = home_pre
        df["away_elo_pre"] = away_pre
        df["elo_diff_pre"] = home_pre - away_pre
        df["elo_prob_home"] = prob_home
        df["home_elo_post"] = home_post
        df["away_elo_post"] = away_post
        return df

    def get_rankings(self) -> pd.DataFrame:
        """Return current Elo rankings sorted descending by rating."""
        if not self.ratings:
            return pd.DataFrame(columns=["rank", "team", "elo_rating", "games_played"])

        records = [
            {
                "team": team,
                "elo_rating": rating,
                "games_played": self.games_played.get(team, 0),
            }
            for team, rating in self.ratings.items()
        ]
        rankings = (
            pd.DataFrame(records).sort_values("elo_rating", ascending=False).reset_index(drop=True)
        )
        rankings.insert(0, "rank", np.arange(1, len(rankings) + 1, dtype=np.int64))
        return rankings
