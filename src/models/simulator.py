"""Vectorized Monte Carlo match simulation engine for Football matchups.

Implements trivariate-decomposition Bivariate Poisson goal sampling to model
shared match tempo covariance, exact scoreline matrices, and batched scenario
evaluation with reproducible NumPy random number generation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.models.elo import DynamicEloRating


@dataclass(frozen=True)
class SimulationResult:
    """Container for simulated 1/X/2 probabilities and exact scoreline frequencies.

    Attributes
    ----------
    prob_home : float
        Simulated probability of a home win (``home_goals > away_goals``).
    prob_draw : float
        Simulated probability of a draw (``home_goals == away_goals``).
    prob_away : float
        Simulated probability of an away win (``home_goals < away_goals``).
    expected_home_goals : float
        Empirical mean home goals across Monte Carlo draws.
    expected_away_goals : float
        Empirical mean away goals across Monte Carlo draws.
    prob_over_25 : float
        Probability that total match goals exceed 2.5 (``total >= 3``).
    prob_btts : float
        Probability that both teams score at least one goal.
    score_matrix : np.ndarray
        Square probability matrix of shape ``(max_goals + 1, max_goals + 1)``
        where entry ``[i, j]`` approximates ``P(home=i, away=j)`` (with tail
        goals capped into the final index bucket).
    """

    prob_home: float
    prob_draw: float
    prob_away: float
    expected_home_goals: float
    expected_away_goals: float
    prob_over_25: float
    prob_btts: float
    score_matrix: np.ndarray


class MatchSimulator:
    """Vectorized Monte Carlo simulator using Bivariate Poisson goal processes.

    Parameters
    ----------
    n_simulations : int, default=10_000
        Number of independent Monte Carlo iterations per fixture.
    max_goals : int, default=8
        Upper goal cap bucketed into ``score_matrix`` indices ``0..max_goals``.
    seed : int | None, default=42
        Random seed initializing ``np.random.default_rng`` for reproducibility.
    """

    def __init__(
        self,
        n_simulations: int = 10_000,
        max_goals: int = 8,
        seed: int | None = 42,
    ) -> None:
        """Initialize simulator iteration count, scoreline cap, and RNG state."""
        if n_simulations < 1:
            raise ValueError(f"n_simulations must be >= 1, got {n_simulations}.")
        if max_goals < 1:
            raise ValueError(f"max_goals must be >= 1, got {max_goals}.")

        self.n_simulations = int(n_simulations)
        self.max_goals = int(max_goals)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _resolve_trivariate_rates(
        mu_home: np.ndarray,
        mu_away: np.ndarray,
        lambda_shared: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert marginal goal expectations into non-negative trivariate Poisson rates.

        Given marginal expectations ``mu_home = lambda_1 + lambda_3`` and
        ``mu_away = lambda_2 + lambda_3``, clamps ``lambda_3`` to
        ``min(lambda_shared, mu_home, mu_away)`` so team-specific Poisson rates
        remain strictly non-negative across low-scoring fixtures.
        """
        mu_h = np.asarray(mu_home, dtype=np.float64)
        mu_a = np.asarray(mu_away, dtype=np.float64)
        lam_3_raw = np.asarray(lambda_shared, dtype=np.float64)

        if np.any(mu_h < 0.0) or np.any(mu_a < 0.0):
            raise ValueError("Expected goal rates mu_home and mu_away must be non-negative.")
        if np.any(lam_3_raw < 0.0):
            raise ValueError("Shared covariance rate lambda_shared must be non-negative.")

        lam_3 = np.minimum(lam_3_raw, np.minimum(mu_h, mu_a))
        lam_1 = np.maximum(0.0, mu_h - lam_3)
        lam_2 = np.maximum(0.0, mu_a - lam_3)
        return lam_1, lam_2, lam_3

    def _draw_trivariate_samples(
        self,
        lam_1: np.ndarray,
        lam_2: np.ndarray,
        lam_3: np.ndarray,
        sample_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample paired goal counts ``(home_goals, away_goals)`` vectorially."""
        z1 = self.rng.poisson(lam=lam_1, size=sample_shape)
        z2 = self.rng.poisson(lam=lam_2, size=sample_shape)
        z3 = (
            self.rng.poisson(lam=lam_3, size=sample_shape)
            if np.any(lam_3 > 0.0)
            else np.zeros(sample_shape, dtype=np.int64)
        )
        return z1 + z3, z2 + z3

    def simulate_bivariate_poisson(
        self,
        mu_home: float,
        mu_away: float,
        lambda_shared: float = 0.0,
    ) -> SimulationResult:
        """Simulate a single fixture using the trivariate Bivariate Poisson model.

        Notes
        -----
        1/X/2 outcome probabilities are computed on **untruncated** simulated goal
        counts to preserve exact win/draw classification, whereas ``score_matrix``
        clips counts at ``self.max_goals`` so tail events remain mass-conserving.
        """
        lam_1, lam_2, lam_3 = self._resolve_trivariate_rates(
            np.array(mu_home, dtype=np.float64),
            np.array(mu_away, dtype=np.float64),
            np.array(lambda_shared, dtype=np.float64),
        )
        home_goals, away_goals = self._draw_trivariate_samples(
            lam_1=lam_1,
            lam_2=lam_2,
            lam_3=lam_3,
            sample_shape=(self.n_simulations,),
        )

        stride = self.max_goals + 1
        h_clip = np.clip(home_goals, 0, self.max_goals)
        a_clip = np.clip(away_goals, 0, self.max_goals)
        flat_counts = np.bincount(h_clip * stride + a_clip, minlength=stride * stride)
        score_matrix = (flat_counts / float(self.n_simulations)).reshape(stride, stride)

        return SimulationResult(
            prob_home=float(np.mean(home_goals > away_goals)),
            prob_draw=float(np.mean(home_goals == away_goals)),
            prob_away=float(np.mean(home_goals < away_goals)),
            expected_home_goals=float(np.mean(home_goals)),
            expected_away_goals=float(np.mean(away_goals)),
            prob_over_25=float(np.mean((home_goals + away_goals) >= 3)),
            prob_btts=float(np.mean((home_goals >= 1) & (away_goals >= 1))),
            score_matrix=score_matrix,
        )

    def simulate_bivariate_batch(
        self,
        mu_home: Sequence[float] | np.ndarray,
        mu_away: Sequence[float] | np.ndarray,
        lambda_shared: float | Sequence[float] | np.ndarray = 0.0,
    ) -> pd.DataFrame:
        """Vectorized Monte Carlo batch simulation across multiple fixtures."""
        mu_h = np.asarray(mu_home, dtype=np.float64)
        mu_a = np.asarray(mu_away, dtype=np.float64)
        if mu_h.ndim != 1 or mu_a.ndim != 1 or len(mu_h) != len(mu_a):
            raise ValueError("mu_home and mu_away must be 1D sequences of equal length.")

        n_matches = len(mu_h)
        if np.ndim(lambda_shared) == 0:
            lam_3_in = np.full(n_matches, float(lambda_shared), dtype=np.float64)
        else:
            lam_3_in = np.asarray(lambda_shared, dtype=np.float64)
            if lam_3_in.shape != (n_matches,):
                raise ValueError("lambda_shared array must match the length of mu_home.")

        lam_1, lam_2, lam_3 = self._resolve_trivariate_rates(mu_h, mu_a, lam_3_in)
        home_goals, away_goals = self._draw_trivariate_samples(
            lam_1=lam_1[:, None],
            lam_2=lam_2[:, None],
            lam_3=lam_3[:, None],
            sample_shape=(n_matches, self.n_simulations),
        )

        return pd.DataFrame(
            {
                "mu_home": mu_h,
                "mu_away": mu_a,
                "lambda_shared_eff": lam_3,
                "prob_home": np.mean(home_goals > away_goals, axis=1),
                "prob_draw": np.mean(home_goals == away_goals, axis=1),
                "prob_away": np.mean(home_goals < away_goals, axis=1),
                "expected_home_goals": np.mean(home_goals, axis=1),
                "expected_away_goals": np.mean(away_goals, axis=1),
                "prob_over_25": np.mean((home_goals + away_goals) >= 3, axis=1),
                "prob_btts": np.mean((home_goals >= 1) & (away_goals >= 1), axis=1),
            }
        )

    @staticmethod
    def elo_to_goal_rates(
        elo_diff: float | Sequence[float] | np.ndarray,
        base_goals_per_team: float = 1.30,
        elo_beta: float = 0.90,
        elo_scale: float = 400.0,
        max_rate: float = 4.50,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Translate signed Elo differentials into bounded expected goal rates.

        Applies symmetric log-linear scaling capped by ``max_rate`` to prevent
        unrealistic exponential goal inflation in extreme mismatches:

        ``mu_home = clip(base * exp(+beta * diff / scale), 1e-4, max_rate)``
        ``mu_away = clip(base * exp(-beta * diff / scale), 1e-4, max_rate)``
        """
        if base_goals_per_team <= 0.0:
            raise ValueError(f"base_goals_per_team must be positive, got {base_goals_per_team}.")
        if elo_beta < 0.0:
            raise ValueError(f"elo_beta must be non-negative, got {elo_beta}.")
        if elo_scale <= 0.0:
            raise ValueError(f"elo_scale must be positive, got {elo_scale}.")
        if max_rate <= 0.0:
            raise ValueError(f"max_rate must be positive, got {max_rate}.")

        diff_arr = np.asarray(elo_diff, dtype=np.float64)
        exponent = elo_beta * (diff_arr / float(elo_scale))
        mu_home = np.clip(float(base_goals_per_team) * np.exp(exponent), 1e-4, float(max_rate))
        mu_away = np.clip(float(base_goals_per_team) * np.exp(-exponent), 1e-4, float(max_rate))
        return mu_home, mu_away

    @staticmethod
    def blend_goal_rates(
        mu_home_elo: float | Sequence[float] | np.ndarray,
        mu_away_elo: float | Sequence[float] | np.ndarray,
        mu_home_xg: float | Sequence[float] | np.ndarray,
        mu_away_xg: float | Sequence[float] | np.ndarray,
        elo_weight: float = 0.65,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Combine Elo-implied and rolling-xG goal expectations via convex blending."""
        if not 0.0 <= elo_weight <= 1.0:
            raise ValueError(f"elo_weight must lie in [0.0, 1.0], got {elo_weight}.")

        w = float(elo_weight)
        mu_h = w * np.asarray(mu_home_elo, dtype=np.float64) + (1.0 - w) * np.asarray(
            mu_home_xg, dtype=np.float64
        )
        mu_a = w * np.asarray(mu_away_elo, dtype=np.float64) + (1.0 - w) * np.asarray(
            mu_away_xg, dtype=np.float64
        )
        return mu_h, mu_a

    def simulate_from_elo(
        self,
        home_elo: float,
        away_elo: float,
        lambda_shared: float = 0.20,
        is_neutral: bool = True,
        home_advantage: float = 0.0,
        base_goals_per_team: float = 1.30,
        elo_beta: float = 0.90,
        elo_scale: float = 400.0,
        max_rate: float = 4.50,
        elo_engine: DynamicEloRating | None = None,
    ) -> SimulationResult:
        """Simulate one matchup from pre-match Elo ratings via Bivariate Poisson."""
        eff_scale = elo_engine.scale if elo_engine is not None else elo_scale
        eff_hfa = (
            0.0
            if is_neutral
            else (elo_engine.home_advantage if elo_engine is not None else home_advantage)
        )
        eff_diff = (float(home_elo) + float(eff_hfa)) - float(away_elo)

        mu_h, mu_a = self.elo_to_goal_rates(
            eff_diff,
            base_goals_per_team=base_goals_per_team,
            elo_beta=elo_beta,
            elo_scale=eff_scale,
            max_rate=max_rate,
        )
        return self.simulate_bivariate_poisson(
            mu_home=float(mu_h),
            mu_away=float(mu_a),
            lambda_shared=lambda_shared,
        )

    def simulate_elo_batch(
        self,
        elo_diff: Sequence[float] | np.ndarray,
        lambda_shared: float | Sequence[float] | np.ndarray = 0.20,
        base_goals_per_team: float = 1.30,
        elo_beta: float = 0.90,
        elo_scale: float = 400.0,
        max_rate: float = 4.50,
    ) -> pd.DataFrame:
        """Vectorized batch simulation from effective signed Elo differentials."""
        mu_h, mu_a = self.elo_to_goal_rates(
            elo_diff=elo_diff,
            base_goals_per_team=base_goals_per_team,
            elo_beta=elo_beta,
            elo_scale=elo_scale,
            max_rate=max_rate,
        )
        return self.simulate_bivariate_batch(mu_h, mu_a, lambda_shared=lambda_shared)

    def simulate_hybrid_batch(
        self,
        elo_diff: Sequence[float] | np.ndarray,
        mu_home_xg: Sequence[float] | np.ndarray,
        mu_away_xg: Sequence[float] | np.ndarray,
        elo_weight: float = 0.65,
        lambda_shared: float | Sequence[float] | np.ndarray = 0.20,
        base_goals_per_team: float = 1.30,
        elo_beta: float = 0.90,
        elo_scale: float = 400.0,
        max_rate: float = 4.50,
    ) -> pd.DataFrame:
        """Vectorized batch simulation fusing Elo expectations with rolling-xG attack/defense rates."""
        mu_h_elo, mu_a_elo = self.elo_to_goal_rates(
            elo_diff=elo_diff,
            base_goals_per_team=base_goals_per_team,
            elo_beta=elo_beta,
            elo_scale=elo_scale,
            max_rate=max_rate,
        )
        mu_h, mu_a = self.blend_goal_rates(
            mu_home_elo=mu_h_elo,
            mu_away_elo=mu_a_elo,
            mu_home_xg=mu_home_xg,
            mu_away_xg=mu_away_xg,
            elo_weight=elo_weight,
        )
        return self.simulate_bivariate_batch(mu_h, mu_a, lambda_shared=lambda_shared)
