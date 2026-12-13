"""Offline-safe unit tests for ``src/data/loaders.py``."""

from __future__ import annotations

import unittest
from pathlib import Path

from pandas.api.types import is_numeric_dtype

from src.data.loaders import load_fbref, load_nfl, load_statsbomb_matches

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
HAS_FBREF_CACHE = (RAW_DIR / "fbref" / "fbref_la_liga_2023-2024.csv").exists()
HAS_SB_CACHE = (RAW_DIR / "statsbomb" / "sb_matches_43_106.parquet").exists()
HAS_NFL_CACHE = (RAW_DIR / "nfl" / "nfl_pbp_2023.parquet").exists()


class TestLoaders(unittest.TestCase):
    """Verify cached ingestion schemas and defensive rejection of invalid inputs."""

    @unittest.skipUnless(HAS_FBREF_CACHE, "FBref local CSV cache not present offline.")
    def test_fbref_valid_data(self) -> None:
        """Test the happy path for cached FBref table schema and numeric types."""
        df_fbref = load_fbref("La Liga", "2023-2024")
        self.assertIsNotNone(df_fbref, "FBref DataFrame returned None.")
        self.assertFalse(df_fbref.empty, "FBref DataFrame is empty.")

        expected_cols = ["Squad", "Age", "Poss", "Performance_Gls", "Performance_Ast"]
        for col in expected_cols:
            self.assertIn(col, df_fbref.columns, f"FBref missing column: {col}")
        self.assertTrue(is_numeric_dtype(df_fbref["Age"]), "FBref 'Age' should be numeric.")

    def test_fbref_invalid_input(self) -> None:
        """Test graceful failure on unsupported FBref league names."""
        df_invalid = load_fbref("Fake League Name", "2023-2024")
        self.assertIsNone(df_invalid, "FBref should return None for unsupported leagues.")

    @unittest.skipUnless(HAS_SB_CACHE, "StatsBomb local parquet cache not present offline.")
    def test_statsbomb_valid_data(self) -> None:
        """Test structural integrity of cached StatsBomb match data."""
        df_sb = load_statsbomb_matches(43, 106)
        self.assertIsNotNone(df_sb, "StatsBomb DataFrame returned None.")
        self.assertFalse(df_sb.empty, "StatsBomb DataFrame is empty.")

        expected_cols = [
            "match_id",
            "match_date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ]
        for col in expected_cols:
            self.assertIn(col, df_sb.columns, f"StatsBomb missing column: {col}")

    @unittest.skipUnless(HAS_NFL_CACHE, "NFL 2023 PBP local parquet cache not present offline.")
    def test_nfl_valid_data(self) -> None:
        """Test structural integrity of cached NFL play-by-play data."""
        df_nfl = load_nfl([2023], "pbp")
        self.assertIsNotNone(df_nfl, "NFL DataFrame returned None.")
        self.assertFalse(df_nfl.empty, "NFL DataFrame is empty.")

        expected_cols = ["play_id", "game_id", "season", "posteam"]
        for col in expected_cols:
            self.assertIn(col, df_nfl.columns, f"NFL missing column: {col}")

    def test_nfl_invalid_data_type(self) -> None:
        """Test that the NFL loader rejects unsupported data_type strings."""
        df_invalid = load_nfl([2023], "fake_data_type")
        self.assertIsNone(df_invalid, "NFL should return None for unsupported data types.")


if __name__ == "__main__":
    unittest.main()
