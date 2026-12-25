"""The FFBridge page itself, run by Streamlit's test runner: its ranking, the cards above it and the search."""
from __future__ import annotations

import re
import unittest
from unittest.mock import patch

import polars as pl
from streamlit.testing.v1 import AppTest

import streamlit_app_ffbridge_elo_ratings as app


def _page() -> None:
    import streamlit_app_ffbridge_elo_ratings

    streamlit_app_ffbridge_elo_ratings.main()


def _results() -> pl.DataFrame:
    """300 couples of players with 60 games each, and one couple with 10 games and a very high rating.

    Handicap results exist for the first 40 couples only.
    """
    rows = []
    for couple in range(301):
        few = couple == 300
        first, second = str(2 * couple + 1), str(2 * couple + 2)
        first_name = "Zoe Lastplace" if couple == 299 else f"Player {int(first):03d}"
        for game in range(10 if few else 60):
            # The rating falls from game to game, so the average rating is above the latest one.
            elo = 3100.0 if few else 1900.0 - couple - game
            handicap = elo + 50 if couple < 40 else None
            rows.append({
                "date": f"2026-{1 + game // 28:02d}-{1 + game % 28:02d}",
                "tournament_id": str(1000 + game), "tournament_name": "Game", "series_id": 3, "team_id": f"{couple}",
                "club_code": "1", "club_name": "Club",
                "player1_id": first, "player1_name": first_name,
                "player2_id": second, "player2_name": f"Player {int(second):03d}",
                "pair_id": f"{first}_{second}", "pair_name": f"{first_name} - Player {int(second):03d}",
                "player1_scratch_elo_after": elo, "player2_scratch_elo_after": elo - 0.4,
                "player1_handicap_elo_after": handicap, "player2_handicap_elo_after": handicap,
                "scratch_pair_elo": elo, "handicap_pair_elo": handicap,
                "National_Scratch_Pct": 50.0, "National_Handicap_Pct": None if handicap is None else 52.0,
                "Club_Scratch_Pct": None, "Club_Handicap_Pct": None,
                "iv_bonus": 0.0, "score_status": "official",
            })
    return pl.DataFrame(rows, infer_schema_length=None, schema_overrides={
        "Club_Scratch_Pct": pl.Float64, "Club_Handicap_Pct": pl.Float64})


class FfbridgePageTests(unittest.TestCase):
    def setUp(self) -> None:
        dataset = {"results_df": _results(), "processing_stats": {}, "built_at": None}
        no_quality = {"status": "unavailable", "reason": "test", "cutoff": None}
        for name, stand_in in {
            "_fetch_tournament_list_resilient": lambda *_args, **_kwargs: ([{"id": "1000"}], "disk"),
            "_elo_files_unusable": lambda *_args: "",
            "_newest_persisted_age_hours": lambda *_args: 1.0,
            "_needs_elo_rebuild": lambda *_args: (False, ""),
            "_persisted_built_at": lambda *_args: None,
            "load_ffbridge_elo_dataset": lambda *_args: dataset,
            "_load_quality_sidecars": lambda: (None, None, no_quality),
            "_cached_filtered_quality_sidecars": lambda _results: (None, None, no_quality),
        }.items():
            patched = patch.object(app, name, stand_in, create=name == "_elo_files_unusable")
            patched.start()
            self.addCleanup(patched.stop)

    def _open(self, rating_type: str = "Players", score: str = "Scratch") -> AppTest:
        page = AppTest.from_function(_page, default_timeout=120)
        page.session_state["elo_rating_type"] = rating_type
        page.session_state["elo_score_type"] = score
        page.run()
        self.assertEqual([error.value for error in page.exception], [])
        return page

    @staticmethod
    def _cards(page: AppTest) -> dict[str, float]:
        cards = {}
        for box in page.markdown:
            found = re.search(r"<small>([^<]+)</small><br><span[^>]*>([\d.]+)<", box.value)
            if found:
                cards[found[1]] = float(found[2])
        return cards

    def _check(self, rating_type: str, score: str, places: int, column: str) -> None:
        page = self._open(rating_type, score)
        shown = page.session_state["display_df"]
        cards = self._cards(page)
        one = "Players" if rating_type == "Players" else "Pairs"
        best = "Highest Elo" if rating_type == "Players" else "Highest Pair Elo"
        self.assertEqual(shown["Rank"].to_list(), list(range(1, min(places, 250) + 1)))
        self.assertEqual(cards[f"Active {one}"], places)
        self.assertEqual(cards[best], shown[column].max())
        self.assertEqual(cards[best], shown[column][0])

    def test_the_cards_describe_the_players_on_the_list(self) -> None:
        self._check("Players", "Scratch", 602, "Player_Elo")

    def test_the_cards_describe_the_handicap_list(self) -> None:
        self._check("Players", "Handicap", 80, "HC_Player_Elo")

    def test_the_cards_describe_the_pairs_on_the_list(self) -> None:
        self._check("Pairs", "Scratch", 301, "Pair_Elo")
        self._check("Pairs", "Handicap", 40, "HC_Pair_Elo")

    def test_a_search_looks_through_the_whole_ranking(self) -> None:
        for rating_type, column, found in (("Players", "Player_ID", "599"), ("Pairs", "Pair_ID", "599_600")):
            page = self._open(rating_type)
            page.text_input(key="elo_player_query").set_value("Zoe Lastplace").run()
            self.assertEqual([error.value for error in page.exception], [])
            shown = page.session_state["display_df"]
            self.assertEqual(shown[column].to_list(), [found])
            self.assertGreater(shown["Rank"][0], 250)


if __name__ == "__main__":
    unittest.main()
