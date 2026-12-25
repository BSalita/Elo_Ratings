from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pyarrow.parquet as pq

import acbl_awards
from acbl_awards import (
    AWARD_COLORS,
    attach_award_totals,
    attach_session_awards,
    awards_covered_until,
    awards_from_club_event,
    awards_from_tournament_overalls,
    empty_awards,
    event_id_from_session_id,
    extract_club_awards_from_parquet,
    load_player_awards,
    pair_award_totals,
    pivot_award_totals,
    write_player_awards_sidecar,
)
from elo_common import is_numeric_column_name
from elo_session_common import summarize_acbl_sessions


def _award(
    session_id: str,
    player_id: str,
    mp_won: float,
    *,
    color: str = "Platinum",
    event_id: str | None = None,
    pair_ids: str = "",
) -> dict:
    return {
        "session_id": session_id,
        "event_id": event_id or event_id_from_session_id(session_id),
        "player_id": player_id,
        "pair_ids": pair_ids,
        "mp_color": color,
        "mp_won": mp_won,
    }


class AcblAwardTests(unittest.TestCase):
    def test_event_id_strips_trailing_session_number(self) -> None:
        self.assertEqual(event_id_from_session_id("NABC261-SILO-4"), "NABC261-SILO")
        self.assertEqual(event_id_from_session_id("2509101-271B-2"), "2509101-271B")
        self.assertEqual(event_id_from_session_id("1493280"), "1493280")

    def test_overalls_emit_one_row_per_player(self) -> None:
        rows = awards_from_tournament_overalls(
            "NABC261-SILO-4",
            [
                {
                    "mp_won": 26.32,
                    "mp_color": "Platinum",
                    "players": [1709925, 6811434],
                }
            ],
            event_id="NABC261-SILO",
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["player_id"] for row in rows}, {"1709925", "6811434"})
        self.assertEqual(rows[0]["pair_ids"], "1709925-6811434")
        self.assertEqual(rows[0]["event_id"], "NABC261-SILO")
        self.assertEqual(rows[0]["mp_won"], 26.32)

    def test_event_totals_use_max_not_session_sum(self) -> None:
        awards = pl.DataFrame(
            [
                _award("NABC261-SILO-1", "1709925", 2.57),
                _award("NABC261-SILO-2", "1709925", 2.57),
                _award("NABC261-SILO-3", "1709925", 3.86),
                _award("NABC261-SILO-4", "1709925", 26.32),
                _award("NABC261-NAIL-1", "1709925", 10.0),
            ]
        )
        totals = pivot_award_totals(awards, id_column="player_id")
        row = totals.filter(pl.col("player_id") == "1709925").row(0, named=True)
        self.assertEqual(row["Platinum"], 36.32)
        self.assertEqual(row["Gold"], 0.0)

    def test_session_grid_keeps_listed_award(self) -> None:
        awards = pl.DataFrame(
            [
                _award("NABC261-SILO-1", "1709925", 2.57),
                _award("NABC261-SILO-4", "1709925", 26.32),
            ]
        )
        detail = pl.DataFrame(
            {
                "Date": [datetime(2026, 3, 6), datetime(2026, 3, 7)],
                "Session": ["NABC261-SILO-1", "NABC261-SILO-4"],
                "Board": [1, 1],
            }
        )
        attached = attach_session_awards(detail, awards, player_id="1709925")
        self.assertEqual(attached["Platinum"].to_list(), [2.57, 26.32])

    def test_pair_totals_require_both_players(self) -> None:
        awards = pl.DataFrame(
            [
                _award("NABC261-SILO-4", "1709925", 26.32, pair_ids="1709925-6811434"),
                _award("NABC261-SILO-4", "6811434", 26.32, pair_ids="1709925-6811434"),
                _award("NABC261-NAIL-1", "1709925", 10.0, pair_ids="111-1709925"),
            ]
        )
        totals = pair_award_totals(awards, ["1709925-6811434"])
        row = totals.row(0, named=True)
        self.assertEqual(row["Pair_IDs"], "1709925-6811434")
        self.assertEqual(row["Platinum"], 26.32)

    def test_leaderboard_inserts_colors_after_masterpoints(self) -> None:
        leaderboard = pl.DataFrame(
            {
                "Player_ID": ["1709925"],
                "Player_Name": ["Silverman"],
                "MasterPoints": [8000],
                "MasterPoint_Rank": [1],
                "Sessions_Played": [20],
            }
        )
        awards = pl.DataFrame([_award("NABC261-SILO-4", "1709925", 26.32)])
        attached = attach_award_totals(
            leaderboard,
            awards,
            rating_type="Players",
            session_ids=["NABC261-SILO-4"],
        )
        self.assertEqual(
            attached.columns[attached.columns.index("MasterPoint_Rank") + 1 : attached.columns.index("MasterPoint_Rank") + 5],
            list(AWARD_COLORS),
        )
        self.assertEqual(attached["Platinum"][0], 26.32)

    def test_filtered_sessions_exclude_other_events(self) -> None:
        leaderboard = pl.DataFrame({"Player_ID": ["1709925"], "MasterPoints": [1]})
        awards = pl.DataFrame(
            [
                _award("NABC261-SILO-4", "1709925", 26.32),
                _award("NABC261-NAIL-1", "1709925", 10.0),
            ]
        )
        attached = attach_award_totals(
            leaderboard,
            awards,
            rating_type="Players",
            session_ids=["NABC261-SILO-4"],
        )
        self.assertEqual(attached["Platinum"][0], 26.32)

    def test_empty_awards_still_add_zero_columns(self) -> None:
        leaderboard = pl.DataFrame({"Player_ID": ["1"], "MasterPoints": [10]})
        attached = attach_award_totals(leaderboard, empty_awards(), rating_type="Players")
        self.assertEqual(attached["Platinum"][0], 0.0)
        self.assertTrue(all(color in attached.columns for color in AWARD_COLORS))

    def test_sidecar_round_trip(self) -> None:
        awards = pl.DataFrame([_award("NABC261-SILO-4", "1709925", 26.32)])
        with tempfile.TemporaryDirectory() as tmp:
            path = write_player_awards_sidecar(
                awards, Path(tmp) / "acbl_tournament_player_awards.parquet"
            )
            loaded = load_player_awards(Path(tmp), "tournament")
            self.assertEqual(path.name, "acbl_tournament_player_awards.parquet")
            self.assertEqual(loaded["mp_won"][0], 26.32)

    def test_award_colors_sort_numerically(self) -> None:
        for color in AWARD_COLORS:
            self.assertTrue(is_numeric_column_name(color))

    def test_session_summary_keeps_award_columns(self) -> None:
        detail = pl.DataFrame(
            {
                "Date": [datetime(2026, 3, 6), datetime(2026, 3, 6)],
                "Session": ["NABC261-SILO-4", "NABC261-SILO-4"],
                "Board": [1, 2],
                "Platinum": [26.32, 26.32],
                "Gold": [0.0, 0.0],
                "Red": [0.0, 0.0],
                "Black": [0.0, 0.0],
            }
        )
        summary = summarize_acbl_sessions(detail, "Tournament")
        self.assertEqual(summary["Platinum"][0], 26.32)
        self.assertEqual(
            summary.columns[-5:],
            ["Platinum", "Gold", "Red", "Black", "Results_URL"],
        )


def _club_tables(folder: Path) -> None:
    """One club game: ACBL's number is 900, that of its results page 70."""
    tables = {
        "pigment": {"award_id": ["a1", "a2", "a3"], "amount": ["1.50", "0.40", "0.30"], "color": ["Black", "red", "Black"]},
        "awards_score": {"id": ["a1", "a2"], "player_id": ["p1", "p1"]},
        "awards": {"id": ["a3"], "player_id": ["p2"]},
        "players": {"id": ["p1", "p2"], "id_number": ["1111111", "2222222"], "pair_summary_id": ["s1", "s1"]},
        "pair_summaries": {"id": ["s1"], "section_id": ["c1"]},
        "sections": {"id": ["c1"], "session_id": ["900"]},
        "sessions": {"id": ["900"], "event_id": ["70"]},
    }
    for name, columns in tables.items():
        pl.DataFrame(columns).write_parquet(folder / f"{name}.parquet")


class MadeAnewTests(unittest.TestCase):
    """u.bat asks for a new club file before each copy; without that step the points stopped in August 2026."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        _club_tables(self.folder)
        self.file = self.folder / "acbl_club_player_awards.parquet"
        for table in self.folder.glob("*.parquet"):
            os.utime(table, (2000, 2000))

    def _run(self, *more: str) -> None:
        with patch.object(acbl_awards, "club_results_parquet_search_paths", return_value=[self.folder]):
            acbl_awards.main(["--club", "--if-stale", "--out-dir", str(self.folder), *more])

    def test_made_when_missing_or_older_than_a_club_table(self) -> None:
        self._run("--dry-run")
        self.assertFalse(self.file.exists())
        self._run()
        self.assertEqual(pl.read_parquet(self.file).height, 3)
        os.utime(self.file, (3000, 3000))
        self._run()
        self.assertEqual(self.file.stat().st_mtime, 3000)
        os.utime(self.folder / "sessions.parquet", (4000, 4000))
        self._run()
        self.assertGreater(self.file.stat().st_mtime, 4000)

    def test_a_run_that_fails_leaves_the_file_as_it_was(self) -> None:
        self.file.write_text("yesterday's")
        os.utime(self.file, (1000, 1000))
        with patch.object(pl.DataFrame, "write_parquet", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self._run()
        self.assertEqual((self.file.read_text(), self.file.stat().st_mtime), ("yesterday's", 1000))

    def test_the_copy_asks_for_it_first(self) -> None:
        steps = (Path(acbl_awards.__file__).parent / "u.bat").read_text(encoding="utf-8")
        self.assertIn('acbl_awards.py" --club --if-stale', steps)
        self.assertLess(steps.index("acbl_awards.py"), steps.index('xcopy "%acbl_source%'))


class ClubSessionNumberTests(unittest.TestCase):
    """A club game's ACBL number (session 900) and the number of its results page (event 70) differ."""

    def test_the_sidecar_has_both_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _club_tables(Path(tmp))
            awards = extract_club_awards_from_parquet(Path(tmp)).sort("player_id", "mp_color")
        self.assertEqual(awards.select("session_id", "event_id", "player_id", "mp_color", "mp_won").rows(), [
            ("900", "70", "1111111", "Black", 1.5),
            ("900", "70", "1111111", "Red", 0.4),
            ("900", "70", "2222222", "Black", 0.3),
        ])
        # The service looks the points up by ACBL's number, as the rating file has it.
        shown = attach_award_totals(pl.DataFrame({"Player_ID": ["1111111"]}), awards, rating_type="Players", session_ids=["900"])
        self.assertEqual((shown["Black"][0], shown["Red"][0]), (1.5, 0.4))

    def test_a_result_page_read_directly(self) -> None:
        player = {"id_number": "1111111", "awards_score": [{"pigment": [{"color": "Black", "amount": "1.50"}]}]}
        event = {"id": 70, "sessions": [{"id": 900, "sections": [{"pair_summaries": [{"players": [player]}]}]}]}
        self.assertEqual([(row["session_id"], row["event_id"]) for row in awards_from_club_event(event)], [("900", "70")])


class LastCoveredDayTests(unittest.TestCase):
    def test_the_day_of_the_last_game_with_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_player_awards_sidecar(
                pl.DataFrame([_award("901", "1", 0.5, color="Black"), _award("902", "2", 0.5, color="Black")]),
                Path(tmp) / "acbl_club_player_awards.parquet")
            days = pl.LazyFrame({"session_id": [901, 902, 903], "Date": [datetime(2026, 8, day) for day in (11, 12, 13)]})
            self.assertEqual(awards_covered_until(Path(tmp), "club", days), date(2026, 8, 12))

    def test_no_zero_for_points_that_are_only_missing(self) -> None:
        leaderboard = pl.DataFrame({"Player_ID": ["1", "2"]})
        awards = pl.DataFrame([_award("901", "1", 0.5, color="Black")])
        whole = attach_award_totals(leaderboard, awards, rating_type="Players", complete=True)
        self.assertEqual((whole["Black"].to_list(), whole["Gold"].to_list()), ([0.5, 0.0], [0.0, 0.0]))
        partly = attach_award_totals(leaderboard, awards, rating_type="Players", complete=False)
        self.assertEqual((partly["Black"].to_list(), partly["Gold"].to_list()), ([0.5, None], [0.0, None]))
        nothing = attach_award_totals(leaderboard, awards, rating_type="Players", session_ids=["950"], complete=False)
        self.assertEqual(nothing["Black"].to_list(), [None, None])

    def test_sessions_after_that_day_are_empty(self) -> None:
        detail = pl.DataFrame({"Date": [datetime(2026, 8, day) for day in (11, 12, 13)], "Session": [901, 902, 903]})
        awards = pl.DataFrame([_award("901", "1", 0.5, color="Black")])
        shown = attach_session_awards(detail, awards, player_id="1", covered_until=date(2026, 8, 12))
        self.assertEqual((shown["Black"].to_list(), shown["Gold"].to_list()), ([0.5, 0.0, None], [0.0, 0.0, None]))
        self.assertEqual(attach_session_awards(detail, empty_awards(), player_id="1")["Black"].to_list(), [None] * 3)


class SidecarOrderTests(unittest.TestCase):
    def test_sorted_by_player_in_small_groups(self) -> None:
        awards = pl.DataFrame([_award("901", "3", 1.0), _award("901", "1", 1.0), _award("901", "2", 1.0)])
        many = pl.concat([awards] * 40_000)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_player_awards_sidecar(many, Path(tmp) / "acbl_club_player_awards.parquet")
            self.assertTrue(pl.read_parquet(path)["player_id"].is_sorted())
            with pq.ParquetFile(path) as file:
                self.assertEqual(file.num_row_groups, 3)


if __name__ == "__main__":
    unittest.main()
