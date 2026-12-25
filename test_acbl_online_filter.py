"""Game type: "Online Only" means ACBL's flag is true. A game without a flag was played at the table."""

import datetime
import unittest
from unittest.mock import patch

import duckdb
import polars as pl

import acbl_api_server as api

ONLINE = {"All": {"flag true", "flag false", "no flag"}, "Local Only": {"flag false", "no flag"}, "Online Only": {"flag true"}}


def _frame() -> pl.DataFrame:
    columns: dict = {
        "Date": [datetime.datetime(2022, 5, day) for day in (1, 2, 3)],
        "session_id": ["flag true", "flag false", "no flag"],
        "Board": [1, 1, 1],
        "Pct_NS": [0.5, 0.5, 0.5],
        "is_virtual_game": [True, False, None],
        "strata_bucket": ["open"] * 3,
    }
    for number, seat in enumerate("NESW", start=1):
        columns[f"Player_ID_{seat}"] = [number] * 3
        columns[f"Player_Name_{seat}"] = [f"Player {number}"] * 3
        columns[f"Elo_R_{seat}"] = [1500.0] * 3
    return pl.DataFrame(columns)


class OnlineFilterTests(unittest.TestCase):
    def test_leaderboard_and_sql(self) -> None:
        frame = _frame()
        for choice, expected in ONLINE.items():
            where = " AND ".join(api._self_filter_sql_clauses(frame, None, choice, "All"))
            con = duckdb.connect()
            con.register("boards", frame.to_arrow())
            self.assertEqual({row[0] for row in con.execute(f"SELECT session_id FROM boards WHERE {where}").fetchall()},
                             expected, choice)
            con.close()

    def test_the_other_event_types_columns(self) -> None:
        for choice, expected in ONLINE.items():
            table = api._apply_crossover_filters(_frame().lazy(), None, choice, "All").collect()
            self.assertEqual(set(table["session_id"]), expected, choice)

    def test_session_history(self) -> None:
        frame = _frame()
        for choice, expected in ONLINE.items():
            with patch.object(api, "_load_full_frame", lambda name: frame), \
                    patch.object(api, "load_elo_ratings_schema_map", lambda name: frame.schema), \
                    patch.object(api, "_attach_detail_awards", lambda detail, **kwargs: detail), \
                    patch.object(api, "_award_note", lambda name: {}):
                answer = api.acbl_detail(
                    club_or_tournament="club", rating_type="Players", elo_rating_type="Current Rating (End of Session)",
                    date_from=None, online_filter=choice, strata="All", player_id="1", pair_ids=None, platinum_events=False)
            self.assertEqual({row["Session"] for row in answer["rows"]}, expected, choice)


if __name__ == "__main__":
    unittest.main()
