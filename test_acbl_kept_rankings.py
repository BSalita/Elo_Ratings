"""A list, a search, another length or another skill gate is answered from the whole ranking that somebody asked for before."""

from __future__ import annotations

import os
import pathlib
import tempfile
import threading
import time
import unittest
from datetime import datetime
from unittest.mock import patch

import polars as pl
import requests
import uvicorn

import acbl_api_server as server
import acbl_shadows
from elo_favorites import load_favorites, vetted_prompt_sql
from test_acbl_quality_metrics import _quality_fixture

TABLES = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel")


def _boards() -> pl.DataFrame:
    """Eight tables with four players each, who play their cards differently well from table to table."""
    return pl.concat([
        _quality_fixture().with_columns(
            *[pl.lit(str(10 * table + seat)).alias(f"Player_ID_{direction}") for seat, direction in enumerate("NESW", 1)],
            *[pl.lit(f"{direction} {name}").alias(f"Player_Name_{direction}") for direction in "NESW"],
            *[pl.lit(1500.0 + 7 * table % 11 + seat).alias(f"Elo_R_{direction}") for seat, direction in enumerate("NESW", 1)],
            pl.lit(1500.0 + 5 * table % 9).alias("Elo_R_NS"),
            pl.col("DD_Tricks_Diff") - table % 5,
            pl.lit(f"session-{table}").alias("session_id"),
            pl.lit(0.5).alias("Pct_NS"), pl.lit(False).alias("is_virtual_game"), pl.lit("open").alias("strata_bucket"),
            pl.lit(1, dtype=pl.Int64).alias("Pair_Number_NS"), pl.lit(2, dtype=pl.Int64).alias("Pair_Number_EW"),
        )
        for table, name in enumerate(TABLES)
    ])


class KeptRankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._uvicorn = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="warning"))
        cls._thread = threading.Thread(target=cls._uvicorn.run, daemon=True)
        cls._thread.start()
        while not cls._uvicorn.started:
            time.sleep(0.05)
        cls.url = "http://127.0.0.1:%d/acbl/" % cls._uvicorn.servers[0].sockets[0].getsockname()[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._uvicorn.should_exit = True
        cls._thread.join(10)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self.boards = root / "acbl_club_elo_ratings.parquet"
        _boards().write_parquet(self.boards)
        _boards().write_parquet(root / "acbl_tournament_elo_ratings.parquet")  # for the columns about the other event type
        self.scans = 0
        prepare = server._prepare_self_view

        def spy(*args, **kwargs):
            self.scans += 1
            return prepare(*args, **kwargs)

        self._patches = [patch.object(server, "DATA_ROOT", root), patch.object(server, "_prepare_self_view", spy),
                         patch.object(server, "ACBL_RECENT_BOARD_RESULTS", str(root / "none.parquet"))]
        for each in self._patches:
            each.start()
        self._forget_frames()

    def tearDown(self) -> None:
        for each in self._patches:
            each.stop()
        self._forget_frames()
        self._tmp.cleanup()

    @staticmethod
    def _forget_frames() -> None:
        server._reset_duckdb_connection()
        for cache in (server._SCHEMA_CACHE, server._FRAME_CACHE, server._ARROW_CACHE, server._FRAME_CACHE_TIMES):
            cache.clear()

    @staticmethod
    def _choices(choices: dict) -> dict:
        return {"club_or_tournament": "club", "rating_type": "Players", "min_sessions": 1, "min_skill_z": -99, **choices}

    def _ask(self, timeout: float = 60, **choices) -> dict:
        answer = requests.get(self.url + "report", params=self._choices(choices), timeout=timeout)
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def _rows_of_the_sql(self, **choices) -> list[dict]:
        """The same list as the chat tools get it: the prepared SQL with its own skill gate and its own length."""
        choices = self._choices(choices)
        sql = vetted_prompt_sql(load_favorites("acbl"), f"Top_{choices['rating_type']}")
        answer = requests.post(self.url + "sql", params=choices, json={"sql": sql}, timeout=60)
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()["rows"]

    def test_a_list_asked_before_does_not_wait(self) -> None:
        first = self._ask()
        self.assertEqual(len(first["rows"]), 4 * len(TABLES))
        with server._REPORT_LOCK:  # somebody's long question is running
            again = self._ask(timeout=5)
        self.assertEqual(again["rows"], first["rows"])
        self.assertEqual((first["perf"]["source"], again["perf"]["source"]), ("local", "kept ranking"))
        self.assertEqual(self.scans, 1)

    def test_a_search_looks_through_the_whole_ranking_that_is_there(self) -> None:
        everyone = {row["Player_ID"]: row for row in self._ask()["rows"]}
        self._forget_frames()
        server._KEPT_RANKINGS.clear()
        page = self._ask(min_skill_z=0.1, top_n=2)["rows"]
        hidden = min((row for row in everyone.values() if row["Skill_Z"] is not None), key=lambda row: row["Skill_Z"])
        self.assertLess(hidden["Skill_Z"], 0.1)
        with server._REPORT_LOCK:
            found = self._ask(timeout=5, min_skill_z=None, top_n=2, player_number=hidden["Player_ID"])
            by_name = self._ask(timeout=5, min_skill_z=None, player_name="Dogwood")
            above_the_gate = self._ask(timeout=5, min_skill_z=0.1, player_number=hidden["Player_ID"])
        self.assertEqual((len(page), found["rows"], above_the_gate["rows"]), (2, [hidden], []))
        self.assertEqual([row["Player_ID"] for row in by_name["rows"]],
                         sorted(("31", "32", "33", "34"), key=lambda number: everyone[number]["Player_Elo_Rank"]))
        self.assertEqual(self.scans, 2)

    def test_every_gate_and_length_gives_the_rows_of_the_sql(self) -> None:
        for rating_type in ("Players", "Pairs"):
            everyone = self._ask(rating_type=rating_type)["rows"]
            shown = sorted({row["Skill_Z"] for row in everyone} - {None})
            self.assertGreater(len(shown), 3)
            scans = self.scans
            for gate in (-99, -90, *shown, 4.9):  # a shown value may be rounded up or down: the exact one decides
                for top_n in (3, 100):
                    with self.subTest(rating_type=rating_type, gate=gate, top_n=top_n):
                        rows = self._ask(rating_type=rating_type, min_skill_z=gate, top_n=top_n)["rows"]
                        expected = self._rows_of_the_sql(rating_type=rating_type, min_skill_z=gate, top_n=top_n)
                        expected = [{name: row[name] for name in row if name not in acbl_shadows.POOL_COLUMNS} for row in expected]
                        self.assertEqual([{name: row[name] for name in line} for row, line in zip(rows, expected, strict=True)], expected)
                        self.assertTrue(all(server._EXACT_SKILL not in row for row in rows))
                        scans += 1  # the SQL's own
            self.assertEqual(self.scans, scans)

    def test_another_choice_and_a_new_file_are_worked_out(self) -> None:
        self._ask()
        self._ask(rating_method="Avg")
        self.assertEqual(self.scans, 2)
        os.utime(self.boards, (time.time() + 60, time.time() + 60))
        self._ask()
        self.assertEqual(self.scans, 3)
        self._ask(date_range="Last 1 year")
        self._ask(date_range="Last 1 year")
        self.assertEqual(self.scans, 4)
        with patch("elo_filter_common.datetime", wraps=datetime) as later:
            later.now.return_value = datetime(2030, 1, 1)
            self._ask(date_range="Last 1 year")
        self.assertEqual(self.scans, 5)

    def test_two_who_ask_at_once_get_one_ranking(self) -> None:
        answers: list[dict] = []
        with server._REPORT_LOCK:
            both = [threading.Thread(target=lambda choices=choices: answers.append(self._ask(**choices)), daemon=True)
                    for choices in ({}, {"player_number": "12"})]
            for one in both:
                one.start()
            time.sleep(0.5)
        for one in both:
            one.join(60)
        self.assertEqual(sorted(len(answer["rows"]) for answer in answers), [1, 4 * len(TABLES)])
        self.assertEqual(self.scans, 1)

    def test_a_long_ranking_gives_the_other_columns_only_to_the_rows_shown(self) -> None:
        questions = ({"top_n": 5}, {"player_name": "Dogwood"}, {"foresight": "true", "min_skill_z": 0.1, "top_n": 3},
                     {"rating_type": "Pairs", "min_skill_z": 0.1, "top_n": 2}, {"rating_type": "Pairs", "player_number": "12"},
                     {"min_skill_z": 4.9})
        short = [self._ask(**question)["rows"] for question in questions]
        server._KEPT_RANKINGS.clear()
        lengths: list[int] = []
        attach = server._attach_award_columns

        def spy(rows, **choices):
            lengths.append(rows.height)
            return attach(rows, **choices)

        with patch.object(server, "MAX_KEPT_RANKING_ROWS", 3), patch.object(server, "_attach_award_columns", spy):
            long = [self._ask(**question)["rows"] for question in questions]
        self.assertEqual(long, short)
        self.assertEqual(lengths, [5, 4, 3, 2, 1, 0])

    def test_only_a_few_rankings_are_kept_and_no_large_ones(self) -> None:
        with patch.object(server, "MAX_KEPT_RANKING_ROWS", 3):
            self._ask()
            self._ask()
        self.assertEqual(self.scans, 2)
        server._KEPT_RANKINGS.clear()
        with patch.object(server, "MAX_KEPT_RANKINGS", 2):
            for method in ("Latest", "Avg", "Latest", "Max"):  # the ranking asked for most lately stays
                self._ask(rating_method=method)
        self.assertEqual([dict(choices)["rating_method"] for _, choices in server._KEPT_RANKINGS], ["Latest", "Max"])
        wrong = requests.get(self.url + "report", params={"club_or_tournament": "club", "rating_type": "Pairs",
                                                          "elo_rating_type": "Expected Rating"}, timeout=60)
        self.assertEqual((wrong.status_code, len(server._KEPT_RANKINGS)), (422, 2))


if __name__ == "__main__":
    unittest.main()
