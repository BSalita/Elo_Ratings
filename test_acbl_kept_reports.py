"""A list that was asked before comes at once, also while another question is running."""

from __future__ import annotations

import os
import pathlib
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import polars as pl
import requests
import uvicorn

import acbl_api_server as server
from test_acbl_quality_metrics import _quality_fixture


class KeptReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._uvicorn = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="warning"))
        cls._thread = threading.Thread(target=cls._uvicorn.run, daemon=True)
        cls._thread.start()
        while not cls._uvicorn.started:
            time.sleep(0.05)
        cls.url = "http://127.0.0.1:%d/acbl/report" % cls._uvicorn.servers[0].sockets[0].getsockname()[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._uvicorn.should_exit = True
        cls._thread.join(10)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self.boards = root / "acbl_club_elo_ratings.parquet"
        boards = _quality_fixture().with_columns(
            pl.lit(0.5).alias("Pct_NS"), pl.lit(False).alias("is_virtual_game"), pl.lit("open").alias("strata_bucket"),
            pl.lit(1, dtype=pl.Int64).alias("Pair_Number_NS"), pl.lit(2, dtype=pl.Int64).alias("Pair_Number_EW"),
        )
        boards.write_parquet(self.boards)
        boards.write_parquet(root / "acbl_tournament_elo_ratings.parquet")  # for the columns about the other event type
        self.made: list[str] = []
        run_favorite = server.run_favorite

        def spy(con, favorites, prompt_id, meta):
            self.made.append(prompt_id)
            return run_favorite(con, favorites, prompt_id, meta)

        self._patches = [patch.object(server, "DATA_ROOT", root), patch.object(server, "run_favorite", spy)]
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

    def _ask(self, timeout: float = 60, **choices) -> dict:
        question = {"club_or_tournament": "club", "rating_type": "Players", "min_sessions": 1, "min_skill_z": -99, **choices}
        answer = requests.get(self.url, params=question, timeout=timeout)
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def test_a_list_asked_before_does_not_wait(self) -> None:
        first = self._ask()
        self.assertEqual(len(first["rows"]), 4)
        with server._REPORT_LOCK:  # somebody's long question is running
            again = self._ask(timeout=5)
        self.assertEqual((again["rows"], again["started_at"]), (first["rows"], first["started_at"]))
        self.assertEqual((first["perf"]["source"], again["perf"]["source"]), ("local", "kept answer"))
        self.assertEqual(len(self.made), 1)

    def test_another_choice_and_a_new_file_are_worked_out(self) -> None:
        self._ask()
        self._ask(top_n=2)
        self.assertEqual(len(self.made), 2)
        os.utime(self.boards, (time.time() + 60, time.time() + 60))
        self._ask()
        self.assertEqual(len(self.made), 3)
        self._ask(date_range="Last 1 year")
        with patch.object(server, "date", wraps=server.date) as tomorrow:
            tomorrow.today.return_value = server.date(2030, 1, 1)
            self._ask(date_range="Last 1 year")
        self.assertEqual(len(self.made), 5)

    def test_two_who_ask_at_once_get_one_list(self) -> None:
        answers: list[dict] = []
        with server._REPORT_LOCK:
            both = [threading.Thread(target=lambda: answers.append(self._ask()), daemon=True) for _ in range(2)]
            for one in both:
                one.start()
            time.sleep(0.5)
        for one in both:
            one.join(60)
        self.assertEqual([len(answer["rows"]) for answer in answers], [4, 4])
        self.assertEqual(len(self.made), 1)

    def test_only_a_few_short_lists_are_kept_and_no_mistakes(self) -> None:
        with patch.object(server, "MAX_KEPT_REPORT_ROWS", 3):
            self._ask()
            self._ask()
        self.assertEqual(len(self.made), 2)
        server._KEPT_REPORTS.clear()
        with patch.object(server, "MAX_KEPT_REPORTS", 2):
            for top_n in (1, 2, 1, 3):  # the list asked for most lately stays
                self._ask(top_n=top_n)
        self.assertEqual([len(kept["answer"]["rows"]) for kept in server._KEPT_REPORTS.values()], [1, 3])
        wrong = requests.get(self.url, params={"club_or_tournament": "club", "rating_type": "Pairs",
                                               "elo_rating_type": "Expected Rating"}, timeout=60)
        self.assertEqual(wrong.status_code, 422)


if __name__ == "__main__":
    unittest.main()
