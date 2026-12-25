"""One caller's SQL question ends after a time limit, on all three Elo services. On the ACBL service it
also brings at most 10,000 rows into memory, and /health says so when a question has been running for too
long. An answer that leaves out rows says so."""

from __future__ import annotations

import datetime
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
import brill_api
import elo_favorites
import ffbridge_report_service
from test_brill_api import _dataset
from test_ffbridge_player_history_sql import _history_frame

ENDLESS = "SELECT COUNT(*) FROM self, range(10000000) a, range(10000000) b WHERE (a.range * b.range) % 7 = 3"


class SqlLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._uvicorn = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="warning"))
        cls._thread = threading.Thread(target=cls._uvicorn.run, daemon=True)
        cls._thread.start()
        while not cls._uvicorn.started:
            time.sleep(0.05)
        cls.url = "http://127.0.0.1:%d" % cls._uvicorn.servers[0].sockets[0].getsockname()[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._uvicorn.should_exit = True
        cls._thread.join(10)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        pl.DataFrame(
            {
                "Date": [datetime.datetime(2026, 1, day) for day in (1, 2, 3)],
                "session_id": ["a", "b", "c"],
                "Pct_NS": [0.4, 0.5, 0.6],
                "is_virtual_game": [False, False, False],
                "strata_bucket": ["open", "open", "open"],
            }
        ).write_parquet(root / "acbl_tournament_elo_ratings.parquet")
        self._patch = patch.object(server, "DATA_ROOT", root)
        self._patch.start()
        self._forget_frames()

    def tearDown(self) -> None:
        self._patch.stop()
        self._forget_frames()
        self._tmp.cleanup()

    @staticmethod
    def _forget_frames() -> None:
        server._reset_duckdb_connection()
        for cache in (server._SCHEMA_CACHE, server._FRAME_CACHE, server._ARROW_CACHE, server._FRAME_CACHE_TIMES):
            cache.clear()

    def _sql(self, sql: str):
        params = {"club_or_tournament": "tournament", "rating_type": "Pairs"}
        return requests.post(f"{self.url}/acbl/sql", params=params, json={"sql": sql}, timeout=120)

    def _health(self):
        return requests.get(f"{self.url}/health", timeout=10)

    def test_an_endless_question_is_stopped_and_the_next_one_is_answered(self) -> None:
        answers: list = []
        with patch.dict(os.environ, {"ELO_SQL_TIMEOUT_S": "1"}):
            endless = threading.Thread(target=lambda: answers.append(self._sql(ENDLESS)), daemon=True)
            endless.start()
            endless.join(15)
            stopped = not endless.is_alive()
            if not stopped:
                server._DB_CON.interrupt()
                endless.join(15)
            self.assertTrue(stopped, "the question still runs after 15 seconds")
        self.assertEqual(answers[0].status_code, 422)
        self.assertIn("stopped after 1 seconds", answers[0].json()["detail"])
        after = self._sql("SELECT COUNT(*) AS n FROM self")
        self.assertEqual((after.status_code, after.json()["rows"]), (200, [{"n": 3}]))

    def test_a_large_answer_is_cut_inside_the_database_and_keeps_its_order(self) -> None:
        heights: list[int] = []
        run_sql = server.run_sql

        def spy(*args, **kwargs):
            table, text = run_sql(*args, **kwargs)
            heights.append(table.height)
            return table, text

        with patch.object(server, "run_sql", spy):
            answer = self._sql("SELECT r.range AS n FROM self, range(200000) r WHERE session_id = 'a' ORDER BY n DESC")
        rows = answer.json()["rows"]
        self.assertEqual([row["n"] for row in rows], list(range(199_999, 189_999, -1)))
        self.assertLessEqual(heights[0], server.MAX_ACBL_SQL_ROWS + 1)

    def test_the_answer_says_when_rows_are_left_out(self) -> None:
        for rows, left_out in ((9_999, False), (10_000, False), (10_001, True)):
            answer = self._sql(f"SELECT r.range AS n FROM self, range({rows}) r WHERE session_id = 'a'").json()
            self.assertEqual((answer["row_count"], answer["truncated"]), (min(rows, 10_000), left_out))

    def test_a_rating_that_the_files_do_not_hold_is_refused(self) -> None:
        for path, extra in (("report", {}), ("detail", {"pair_ids": "1-2"})):
            for rating in ("Expected Rating", "no such rating"):
                answer = requests.get(f"{self.url}/acbl/{path}", timeout=120, params={
                    "club_or_tournament": "tournament", "rating_type": "Pairs", "elo_rating_type": rating, **extra})
                self.assertEqual(answer.status_code, 422, (path, rating, answer.text))
                self.assertIn("valid: ['Current Rating (End of Session)'", answer.json()["detail"])

    def test_health_fails_when_a_question_runs_too_long(self) -> None:
        self.assertEqual(self._health().json()["status"], "ok")
        with patch.dict(os.environ, {"ACBL_BLOCKED_AFTER_S": "0.2"}), server._REPORT_LOCK:
            self.assertEqual(self._health().status_code, 200)
            time.sleep(0.3)
            waiting = self._health()
        self.assertEqual((waiting.status_code, waiting.json()["status"]), (503, "blocked"))
        self.assertGreaterEqual(waiting.json()["question_running_seconds"], 0.3)
        free = self._health()
        self.assertEqual((free.status_code, free.json()["question_running_seconds"]), (200, 0.0))


class LimitTests(unittest.TestCase):
    def test_the_limit_leaves_room_for_the_longest_prepared_list(self) -> None:
        """The longest one took 18 seconds for a quarter of the table beside other work. The first load of the club file
        (2 minutes) and a stopped question together are no reason for /health to answer 503."""
        self.assertGreaterEqual(elo_favorites.DEFAULT_SQL_TIMEOUT_S, 4 * 18)
        self.assertLessEqual(120 + elo_favorites.DEFAULT_SQL_TIMEOUT_S, server.DEFAULT_BLOCKED_AFTER_S)


class OtherServicesTests(unittest.TestCase):
    """The same limit on the French and the Brill service."""

    def _stopped(self, question) -> str:
        messages: list[str] = []

        def ask() -> None:
            try:
                question()
            except Exception as exc:
                messages.append(str(getattr(exc, "detail", exc)))

        with patch.dict(os.environ, {"ELO_SQL_TIMEOUT_S": "1"}):
            thread = threading.Thread(target=ask, daemon=True)
            thread.start()
            thread.join(15)
        self.assertFalse(thread.is_alive(), "the question still runs after 15 seconds")
        return messages[0]

    def test_french_sessions(self) -> None:
        frame = _history_frame().with_columns(pl.lit("2026-08-25").alias("tournament_date"))
        with patch.object(ffbridge_report_service, "load_results", return_value=(frame, {})):
            message = self._stopped(lambda: ffbridge_report_service.run_player_history_sql(None, ENDLESS))
            self.assertIn("stopped after 1 seconds", message)
            with patch.object(ffbridge_report_service, "filter_score_available", lambda df, handicap: df), \
                    patch.object(ffbridge_report_service, "compute_clone_ratings",
                                 lambda df, score: ffbridge_report_service.empty_clone_ratings()):
                message = self._stopped(lambda: ffbridge_report_service.run_elo_sql(ENDLESS))
                for rows, left_out in ((200, False), (201, True)):
                    answer = ffbridge_report_service.run_elo_sql(
                        f"SELECT r.range AS n FROM (SELECT 1 FROM self LIMIT 1), range({rows}) r"
                    )
                    self.assertEqual((answer["row_count"], answer["truncated"]), (200, left_out))
                with self.assertRaisesRegex(ValueError, "no_such_column"):  # HTTP 422 with DuckDB's message
                    ffbridge_report_service.run_elo_sql("SELECT no_such_column FROM self")
        self.assertIn("stopped after 1 seconds", message)

    def test_brill(self) -> None:
        data = _dataset()
        built_at = data["metadata"]["built_at"]
        brill_api._cache.update(built_at=None, dataset=None)
        with patch.object(brill_api, "_built_at", lambda: built_at), patch.object(brill_api, "_load", lambda: data):
            message = self._stopped(
                lambda: brill_api.run_sql(ENDLESS, "All Events", "All", "All time", None, None, 1, False, 10)
            )
        brill_api._cache.update(built_at=None, dataset=None)
        brill_api._cache["selections"].clear()
        self.assertIn("stopped after 1 seconds", message)


if __name__ == "__main__":
    unittest.main()
