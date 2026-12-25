from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import polars as pl

import elo_common
import elo_ffbridge_lancelot as lancelot
import streamlit_app_ffbridge_elo_ratings as app


def _session(session_id: str, days_ago: int) -> dict:
    day = datetime.now().date() - timedelta(days=days_ago)
    return {"id": session_id, "date": f"{day.isoformat()}T00:00:00+02:00"}


class EloRebuildNeededTests(unittest.TestCase):
    def test_retries_recent_empty_session_even_if_marked_processed(self):
        tournaments = [_session("304741", 1), _session("304731", 13)]
        needed = app._elo_ids_still_needed(
            eligible_ids={"304741", "304731"},
            processed_ids={"304741", "304731"},
            missing_ids={"304741"},
            all_tournaments=tournaments,
        )
        self.assertEqual(needed, {"304741"})

    def test_does_not_retry_old_empty_session(self):
        tournaments = [_session("100001", 40)]
        needed = app._elo_ids_still_needed(
            eligible_ids={"100001"},
            processed_ids=set(),
            missing_ids={"100001"},
            all_tournaments=tournaments,
        )
        self.assertEqual(needed, set())

    def test_new_list_session_is_needed(self):
        tournaments = [_session("304741", 0), _session("304731", 13)]
        needed = app._elo_ids_still_needed(
            eligible_ids={"304741", "304731"},
            processed_ids={"304731"},
            missing_ids=set(),
            all_tournaments=tournaments,
        )
        self.assertEqual(needed, {"304741"})


class OpenScoresTests(unittest.TestCase):
    """Only open scores of the last 14 days are a reason for a rebuild: older results are never read again."""

    def _rebuild(self, days_ago: int) -> tuple[bool, str]:
        session = _session("304741", days_ago)
        with tempfile.TemporaryDirectory() as tmp:
            key = pathlib.Path(tmp) / "k"
            paths = tuple(key.with_name(f"k.{part}") for part in ("results.parquet", "players.parquet", "meta.json"))
            pairs = key.with_name("k.pairs.parquet")
            pl.DataFrame({
                "tournament_id": ["304741"] * 2, "date": [session["date"]] * 2, "group_id": [None, None],
                "score_status": ["official"] * 2, "scratch_score_status": ["official", "unresolved"],
                "handicap_score_status": ["official"] * 2,
            }).write_parquet(paths[0])
            paths[1].touch()
            pairs.touch()
            built_at = datetime.now(timezone.utc) - timedelta(hours=7)
            paths[2].write_text(json.dumps({
                "built_at": built_at.isoformat(), "processed_tournament_ids": ["304741"],
                "processing_stats": {"unresolved_scratch_rows": 1, "missing_ids": []},
            }), encoding="utf-8")
            with patch.object(app, "_resolve_elo_cache_key", return_value="k"), \
                 patch.object(app, "_elo_cache_paths", return_value=paths), \
                 patch.object(app, "_elo_pair_cache_path", return_value=pairs), \
                 patch.object(app, "_elo_cache_meta_paths", return_value=[paths[2]]):
                return app._needs_elo_rebuild("FFBridge_Lancelot_API", True, 1, [session], 20.0)

    def test_an_old_open_score_does_not_ask_for_a_rebuild(self):
        self.assertEqual(self._rebuild(40), (False, ""))

    def test_a_recent_open_score_does(self):
        needed, reason = self._rebuild(3)
        self.assertTrue(needed)
        self.assertIn("pending scores", reason)


class BuildBesideThePageTests(unittest.TestCase):
    def test_a_visitor_sees_the_stored_ratings_while_newer_ones_are_built(self):
        class Reached(Exception):
            """The page has come to its end."""

        steps: list[str] = []

        def builder(_api_name: str, _hours: float, *, start: bool = True) -> bool:
            steps.append("builder" if start else "is a builder free?")
            return True

        line = MagicMock()
        dataset = {"results_df": pl.DataFrame(), "processing_stats": {}, "built_at": "2026-12-01T00:00:00+00:00"}
        filters = dict(
            stats_placeholder=line, selected_api_name="FFBridge Lancelot API", api_module=lancelot,
            selected_tournament_label="", simultaneous_type=None, club_filter="", name_filter="",
            player_number_filter="", date_range_choice="", date_from=None, date_to=None, rating_type="Players",
            top_n=10, min_games=10, prior_sessions=0, fetch_iv=True, generate_pdf=False,
        )
        with patch.object(app, "_fetch_tournament_list_resilient", return_value=([_session("1", 1)], "disk")), \
             patch.object(app, "_newest_persisted_age_hours", return_value=30.0), \
             patch.object(app, "_elo_files_unusable", return_value="", create=True), \
             patch.object(app, "_needs_elo_rebuild", return_value=(True, "cache stale (30.0h >= 20h)")), \
             patch.object(app, "_build_elo_beside_the_page", builder, create=True), \
             patch.object(app, "compute_and_persist_elo_dataset", side_effect=AssertionError("the visitor waits")), \
             patch.object(app, "load_ffbridge_elo_dataset", return_value=dataset), \
             patch.object(app, "_persisted_built_at", return_value=dataset["built_at"]), \
             patch.object(app, "_load_quality_sidecars", return_value=(None, None, {"status": "unavailable"})), \
             patch.object(app, "_ffbridge_leaderboard_panel", side_effect=lambda *_: steps.append("tables")), \
             patch.object(app, "render_app_footer", side_effect=Reached):
            with self.assertRaises(Reached):
                app._load_main_content(**filters)
        # The first load of the tables and the builder need several GB each: one after the other.
        self.assertEqual(steps, ["is a builder free?", "tables", "builder"])
        self.assertIn("newer results are being added", line.caption.call_args.args[0])

    def test_one_builder_at_a_time_and_a_pause_after_it(self):
        app._elo_builder.clear()
        self.addCleanup(app._elo_builder.clear)
        with patch.object(app.subprocess, "Popen") as popen:
            popen.return_value.poll.return_value = None
            self.assertTrue(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0, start=False))
            self.assertEqual(popen.call_count, 0)
            self.assertTrue(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0))
            self.assertTrue(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0))
            self.assertEqual(popen.call_count, 1)
            self.assertIn("--if-stale", popen.call_args.args[0])
            popen.return_value.poll.return_value = 0
            self.assertFalse(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0, start=False))
            self.assertFalse(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0))
            app._elo_builder()["started"] -= app._ELO_BUILDER_RETRY_SECONDS
            self.assertTrue(app._build_elo_beside_the_page("FFBridge Lancelot API", 20.0))
            self.assertEqual(popen.call_count, 2)

    def test_a_failed_write_leaves_the_file_as_it_was(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "k.results.parquet"
            path.write_text("old")

            def half(target: pathlib.Path) -> None:
                target.write_text("ne")
                raise OSError("disk full")

            with self.assertRaises(OSError):
                elo_common.replace_file(path, half)
            self.assertEqual((path.read_text(), os.listdir(tmp)), ("old", [path.name]))
            elo_common.replace_file(path, lambda target: target.write_text("new"))
            self.assertEqual((path.read_text(), os.listdir(tmp)), ("new", [path.name]))


class FooterTests(unittest.TestCase):
    def test_the_footer_does_not_walk_through_the_cache_folder(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FFBRIDGE_CACHE_DIR": tmp}), \
             patch.object(os, "walk", side_effect=AssertionError("the next click waits for this walk")):
            line = elo_common.get_cache_diagnostic_line("FFBRIDGE_CACHE_DIR")
        self.assertIn("exists=True", line)
        self.assertIn("writable=True", line)


class SessionListCacheTests(unittest.TestCase):
    def test_uses_stale_list_when_live_fetch_is_empty(self):
        stale = [{"id": 304741, "date": "2026-09-14T00:00:00+02:00"}]

        def fake_load(_cache_dir, _name, max_age_hours=None, series_id=None):
            del series_id
            if max_age_hours is None:
                return [dict(stale[0])]
            return None

        with patch.object(lancelot, "load_from_disk_cache", side_effect=fake_load), \
             patch.object(lancelot, "lancelot_get", return_value=None), \
             patch.object(lancelot, "save_to_disk_cache"):
            sessions = lancelot._fetch_sessions_for_series(
                62, 868, force_refresh=True
            )
        self.assertEqual([session["id"] for session in sessions], [304741])
        self.assertEqual(sessions[0]["series_id"], 868)


class PersistedBuiltAtTests(unittest.TestCase):
    """The UI reloads its in-memory dataset when the parquet on disk is newer."""

    def test_reads_built_at_from_meta_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = pathlib.Path(tmp) / "k.meta.json"
            paths = (pathlib.Path(tmp) / "r", pathlib.Path(tmp) / "p", meta)
            with patch.object(app, "_resolve_elo_cache_key", return_value="k"), \
                 patch.object(app, "_elo_cache_paths", return_value=paths):
                self.assertIsNone(app._persisted_built_at("FFBridge Lancelot API", True))
                meta.write_text(
                    json.dumps({"built_at": "2026-11-06T11:18:12+00:00"}),
                    encoding="utf-8",
                )
                self.assertEqual(
                    app._persisted_built_at("FFBridge Lancelot API", True),
                    "2026-11-06T11:18:12+00:00",
                )
