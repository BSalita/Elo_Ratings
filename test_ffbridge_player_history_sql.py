import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

import ffbridge_report_service as reports


def _history_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [
                "2026-08-25",
                "2026-08-17",
                "2026-08-06",
                "2026-07-09",
                "2026-05-11",
                "2025-12-30",
                "2025-12-29",
                "2025-12-22",
                "2025-12-03",
                "2025-10-31",
                "2025-09-01",
                "2025-08-01",
            ],
            "tournament_id": [str(280000 + index) for index in range(12)],
            "tournament_name": ["Rondes de France"] * 8 + ["Simultané Octopus"] * 4,
            "group_id": ["21333"] * 12,
            "club_name": ["BC Levallois"] * 12,
            "pair_name": ["SALITA – partner"] * 12,
            "player1_id": ["246273"] * 12,
            "player2_id": ["1"] * 12,
            "National_Scratch_Pct": [
                65.67, 61.57, 71.25, 75.83, 62.35, 64.52,
                65.02, 64.73, 66.22, 65.64, 52.00, 48.00,
            ],
            "Club_Scratch_Pct": [None] * 12,
            "Club_Handicap_Pct": [None] * 12,
            "National_Handicap_Pct": [
                70.0, None, 80.5, None, None, None,
                None, None, 68.0, None, None, None,
            ],
            "Club_Scratch_Rank": [None] * 12,
            "Club_Handicap_Rank": [None] * 12,
            "National_Scratch_Rank": [2, 7, 2, 1, 9, 9, 6, 3, 7, 4, 36, 55],
            "National_Handicap_Rank": [None] * 12,
        }
    )


class PlayerHistorySqlTests(unittest.TestCase):
    def test_history_matches_stored_id_not_a_colliding_lancelot_id(self) -> None:
        frame = _history_frame().head(2)
        frame = pl.concat(
            [
                frame.with_columns(
                    pl.lit("220380").alias("player2_id"),
                    pl.lit("Hubert BRAMI").alias("pair_name"),
                ),
                frame.with_columns(
                    pl.lit("88780").alias("player2_id"),
                    pl.lit("Jeannine Bensamoun").alias("pair_name"),
                ),
            ]
        )
        with patch.object(
            reports,
            "load_results",
            return_value=(frame, {"built_at": "2026-10-03T12:16:10Z"}),
        ), patch(
            "ffbridge_report_service.stored_ffbridge_player_ids",
            return_value=["220380"],
        ):
            payload = reports.run_player_history("220380", limit=10)
        names = {row["pair_name"] for row in payload["sessions"]}
        self.assertEqual(names, {"Hubert BRAMI"})
        self.assertEqual(payload["total_sessions"], 2)

    def test_schema_lists_national_scratch_rank(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            payload = reports.player_history_schema("246273")

        names = [column["name"] for column in payload["columns"]]
        self.assertIn("National_Scratch_Rank", names)
        self.assertIn("tournament_name", names)
        self.assertEqual(payload["table"], "self")
        self.assertEqual(payload["total_sessions"], 12)

    def test_sql_rank_filter_returns_ten_rows(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            payload = reports.run_player_history_sql(
                "246273",
                """
                SELECT date, National_Scratch_Rank, National_Scratch_Pct, pair_name, club_name, Results_URL
                FROM self
                WHERE National_Scratch_Rank <= 10
                ORDER BY date DESC
                LIMIT 10
                """,
            )

        self.assertEqual(payload["row_count"], 10)
        self.assertFalse(payload["truncated"])
        self.assertEqual(payload["rows"][0]["date"], "2026-08-25")
        self.assertEqual(payload["rows"][0]["National_Scratch_Rank"], 2)
        self.assertLessEqual(max(row["National_Scratch_Rank"] for row in payload["rows"]), 10)

    def test_structured_filters_match_sql(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            payload = reports.run_player_history(
                "246273",
                max_national_rank=10,
                date_from="2025-10-01",
                limit=20,
            )

        self.assertEqual(payload["matched_sessions"], 10)
        self.assertEqual(len(payload["sessions"]), 10)
        self.assertEqual(payload["sessions"][0]["National_Scratch_Rank"], 2)
        self.assertEqual(payload["sessions"][0]["tournament_name"], "Rondes de France")

    def test_illegal_sql_is_rejected(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            with self.assertRaises(ValueError):
                reports.run_player_history_sql("246273", "DROP TABLE self")
            with self.assertRaises(ValueError):
                reports.run_player_history_sql(
                    "246273", "SELECT missing_column FROM self"
                )

    def test_values_literals_are_rejected(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            with self.assertRaises(ValueError) as exc:
                reports.run_player_history_sql(
                    "246273",
                    "WITH sessions(session_id) AS (VALUES ('280000')) "
                    "SELECT * FROM sessions",
                )
        self.assertIn("VALUES", str(exc.exception))

    def test_join_club_board_results(self) -> None:
        boards = pl.DataFrame(
            {
                "session_id": ["280000", "280000", "280001"],
                "Declarer": ["246273", "1", "246273"],
                "Declarer_Pct": [0.8, 0.4, 0.5],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / reports.CLUB_BOARD_RESULTS_FILENAME
            boards.write_parquet(path)
            with patch.object(
                reports,
                "load_results",
                return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
            ), patch.dict(
                "os.environ",
                {"FFBRIDGE_STATS_CLUB_BOARD_RESULTS": str(path)},
                clear=False,
            ):
                payload = reports.run_player_history_sql(
                    "246273",
                    """
                    SELECT h.tournament_id,
                           AVG(CASE WHEN s.Declarer = '246273'
                                    THEN s.Declarer_Pct END) AS mean_declarer_pct
                    FROM self h
                    LEFT JOIN club_board_results s
                      ON s.session_id = h.tournament_id
                    GROUP BY h.tournament_id
                    ORDER BY h.tournament_id
                    LIMIT 2
                    """,
                )
        self.assertEqual(payload["row_count"], 2)
        self.assertAlmostEqual(payload["rows"][0]["mean_declarer_pct"], 0.8)

    def test_sql_reads_the_history_tables_only(self) -> None:
        boards = pl.DataFrame({"session_id": ["280000"], "Declarer": ["246273"], "Declarer_Pct": [0.8]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / reports.CLUB_BOARD_RESULTS_FILENAME
            boards.write_parquet(path)
            other = (Path(tmp) / "other.parquet").as_posix()
            boards.write_parquet(other)
            with patch.object(
                reports,
                "load_results",
                return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
            ), patch.dict(
                "os.environ",
                {"FFBRIDGE_STATS_CLUB_BOARD_RESULTS": str(path)},
                clear=False,
            ):
                # with and without the club tables, which are views of a file
                for tables in ("self", "self h JOIN club_board_results s ON s.session_id = h.tournament_id"):
                    for source in (
                        f"read_parquet('{other}')",
                        f"'{other}'",
                        f"read_text('{other}')",
                        f"glob('{Path(tmp).as_posix()}/*')",
                    ):
                        with self.subTest(tables=tables, source=source[:12]), self.assertRaises(ValueError):
                            reports.run_player_history_sql(
                                "246273", f"SELECT (SELECT COUNT(*) FROM {source}) AS n FROM {tables}"
                            )
                    self.assertGreaterEqual(
                        reports.run_player_history_sql("246273", f"SELECT COUNT(*) AS n FROM {tables}")["rows"][0]["n"], 1
                    )

    def test_join_rewrites_compass_declarer_and_result_text(self) -> None:
        boards = pl.DataFrame(
            {
                "session_id": ["280000"],
                "Declarer": ["N"],
                "Declarer_Direction": ["N"],
                "Player_ID_N": ["246273"],
                "Player_ID_E": ["1"],
                "Player_ID_S": ["2"],
                "Player_ID_W": ["3"],
                "Result": ["+2"],
                "Declarer_Pct": [0.7],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / reports.CLUB_BOARD_RESULTS_FILENAME
            boards.write_parquet(path)
            with patch.object(
                reports,
                "load_results",
                return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
            ), patch.dict(
                "os.environ",
                {"FFBRIDGE_STATS_CLUB_BOARD_RESULTS": str(path)},
                clear=False,
            ):
                payload = reports.run_player_history_sql(
                    "246273",
                    """
                    SELECT s.Declarer, s.Result
                    FROM self h
                    LEFT JOIN club_board_results s
                      ON s.session_id = h.tournament_id
                    WHERE h.tournament_id = '280000'
                    LIMIT 5
                    """,
                )
        self.assertEqual(payload["rows"][0]["Declarer"], "246273")
        self.assertEqual(payload["rows"][0]["Result"], 2)

    def test_join_fabricates_contract_on_request(self) -> None:
        boards = pl.DataFrame(
            {
                "session_id": ["280000", "280000"],
                "BidLvl": [4, 1],
                "BidSuit": ["H", "N"],
                "Dbl": ["", "X"],
                "Declarer_Direction": ["S", "W"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / reports.CLUB_BOARD_RESULTS_FILENAME
            boards.write_parquet(path)
            with patch.object(
                reports,
                "load_results",
                return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
            ), patch.dict(
                "os.environ",
                {"FFBRIDGE_STATS_CLUB_BOARD_RESULTS": str(path)},
                clear=False,
            ):
                payload = reports.run_player_history_sql(
                    "246273",
                    """
                    SELECT s.Contract
                    FROM self h
                    LEFT JOIN club_board_results s
                      ON s.session_id = h.tournament_id
                    WHERE h.tournament_id = '280000'
                    ORDER BY s.Contract
                    LIMIT 2
                    """,
                )
        self.assertEqual(
            [row["Contract"] for row in payload["rows"]],
            ["1NXW", "4HS"],
        )

    def test_join_uses_stats_api_when_parquet_is_missing(self) -> None:
        class _Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "rows": [{"tournament_id": "280000", "mean_declarer_pct": 0.8}],
                    "truncated": False,
                }

        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ), patch.object(
            reports, "resolve_club_board_results_path", return_value=None
        ), patch(
            "requests.post", return_value=_Response()
        ) as post:
            payload = reports.run_player_history_sql(
                "246273",
                "SELECT h.tournament_id FROM self h "
                "LEFT JOIN club_board_results s ON s.session_id = h.tournament_id",
            )
        self.assertEqual(payload["joined_via"], "ffbridge-stats")
        self.assertEqual(payload["row_count"], 1)
        body = post.call_args.kwargs.get("json") or post.call_args[1].get("json")
        self.assertEqual(body["source"], "club_board_results")
        self.assertEqual(body["tables"]["self"][0]["tournament_id"], "280000")

    def test_field_wide_sql_omits_player_filter(self) -> None:
        extra = pl.DataFrame(
            {
                "date": ["2026-01-01"],
                "tournament_id": ["290000"],
                "tournament_name": ["Simultané Octopus"],
                "group_id": ["1"],
                "club_name": ["Other Club"],
                "pair_name": ["OTHER – pair"],
                "player1_id": ["9"],
                "player2_id": ["8"],
                "National_Scratch_Pct": [91.25],
                "Club_Scratch_Pct": [None],
                "Club_Handicap_Pct": [None],
                "National_Handicap_Pct": [88.0],
                "Club_Scratch_Rank": [None],
                "Club_Handicap_Rank": [None],
                "National_Scratch_Rank": [1],
                "National_Handicap_Rank": [1],
            }
        )
        frame = pl.concat([_history_frame(), extra], how="diagonal_relaxed")
        with patch.object(
            reports,
            "load_results",
            return_value=(frame, {"built_at": "2026-09-08T00:00:00Z"}),
        ):
            scratch = reports.run_player_history_sql(
                None,
                "SELECT pair_name, National_Scratch_Pct FROM self "
                "WHERE National_Scratch_Pct IS NOT NULL "
                "ORDER BY National_Scratch_Pct DESC LIMIT 3",
            )
            handicap = reports.run_player_history_sql(
                None,
                "SELECT pair_name, National_Handicap_Pct FROM self "
                "WHERE National_Handicap_Pct IS NOT NULL "
                "ORDER BY National_Handicap_Pct DESC LIMIT 3",
                score="Handicap",
            )
        self.assertEqual(scratch["player_id"], "")
        self.assertEqual(scratch["rows"][0]["National_Scratch_Pct"], 91.25)
        self.assertEqual(scratch["rows"][0]["pair_name"], "OTHER – pair")
        self.assertGreaterEqual(scratch["total_sessions"], 13)
        self.assertEqual(handicap["score"], "Handicap")
        self.assertEqual(handicap["rows"][0]["National_Handicap_Pct"], 88.0)

    def test_field_wide_join_without_parquet_fails_fast(self) -> None:
        with patch.object(
            reports,
            "load_results",
            return_value=(_history_frame(), {"built_at": "2026-09-08T00:00:00Z"}),
        ), patch.object(
            reports, "resolve_club_board_results_path", return_value=None
        ):
            with self.assertRaises(ValueError) as exc:
                reports.run_player_history_sql(
                    None,
                    "SELECT h.pair_name FROM self h "
                    "JOIN club_board_results s ON s.session_id = h.tournament_id",
                )
        self.assertIn("Field-wide", str(exc.exception))


if __name__ == "__main__":
    unittest.main()
