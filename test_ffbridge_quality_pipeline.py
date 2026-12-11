from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from datetime import date
from typing import Any
from unittest import mock

import polars as pl
import requests

from ffbridge_quality_pipeline import (
    EMBEDDED_DD_COLUMNS,
    INCOMPLETE_SESSION_REASON,
    AuditReport,
    LancelotDDMismatchError,
    NoQualityRowsError,
    QUALITY_BOARD_COLUMNS,
    SEATS,
    SCHEMA_VERSION,
    SessionAudit,
    _apply_lancelot_dd_audit,
    _attach_board_ev_columns,
    _attach_dd_matchpoints,
    _attach_sd_ev_from_unique_deals,
    _audit_lancelot_dd_sample,
    _ddss_columns_from_table,
    _stale_dd_par_deals,
    _fragment_schema_is_current,
    add_session_deal_mismatch,
    _has_embedded_dd_table,
    _import_mlbridge,
    _official_hrs_cache,
    _select_lancelot_dd_audit_pbns,
    attach_embedded_dd_metrics,
    audit_historical_cache,
    augment_raw_session,
    build_historical_fragments,
    build_pair_sidecar,
    build_player_sidecar,
    discover_session_metadata,
    fetch_missing_artifacts,
    flatten_team_scores,
    known_unusable_sessions,
    load_identity_map,
    normalize_quality_frame,
    prepare_raw_session,
    resolve_output_dir,
    session_deals,
    stable_pair_id,
    write_quality_artifacts,
)


def _write_json(path: pathlib.Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _training(path: pathlib.Path, session_ids: list[int]) -> None:
    pl.DataFrame({"session_id": session_ids}, schema={"session_id": pl.Int64}).write_parquet(
        path
    )


def _quality_input() -> pl.DataFrame:
    rows = [
        {
            "session_id": 10,
            "board_id": 100,
            "Board": 1,
            "group_id": 7,
            "team_id": 70,
            "Player_ID_N": 20,
            "Player_ID_E": 40,
            "Player_ID_S": 3,
            "Player_ID_W": 11,
            "Pair_Declarer_Direction": "NS",
            "Declarer_Direction": "N",
            "BidLvl": "4",
            "BidSuit": "S",
            "ParContract": ["4SN"],
            "ParScore_NS": 400,
            "ParScore_EW": -400,
            "DDTricks": 10,
            "DDTricks_Diff": 1,
            "DDScore_1S_N": 80,
            "DDScore_2S_N": 110,
            "DDScore_3S_N": 140,
            "DDScore_4S_N": 420,
            "DDScore_5S_N": -50,
            "DDScore_6S_N": -100,
            "DDScore_7S_N": -150,
        },
        {
            "session_id": 10,
            "board_id": 101,
            "Board": 2,
            "group_id": 7,
            "team_id": 71,
            "Player_ID_N": 9,
            "Player_ID_E": 40,
            "Player_ID_S": 8,
            "Player_ID_W": 11,
            "Pair_Declarer_Direction": "EW",
            "Declarer_Direction": "E",
            "BidLvl": "5",
            "BidSuit": "H",
            "ParContract": ["4SE"],
            "ParScore_NS": 100,
            "ParScore_EW": -100,
            "DDTricks": 10,
            "DDTricks_Diff": -2,
            "DDScore_1H_E": 50,
            "DDScore_2H_E": 50,
            "DDScore_3H_E": -50,
            "DDScore_4H_E": -50,
            "DDScore_5H_E": -100,
            "DDScore_6H_E": -200,
            "DDScore_7H_E": -300,
        },
    ]
    return pl.from_dicts(rows, infer_schema_length=None)


def _dates() -> pl.DataFrame:
    return pl.DataFrame(
        {"session_id": ["10"], "Date": [date(2024, 1, 2)]}
    )


class FFBridgeQualityPipelineTests(unittest.TestCase):
    def test_discover_session_metadata_writes_only_requested_dates(self) -> None:
        class FakeFFBridge:
            LANCELOT_TO_MIGRATION = {27: 386}

            @staticmethod
            def get_simultaneous_sessions_page(
                _series_id: int, *, page: int, **_kwargs: object
            ) -> dict[str, object]:
                pages = {
                    1: {
                        "items": [
                            {"id": 10, "date": "2025-12-31T00:00:00+01:00"},
                            {"id": 11, "date": "2026-01-02T00:00:00+01:00"},
                        ],
                        "pagination": {"has_next_page": True},
                    },
                    2: {
                        "items": [
                            {"id": 12, "date": "2026-02-01T00:00:00+01:00"},
                        ],
                        "pagination": {"has_next_page": False},
                    },
                }
                return pages[page]

        with tempfile.TemporaryDirectory() as temporary:
            source = pathlib.Path(temporary)
            with mock.patch(
                "ffbridge_quality_pipeline._import_ffbridge_lib",
                return_value=FakeFFBridge,
            ):
                writes = discover_session_metadata(
                    source,
                    start_date=date(2026, 1, 1),
                    cutoff=date(2026, 1, 31),
                    delay=0,
                )
            self.assertEqual(writes, 1)
            path = source / "competitions" / "sessions" / "11.json"
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())["series_id"], 386)

    def test_audit_respects_cutoff_and_compares_raw_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = pathlib.Path(temporary) / "source"
            source.mkdir()
            _training(source / "ffbridge_training_data_df.parquet", [1])
            _write_json(
                source / "competitions" / "sessions" / "1.json",
                {"id": 1, "groupSessions": [{"date": "2025-01-01T12:00:00+01:00"}]},
            )
            _write_json(
                source / "competitions" / "sessions" / "2.json",
                {"id": 2, "groupSessions": [{"date": "2024-12-31T12:00:00+01:00"}]},
            )
            _write_json(
                source / "competitions" / "sessions" / "3.json",
                {"id": 3, "groupSessions": [{"date": "2025-01-02T12:00:00+01:00"}]},
            )
            ranking = [{"team": {"id": 22, "player1": {}, "player2": {}}}]
            _write_json(source / "results" / "sessions" / "2" / "ranking.json", ranking)
            _write_json(
                source / "results" / "teams" / "22" / "session" / "2" / "scores.json",
                [],
            )

            report = audit_historical_cache(source, cutoff=date(2025, 1, 1))
            self.assertEqual([session.session_id for session in report.sessions], ["2", "1"])
            self.assertTrue(report.sessions[0].complete)
            self.assertFalse(report.sessions[0].in_training)
            self.assertTrue(report.sessions[1].in_training)
            self.assertEqual(report.to_dict()["summary"]["sessions_through_cutoff"], 2)

    def test_audit_requires_one_team_endpoint_per_table(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = pathlib.Path(temporary)
            _training(source / "ffbridge_training_data_df.parquet", [])
            _write_json(
                source / "competitions" / "sessions" / "1.json",
                {"id": 1, "date": "2026-01-02"},
            )
            _write_json(
                source / "results" / "sessions" / "1" / "ranking.json",
                [
                    {
                        "orientation": "NS",
                        "team": {"id": 10, "orientation": "NS"},
                    },
                    {
                        "orientation": "EW",
                        "team": {"id": 20, "orientation": "EW"},
                    },
                ],
            )

            report = audit_historical_cache(source, cutoff=date(2026, 1, 2))
            self.assertEqual(report.sessions[0].expected_team_ids, ("10",))

    def test_legacy_quality_derivation_and_pair_keys(self) -> None:
        result = normalize_quality_frame(_quality_input(), session_dates=_dates())
        self.assertEqual(result["DD_Tricks_Diff"].to_list(), [1, -2])
        self.assertEqual(result["Is_Par_Suit"].to_list(), [True, False])
        self.assertEqual(result["Par_Contract_Score_NS"].to_list(), [1, 1])
        self.assertEqual(result["Par_Contract_Score_EW"].to_list(), [-1, 1])
        self.assertEqual(result["Is_Sacrifice"].to_list(), [False, True])
        self.assertEqual(result["Sacrifice_Opportunity"].to_list(), [False, True])
        self.assertEqual(
            result["Pair_Declarer_Direction"].to_list(), ["NS", "EW"]
        )
        self.assertEqual(result["Declarer_Direction"].to_list(), ["N", "E"])
        self.assertEqual(result["Pair_ID_NS"].to_list(), ["20_3", "8_9"])
        self.assertEqual(result["Pair_ID_EW"].to_list(), ["11_40", "11_40"])
        self.assertEqual(stable_pair_id("20", "3"), "20_3")
        self.assertEqual(result.schema["Player_ID_N"], pl.String)

    def test_augmented_struct_par_contracts_supply_par_strains(self) -> None:
        frame = _quality_input().head(1).drop("ParContract").with_columns(
            pl.Series(
                "ParContracts",
                [
                    [
                        {
                            "Level": "4",
                            "Strain": "S",
                            "Doubled": "",
                            "Pair_Direction": "NS",
                            "Result": 0,
                        }
                    ]
                ],
            )
        )

        result = normalize_quality_frame(frame, session_dates=_dates())

        self.assertTrue(result["Is_Par_Suit"][0])

    def test_stale_v1_fragments_are_rejected_until_regenerated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            current = pathlib.Path(temporary) / "current.parquet"
            stale = pathlib.Path(temporary) / "stale.parquet"
            normalize_quality_frame(_quality_input(), session_dates=_dates()).write_parquet(
                current
            )
            pl.DataFrame(
                {
                    "session_id": ["1"],
                    "Is_Par_Contract": [True],
                    "DD_Tricks_Diff": [1],
                }
            ).write_parquet(stale)

            self.assertTrue(_fragment_schema_is_current(current))
            self.assertFalse(_fragment_schema_is_current(stale))
            self.assertEqual(
                list(normalize_quality_frame(_quality_input(), session_dates=_dates()).columns),
                list(QUALITY_BOARD_COLUMNS),
            )

    def test_identity_uses_migration_id_and_never_fabricates_alias(self) -> None:
        scores = [
            {
                "id": 500,
                "boardNumber": 1,
                "contract": "1NT",
                "declarer": "N",
                "result": "=",
                "board": {
                    "id": 50,
                    "boardNumber": 1,
                    "deal": None,
                    "frequencies": [
                        {
                            "nsScore": "40",
                            "ewScore": "60",
                            "nsNote": 40,
                            "ewNote": 60,
                            "count": 1,
                        }
                    ],
                    "dds": {"N": {"S": 9, "NT": 8}},
                },
                "lineup": {
                    "northPlayer": {"id": 1, "migrationId": 101},
                    "eastPlayer": {"id": 2},
                    "southPlayer": {"id": 3},
                    "westPlayer": None,
                },
            }
        ]
        frame, unmapped = flatten_team_scores("10", scores, {"2": "202"})
        row = frame.to_dicts()[0]
        self.assertEqual(row["Player_ID_N"], "101")
        self.assertEqual(row["Player_ID_E"], "202")
        self.assertEqual(row["Player_ID_S"], "3")
        self.assertIsNone(row["Player_ID_W"])
        self.assertEqual(row["DD_N_S"], 9)
        self.assertEqual(row["DD_N_N"], 8)
        self.assertEqual(row["board_frequencies"][0]["nsScore"], "")
        self.assertEqual(row["board_frequencies"][0]["ewScore"], "")
        self.assertEqual(unmapped, 1)

    def test_visitor_name_string_keeps_published_last_name(self) -> None:
        scores = [
            {
                "id": 500,
                "boardNumber": 1,
                "contract": "1NT",
                "declarer": "S",
                "result": "=",
                "board": {
                    "id": 50,
                    "boardNumber": 1,
                    "deal": None,
                    "frequencies": [],
                },
                "lineup": {
                    "northPlayer": "MADAR .",
                    "eastPlayer": {"id": 2, "firstName": "Claude", "lastName": "PETIT"},
                    "southPlayer": {
                        "id": 100544,
                        "firstName": "Juliette",
                        "lastName": "SYMCHOWICZ",
                    },
                    "westPlayer": {"id": 3},
                },
            }
        ]
        frame, unmapped = flatten_team_scores("304735", scores, {})
        row = frame.to_dicts()[0]
        self.assertIsNone(row["Player_ID_N"])
        self.assertEqual(row["lineup_northPlayer_lastName"], "MADAR .")
        self.assertEqual(row["lineup_southPlayer_lastName"], "SYMCHOWICZ")
        self.assertEqual(row["Player_ID_S"], "100544")
        self.assertEqual(unmapped, 1)

    @staticmethod
    def _score(play_id: int, team_id: int, result: str, west: Any) -> dict[str, Any]:
        return {
            "id": play_id,
            "boardNumber": 1,
            "contract": "3NT",
            "declarer": "N",
            "lead": "H3",
            "result": result,
            "nsScore": "400",
            "ewScore": "",
            "board": {"id": 50, "boardNumber": 1, "deal": None, "frequencies": []},
            "lineup": {
                "northPlayer": {"id": 1},
                "eastPlayer": {"id": 2},
                "southPlayer": {"id": 3},
                "westPlayer": west,
                "segment": {"game": {"homeTeam": {"id": team_id}}},
            },
        }

    def test_copies_of_one_play_under_new_score_ids_are_collapsed(self) -> None:
        scores = [
            self._score(500, 7, "=", {"id": 4}),
            self._score(501, 7, "=", {"id": 4}),  # same team file, new id
            self._score(502, 8, "=", {"id": 4}),  # pair registered twice
            self._score(503, 7, "+1", {"id": 4}),  # a different play
        ]
        frame, _unmapped = flatten_team_scores("10", scores, {})
        self.assertEqual(frame["play_id"].to_list(), ["500", "503"])

    def test_session_with_no_recorded_contract_is_unsupported(self) -> None:
        scores = []
        for play_id, east in ((600, 2), (601, 5)):
            score = self._score(play_id, 7, "-", {"id": 4})
            score.update(contract="-", declarer="-", lead="")
            score["lineup"]["eastPlayer"] = {"id": east}
            score["lineup"]["segment"]["game"] = {
                "homeTeam": {"id": 7, "section": "A", "orientation": "NS", "startTableNumber": 1},
                "awayTeam": {"id": 8, "section": "A", "orientation": "EW", "startTableNumber": 1},
            }
            score["board"]["deal"] = (
                "N:T6.62.KT9.QJ9742 AKJ532.JT54.J74. .K873.A86532.865 Q9874.AQ9.Q.AKT3"
            )
            score["board"]["frequencies"] = [
                {"nsScore": "400", "ewScore": "", "nsNote": 50.0, "ewNote": 50.0, "count": 2}
            ]
            scores.append(score)
        frame, _unmapped = flatten_team_scores("130853", scores, {})
        with self.assertRaisesRegex(NoQualityRowsError, "recorded contract"):
            prepare_raw_session(frame)

    def test_identical_results_with_an_unknown_player_are_kept(self) -> None:
        scores = [
            self._score(500, 7, "=", None),
            self._score(501, 8, "=", None),
        ]
        frame, unmapped = flatten_team_scores("10", scores, {})
        self.assertEqual(frame.height, 2)
        self.assertEqual(unmapped, 2)

    def test_score_rows_without_a_board_are_skipped(self) -> None:
        # Shape of a session 271197 board-29 row as FFBridge sent it (ids made
        # up; names and avatars left out): every table's board 29 and 30 came with
        # "board": null, which used to reject the whole session.
        no_board = {
            "board": None,
            "boardNumber": 29,
            "contract": "4H",
            "convertedScore": -300,
            "declarer": "S",
            "doubleTop": 0,
            "ewNote": 82.77,
            "ewScore": "300",
            "id": 900001,
            "lead": "D5",
            "lineup": {
                "eastPlayer": {"id": 11, "migrationId": 1011},
                "id": 900002,
                "northPlayer": {"id": 12, "migrationId": 1012},
                "room": None,
                "segment": {
                    "game": {
                        "awayTeam": {"id": 21, "orientation": "NS", "section": "A", "startTableNumber": 11},
                        "homeTeam": {"id": 22, "orientation": "EW", "section": "A", "startTableNumber": 7},
                        "id": 900003,
                        "section": "A",
                        "tableNumber": "7",
                    },
                    "id": 900004,
                },
                "southPlayer": {"id": 13, "migrationId": 1013},
                "westPlayer": {"id": 14, "migrationId": 1014},
            },
            "movie": None,
            "nsNote": 17.23,
            "nsScore": "",
            "result": "-3",
            "tricks": None,
        }
        scores = [self._score(500, 7, "=", {"id": 4}), no_board]
        with mock.patch("builtins.print") as printed:
            frame, _unmapped = flatten_team_scores("271197", scores, {})
        self.assertEqual(frame["play_id"].to_list(), ["500"])
        self.assertIn(
            "skipped 1 score rows with no board from FFBridge (boards 29)",
            printed.call_args.args[0],
        )

        with self.assertRaisesRegex(NoQualityRowsError, "contain no board rows"):
            flatten_team_scores("271197", [no_board], {})
        with self.assertRaisesRegex(ValueError, "Malformed score row"):
            flatten_team_scores("271197", [{**no_board, "lineup": None}], {})
        with self.assertRaisesRegex(ValueError, "Malformed score row"):
            flatten_team_scores("271197", [{**no_board, "board": [1]}], {})

    def test_duplicate_endpoint_copies_are_collapsed(self) -> None:
        duplicated = pl.concat([_quality_input().head(1), _quality_input().head(1)])
        normalized = normalize_quality_frame(duplicated, session_dates=_dates())
        self.assertEqual(normalized.height, 1)

    def test_conflicting_duplicate_board_plays_are_rejected(self) -> None:
        original = _quality_input().head(1)
        conflicting = original.with_columns(
            pl.lit(-3, dtype=original.schema["DDTricks_Diff"]).alias(
                "DDTricks_Diff"
            )
        )
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            normalize_quality_frame(
                pl.concat([original, conflicting]),
                session_dates=_dates(),
            )

    def test_identityless_board_rows_are_excluded_before_deduplication(self) -> None:
        original = _quality_input().head(1)
        identityless = original.with_columns(
            *[
                pl.lit(
                    None, dtype=original.schema[f"Player_ID_{seat}"]
                ).alias(f"Player_ID_{seat}")
                for seat in ("N", "E", "S", "W")
            ],
            pl.lit(-3, dtype=original.schema["DDTricks_Diff"]).alias(
                "DDTricks_Diff"
            ),
        )

        normalized = normalize_quality_frame(
            pl.concat([original, identityless]),
            session_dates=_dates(),
        )

        self.assertEqual(normalized.height, 1)
        self.assertEqual(normalized["DD_Tricks_Diff"][0], original["DDTricks_Diff"][0])

    def test_session_without_mapped_player_identity_is_unsupported(self) -> None:
        original = _quality_input().head(1)
        identityless = original.with_columns(
            *[
                pl.lit(
                    None, dtype=original.schema[f"Player_ID_{seat}"]
                ).alias(f"Player_ID_{seat}")
                for seat in ("N", "E", "S", "W")
            ]
        )
        with self.assertRaisesRegex(NoQualityRowsError, "mapped player identity"):
            normalize_quality_frame(identityless, session_dates=_dates())

    def test_session_without_deal_and_contract_is_explicitly_unsupported(self) -> None:
        raw = pl.DataFrame(
            {
                "PBN": [None],
                "Contract": [None],
            },
            schema={"PBN": pl.String, "Contract": pl.String},
        )
        with self.assertRaisesRegex(NoQualityRowsError, "no board rows"):
            augment_raw_session(raw, max_sd_adds=0, dd_audit_rate=0)

        with self.assertRaisesRegex(NoQualityRowsError, "contain no board rows"):
            flatten_team_scores("10", [], {})

    def test_embedded_dd_table_derives_quality_columns_without_allaugmentations(
        self,
    ) -> None:
        raw = pl.DataFrame(
            {
                "PBN": ["N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"],
                "Contract": ["4SN"],
                "Board": [1],
                "BidLvl": [4],
                "BidSuit": ["S"],
                "Declarer_Direction": ["N"],
                "Result": [0],
                "Dealer": ["N"],
                "Vul": ["None"],
                "DD_N_C": [6],
                "DD_N_D": [8],
                "DD_N_H": [5],
                "DD_N_N": [6],
                "DD_N_S": [9],
                "DD_E_C": [7],
                "DD_E_D": [5],
                "DD_E_H": [7],
                "DD_E_N": [7],
                "DD_E_S": [4],
                "DD_S_C": [6],
                "DD_S_D": [8],
                "DD_S_H": [5],
                "DD_S_N": [6],
                "DD_S_S": [9],
                "DD_W_C": [7],
                "DD_W_D": [5],
                "DD_W_H": [7],
                "DD_W_N": [7],
                "DD_W_S": [4],
            }
        )
        self.assertTrue(_has_embedded_dd_table(raw))
        with mock.patch(
            "ffbridge_quality_pipeline._full_mlbridge_augment",
            side_effect=AssertionError("AllAugmentations must not run"),
        ):
            out = augment_raw_session(raw, max_sd_adds=0, dd_audit_rate=0)
        self.assertEqual(out["DD_Tricks"][0], 9)
        self.assertEqual(out["Tricks"][0], 10)
        self.assertEqual(out["DDTricks_Diff"][0], 1)
        self.assertIn("ParScore_NS", out.columns)
        self.assertIn("DDScore_4S_N", out.columns)
        self.assertEqual(out["HCP_N"][0], 12)
        quality = normalize_quality_frame(
            out.with_columns(
                pl.lit("10").alias("session_id"),
                pl.lit("100").alias("board_id"),
                pl.lit("7").alias("group_id"),
                pl.lit("70").alias("team_id"),
                *[
                    pl.lit(str(value)).alias(f"Player_ID_{seat}")
                    for seat, value in zip(("N", "E", "S", "W"), (20, 40, 3, 11))
                ],
            ),
            session_dates=_dates(),
        )
        self.assertEqual(quality.height, 1)
        self.assertTrue(set(QUALITY_BOARD_COLUMNS).issubset(quality.columns))

    def test_attach_embedded_dd_metrics_sets_declarer_score(self) -> None:
        raw = pl.DataFrame(
            {
                "PBN": ["N:AKQJT9.AK.AK.AKQ J.QJT98.QJT9.JT9 876.765.8765.876 5432.432.432.5432"],
                "BidLvl": [6],
                "BidSuit": ["S"],
                "Declarer_Direction": ["N"],
                "Result": [0],
                "Dealer": ["N"],
                "Vul": ["None"],
                "DD_N_C": [13],
                "DD_N_D": [13],
                "DD_N_H": [13],
                "DD_N_N": [13],
                "DD_N_S": [13],
                "DD_E_C": [0],
                "DD_E_D": [0],
                "DD_E_H": [0],
                "DD_E_N": [0],
                "DD_E_S": [0],
                "DD_S_C": [13],
                "DD_S_D": [13],
                "DD_S_H": [13],
                "DD_S_N": [13],
                "DD_S_S": [13],
                "DD_W_C": [0],
                "DD_W_D": [0],
                "DD_W_H": [0],
                "DD_W_N": [0],
                "DD_W_S": [0],
            }
        )
        out = attach_embedded_dd_metrics(raw)
        self.assertEqual(out["DD_Tricks"][0], 13)
        self.assertGreater(out["ParScore_NS"][0], 0)

    def test_lancelot_dd_audit_sample_is_ten_percent(self) -> None:
        pbns = [f"deal-{index:02d}" for index in range(10)]
        self.assertEqual(len(_select_lancelot_dd_audit_pbns(pbns, 0.1)), 1)
        self.assertEqual(_select_lancelot_dd_audit_pbns(pbns, 0), [])
        self.assertEqual(_select_lancelot_dd_audit_pbns(pbns, 0.1), _select_lancelot_dd_audit_pbns(pbns, 0.1))

    def test_lancelot_dd_audit_accepts_matching_ddss_table(self) -> None:
        from endplay.types import Deal

        pbn = "N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"
        _ff_lib, augment_lib = _import_mlbridge()
        table = augment_lib.solve_dd_for_deals([Deal(pbn)])[0]
        columns = _ddss_columns_from_table(table)
        frame = pl.DataFrame({"PBN": [pbn], **{name: [value] for name, value in columns.items()}})
        self.assertEqual(_audit_lancelot_dd_sample(frame, rate=1.0), 1)
        corrected, force_pbns = _apply_lancelot_dd_audit(frame, rate=1.0)
        self.assertEqual(int(corrected["DD_N_S"][0]), columns["DD_N_S"])
        self.assertEqual(force_pbns, set())

    def test_lancelot_dd_audit_rejects_mismatch(self) -> None:
        from endplay.types import Deal

        pbn = "N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"
        _ff_lib, augment_lib = _import_mlbridge()
        table = augment_lib.solve_dd_for_deals([Deal(pbn)])[0]
        columns = _ddss_columns_from_table(table)
        columns["DD_N_S"] = (columns["DD_N_S"] + 1) % 14
        frame = pl.DataFrame({"PBN": [pbn], **{name: [value] for name, value in columns.items()}})
        with self.assertRaisesRegex(LancelotDDMismatchError, "DD_N_S"):
            _audit_lancelot_dd_sample(frame, rate=1.0)
        corrected, force_pbns = _apply_lancelot_dd_audit(frame, rate=1.0)
        self.assertEqual(
            int(corrected["DD_N_S"][0]), _ddss_columns_from_table(table)["DD_N_S"]
        )
        self.assertEqual(force_pbns, {pbn})

    def test_stale_dd_par_deals_detects_cache_disagreement(self) -> None:
        row = {
            "PBN": ["N:AK..."],
            "Dealer": ["N"],
            "Vul": ["None"],
            **{f"DD_{seat}_{suit}": [7] for seat in "NESW" for suit in "CDHSN"},
        }
        unique = pl.DataFrame(row)
        cache = pl.DataFrame({**row, "DD_N_S": [8], "ParScore": [100]})
        stale = _stale_dd_par_deals(unique, cache)
        self.assertEqual(stale.height, 1)
        same = _stale_dd_par_deals(unique, unique.with_columns(pl.lit(100).alias("ParScore")))
        self.assertEqual(same.height, 0)

    def test_board_ev_columns_use_unique_deal_summaries(self) -> None:
        frame = pl.DataFrame(
            {
                "session_id": ["10", "10"],
                "Board": [1, 1],
                "PBN": ["N:AK.AK.AK.AKQJT9 ...", "N:AK.AK.AK.AKQJT9 ..."],
                "Pair_Declarer_Direction": ["NS", "EW"],
                "Declarer_Direction": ["N", "E"],
                "BidLvl": [4, 2],
                "BidSuit": ["S", "H"],
                "Vul_NS": [False, False],
                "Vul_EW": [False, False],
                "Score_NS": [420, -110],
                "Score_EW": [-420, 110],
                "EV_NS_N_S_4_NV": [400.0, 400.0],
                "EV_EW_E_H_2_NV": [110.0, 110.0],
                "EV_NS_NV_Max": [450.0, 450.0],
                "EV_NS_V_Max": [500.0, 500.0],
                "EV_EW_NV_Max": [140.0, 140.0],
                "EV_EW_V_Max": [200.0, 200.0],
            }
        )
        out = _attach_board_ev_columns(frame)
        self.assertAlmostEqual(out["EV_Score_Declarer"][0], 400.0)
        self.assertAlmostEqual(out["EV_Score_Declarer"][1], 110.0)
        self.assertAlmostEqual(out["EV_Max_Declarer"][0], 450.0)
        self.assertAlmostEqual(out["EV_Max_Declarer"][1], 140.0)
        self.assertIn("MP_EV_Pct_Declarer", out.columns)
        self.assertIn("MP_EV_Max_Pct_Declarer", out.columns)
        self.assertGreaterEqual(out["MP_EV_Pct_Declarer"][0], 0.0)
        self.assertLessEqual(out["MP_EV_Pct_Declarer"][0], 1.0)

    def test_mp_dd_pct_is_matchpoints_for_dd_tricks_at_contract(self) -> None:
        frame = pl.DataFrame(
            {
                "session_id": ["10", "10", "10"],
                "Board": [1, 1, 1],
                "Pair_Declarer_Direction": ["NS", "NS", "EW"],
                "Declarer_Direction": ["N", "S", "E"],
                "Score_NS": [420, 170, -50],
                "Score_EW": [-420, -170, 50],
                "DD_Score_Declarer": [420, 170, 50],
            }
        )
        out = _attach_dd_matchpoints(frame)
        # Field NS scores: 420, 170, -50. 4H DD (+420) beats both others + ties itself.
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][0], 2.5 / 3)
        # 3H DD (+170) beats -50, ties itself, loses to 420.
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][1], 1.5 / 3)
        # EW +50 is the NS -50 score; EW matchpoints of +50 vs [-420, -170, 50].
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][2], 2.5 / 3)
        self.assertNotEqual(out["MP_DD_Pct_Declarer"][0], out["MP_DD_Pct_Declarer"][1])

    def test_sd_cache_hit_skips_hand_record_augmenter(self) -> None:
        pbn = "N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"
        frame = pl.DataFrame(
            {
                "PBN": [pbn, pbn],
                "Dealer": ["N", "N"],
                "Vul": ["None", "None"],
                "Board": [1, 1],
                "Pair_Declarer_Direction": ["NS", "EW"],
            }
        )
        cache_row: dict[str, object] = {"PBN": pbn, "Probs_Trials": 10}
        for pair in ("NS", "EW"):
            for declarer in pair:
                for strain in "SHDCN":
                    for taken in range(14):
                        cache_row[f"Probs_{pair}_{declarer}_{strain}_{taken}"] = 1.0 / 14
        cache = pl.DataFrame([cache_row])
        _ff_lib, augment_lib = _import_mlbridge()
        with (
            mock.patch.object(
                augment_lib,
                "AllHandRecordAugmentations",
                side_effect=AssertionError("must skip AllHandRecordAugmentations"),
            ),
            mock.patch.object(
                augment_lib,
                "identify_best_contracts_by_ev",
                side_effect=AssertionError("must skip identify_best_contracts_by_ev"),
            ),
        ):
            out, cache_out = _attach_sd_ev_from_unique_deals(
                frame,
                hrs_cache_df=cache,
                cache_file_path=None,
                sd_productions=10,
                max_sd_adds=None,
            )
        self.assertIn("EV_NS_N_S_4_NV", out.columns)
        self.assertIn("EV_NS_NV_Max", out.columns)
        self.assertEqual(out.height, 2)
        self.assertIsNotNone(out["EV_NS_N_S_4_NV"][0])
        self.assertNotIn("EV_NS_NV_Max", cache_out.columns)
        self.assertTrue(any(column.startswith("Probs_") for column in cache_out.columns))

    def test_official_hrs_cache_keeps_dd_par_probs_not_ev(self) -> None:
        pbn = "N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"
        cache = pl.DataFrame(
            {
                "PBN": [pbn],
                "Dealer": ["N"],
                "Vul": ["None"],
                "DD_N_C": [6],
                "Probs_Trials": [10],
                "EV_NS_NV_Max": [450.0],
                "EV_NS_N_S_4_NV": [400.0],
            }
        )
        out = _official_hrs_cache(cache)
        self.assertIn("PBN", out.columns)
        self.assertIn("DD_N_C", out.columns)
        self.assertIn("ParScore", out.columns)
        self.assertIn("Probs_Trials", out.columns)
        self.assertNotIn("EV_NS_NV_Max", out.columns)
        self.assertNotIn("EV_NS_N_S_4_NV", out.columns)
        self.assertEqual(out["DD_N_C"][0], 6)
        self.assertEqual(out["Probs_Trials"][0], 10)

    def test_unique_deal_cache_stores_embedded_dd_and_par(self) -> None:
        pbn = "N:QJ93.J5.AKT.J732 K.AQT873.873.A65 T762.K92.QJ64.K9 A854.64.952.QT84"
        dd = {
            "DD_N_C": 6,
            "DD_N_D": 8,
            "DD_N_H": 5,
            "DD_N_N": 6,
            "DD_N_S": 9,
            "DD_E_C": 7,
            "DD_E_D": 5,
            "DD_E_H": 7,
            "DD_E_N": 7,
            "DD_E_S": 4,
            "DD_S_C": 6,
            "DD_S_D": 8,
            "DD_S_H": 5,
            "DD_S_N": 6,
            "DD_S_S": 9,
            "DD_W_C": 7,
            "DD_W_D": 5,
            "DD_W_H": 7,
            "DD_W_N": 7,
            "DD_W_S": 4,
        }
        frame = pl.DataFrame(
            {
                "PBN": [pbn],
                "Dealer": ["N"],
                "Vul": ["None"],
                "Board": [1],
                **{name: [value] for name, value in dd.items()},
            }
        )
        cache_row: dict[str, object] = {"PBN": pbn, "Probs_Trials": 10}
        for pair in ("NS", "EW"):
            for declarer in pair:
                for strain in "SHDCN":
                    for taken in range(14):
                        cache_row[f"Probs_{pair}_{declarer}_{strain}_{taken}"] = 1.0 / 14
        cache = pl.DataFrame([cache_row])
        _ff_lib, augment_lib = _import_mlbridge()
        with mock.patch.object(
            augment_lib,
            "estimate_sd_trick_distributions_for_df",
            side_effect=AssertionError("must not re-solve SD when Probs exist"),
        ):
            _out, cache_out = _attach_sd_ev_from_unique_deals(
                frame,
                hrs_cache_df=cache,
                cache_file_path=None,
                sd_productions=10,
                max_sd_adds=None,
            )
        assert cache_out is not None
        self.assertEqual(cache_out["DD_N_S"][0], 9)
        self.assertIsNotNone(cache_out["ParScore"][0])
        self.assertNotIn("EV_NS_NV_Max", cache_out.columns)

    def test_player_and_pair_aggregates_rank_high_values_first(self) -> None:
        quality = add_session_deal_mismatch(
            normalize_quality_frame(_quality_input(), session_dates=_dates())
        )
        self.assertFalse(quality["Deal_Mismatch"].any())
        players = build_player_sidecar(quality)
        pairs = build_pair_sidecar(quality)
        player_20 = players.filter(pl.col("player_id") == "20").row(0, named=True)
        player_40 = players.filter(pl.col("player_id") == "40").row(0, named=True)
        self.assertEqual(player_20["dd_tricks_diff_avg"], 1.0)
        self.assertIsNone(
            players.filter(pl.col("player_id") == "9").item(
                0, "dd_tricks_diff_avg"
            )
        )
        self.assertEqual(player_40["dd_tricks_diff_avg"], -2.0)
        self.assertLess(
            player_20["DD_Tricks_Diff_Rank"],
            player_40["DD_Tricks_Diff_Rank"],
        )
        self.assertEqual(player_20["par_suit_rate"], 1.0)
        self.assertEqual(player_40["par_suit_rate"], 0.0)
        self.assertEqual(player_40["sacrifice_rate"], 1.0)
        repeated_pair = pairs.filter(pl.col("pair_id") == "11_40").row(0, named=True)
        self.assertEqual(repeated_pair["Board_Rows"], 2)
        self.assertEqual(repeated_pair["dd_tricks_diff_avg"], -2.0)
        self.assertEqual(repeated_pair["par_contract_rate"], 0.0)
        self.assertEqual(repeated_pair["par_suit_rate"], 0.0)
        self.assertEqual(repeated_pair["sacrifice_rate"], 1.0)

    def test_lead_columns_default_to_null_without_lead_data(self) -> None:
        result = normalize_quality_frame(_quality_input(), session_dates=_dates())
        self.assertEqual(result.schema["DD_Lead_Cost"], pl.UInt8)
        self.assertEqual(result.schema["Lead_Is_DD_Best"], pl.Boolean)
        self.assertEqual(result.schema["SD_Lead_Cost"], pl.Float32)
        for column in ("DD_Lead_Cost", "Lead_Is_DD_Best", "SD_Lead_Cost"):
            self.assertEqual(result[column].null_count(), result.height)

    def test_recorded_lead_without_lead_score_fails(self) -> None:
        frame = _quality_input().with_columns(pl.lit("SA").alias("Lead"))
        with self.assertRaisesRegex(ValueError, "DD_Lead_Cost"):
            normalize_quality_frame(frame, session_dates=_dates())

    def test_lead_scores_credit_the_opening_leader_and_defending_pair(self) -> None:
        # Board 1: N declares, so E (40) leads. Board 2: E declares, S (8) leads.
        frame = _quality_input().with_columns(
            pl.Series("Lead", ["HK", "C2"]),
            pl.Series("DD_Lead_Cost", [2, 0], dtype=pl.UInt8),
            pl.Series("Lead_Is_DD_Best", [False, True]),
            pl.Series("SD_Lead_Cost", [0.5, 0.25], dtype=pl.Float32),
        )
        quality = add_session_deal_mismatch(normalize_quality_frame(frame, session_dates=_dates()))
        self.assertEqual(quality["DD_Lead_Cost"].to_list(), [2, 0])
        players = {
            row["player_id"]: row for row in build_player_sidecar(quality).to_dicts()
        }
        self.assertEqual(players["40"]["lead_cost_avg"], 2.0)
        self.assertEqual(players["40"]["lead_best_rate"], 0.0)
        self.assertEqual(players["40"]["leads_scored"], 1)
        self.assertEqual(players["40"]["sd_lead_cost_avg"], 0.5)
        self.assertEqual(players["8"]["lead_cost_avg"], 0.0)
        self.assertEqual(players["8"]["lead_best_rate"], 1.0)
        self.assertEqual(players["8"]["sd_lead_cost_avg"], 0.25)
        for player_id in ("20", "3", "11", "9"):
            self.assertEqual(players[player_id]["leads_scored"], 0)
            self.assertIsNone(players[player_id]["lead_cost_avg"])
        pairs = {row["pair_id"]: row for row in build_pair_sidecar(quality).to_dicts()}
        self.assertEqual(pairs["11_40"]["lead_cost_avg"], 2.0)
        self.assertEqual(pairs["11_40"]["leads_scored"], 1)
        self.assertEqual(pairs["8_9"]["lead_cost_avg"], 0.0)
        self.assertEqual(pairs["20_3"]["leads_scored"], 0)

    def test_fragments_without_lead_columns_are_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = pathlib.Path(temporary) / "v2.parquet"
            normalize_quality_frame(_quality_input(), session_dates=_dates()).drop(
                "DD_Lead_Cost", "Lead_Is_DD_Best", "SD_Lead_Cost"
            ).write_parquet(path)
            self.assertFalse(_fragment_schema_is_current(path))

    def test_atomic_metadata_is_written_last_and_describes_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            quality = normalize_quality_frame(_quality_input(), session_dates=_dates())
            report = AuditReport(
                source_dir=str(root / "source"),
                cutoff="2025-01-01",
                training_session_count=1,
                cached_session_count=1,
                sessions=(
                    SessionAudit(
                        session_id="10",
                        session_date="2024-01-02",
                        metadata_path="10.json",
                        in_training=True,
                        ranking_present=False,
                        expected_team_ids=(),
                        present_team_ids=(),
                        missing_team_ids=(),
                    ),
                ),
            )
            metadata = write_quality_artifacts(
                quality,
                root / "out",
                cutoff=date(2025, 1, 1),
                source_dir=root / "source",
                audit=report,
                unmapped_seat_count=99,
            )
            out = root / "out"
            parsed = json.loads((out / "ffbridge_quality_metadata.json").read_text())
            self.assertEqual(parsed, metadata)
            self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
            self.assertIn("Sacrifice_Rate_Pct", parsed["metric_definitions"])
            self.assertEqual(parsed["raw_unmapped_seat_count"], 99)
            self.assertGreaterEqual(parsed["raw_unmapped_seat_count"], parsed["unmapped_seat_count"])
            self.assertEqual(parsed["board_rows"], 2)
            self.assertEqual(parsed["deal_mismatch_rows"], 0)
            self.assertIn(
                "Deal_Mismatch", pl.read_parquet_schema(out / "ffbridge_quality_boards.parquet")
            )
            self.assertTrue(all((out / name).is_file() for name in parsed["files"].values()))
            self.assertFalse(list(out.glob(".*.tmp")))

    def test_fetch_missing_skips_read_timeout_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            report = AuditReport(
                source_dir=str(root),
                cutoff="2026-09-09",
                training_session_count=0,
                cached_session_count=1,
                sessions=(
                    SessionAudit(
                        session_id="99",
                        session_date="2026-01-02",
                        metadata_path="99.json",
                        in_training=False,
                        ranking_present=True,
                        expected_team_ids=("1", "2"),
                        present_team_ids=(),
                        missing_team_ids=("1", "2"),
                    ),
                ),
            )
            fake = mock.Mock()

            def scores(team_id: int, session_id: int, **kwargs: object) -> list[dict[str, int]]:
                if int(team_id) == 1:
                    raise requests.exceptions.ReadTimeout("timed out")
                return [{"board": 1}]

            fake.get_team_session_scores.side_effect = scores
            with mock.patch(
                "ffbridge_quality_pipeline._import_ffbridge_lib", return_value=fake
            ):
                writes = fetch_missing_artifacts(
                    report, timeout=0.01, max_attempts=1, workers=1, delay=0
                )
            self.assertEqual(writes, 1)
            written = root / "results" / "teams" / "2" / "session" / "99" / "scores.json"
            self.assertTrue(written.is_file())
            self.assertFalse(
                (root / "results" / "teams" / "1" / "session" / "99" / "scores.json").is_file()
            )

    def test_output_dir_requires_explicit_path_or_environment(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "--output-dir is required"):
                resolve_output_dir(None)
            self.assertEqual(resolve_output_dir(pathlib.Path("chosen")), pathlib.Path("chosen"))


def _one_session_source(root: pathlib.Path) -> pathlib.Path:
    source = root / "data"
    source.mkdir()
    _training(source / "ffbridge_training_data_df.parquet", [])
    _write_json(source / "competitions" / "sessions" / "5.json", {"id": 5, "date": "2026-01-02"})
    _write_json(
        source / "results" / "sessions" / "5" / "ranking.json",
        [
            {
                "orientation": "NS",
                "team": {
                    "id": 50,
                    "orientation": "NS",
                    "player1": {"id": 7, "migrationId": 70},
                    "player2": {"id": 8},
                },
            }
        ],
    )
    _write_json(source / "results" / "teams" / "50" / "session" / "5" / "scores.json", [])
    return source


def _club_rows(session_id: str, club: str, diffs: dict[int, list[int]]) -> list[dict[str, Any]]:
    """One club's board-quality rows: four NS pairs against four EW pairs.

    Boards 1-2 pair NS i with EW i; board 3 with EW i+1, which joins the
    tables into one lineup group. ``diffs[board]`` is DD_Tricks_Diff per table;
    North declares everywhere.
    """
    rows = []
    for board, table_diffs in diffs.items():
        for table, diff in enumerate(table_diffs):
            ew = table if board < 3 else (table + 1) % len(table_diffs)
            players = {
                "N": f"{club}n{table}",
                "S": f"{club}s{table}",
                "E": f"{club}e{ew}",
                "W": f"{club}w{ew}",
            }
            rows.append(
                {
                    "session_id": session_id,
                    "board_id": f"{session_id}-{board}",
                    "Board": board,
                    "group_id": None,
                    "team_id": f"{club}{table}",
                    "Date": date(2026, 10, 13),
                    "Pair_Declarer_Direction": "NS",
                    "Declarer_Direction": "N",
                    **{f"Player_ID_{seat}": players[seat] for seat in SEATS},
                    "Pair_ID_NS": "_".join(sorted((players["N"], players["S"]))),
                    "Pair_ID_EW": "_".join(sorted((players["E"], players["W"]))),
                    "Is_Par_Suit": True,
                    "Is_Sacrifice": False,
                    "Sacrifice_Opportunity": False,
                    "Par_Contract_Score_NS": 1,
                    "Par_Contract_Score_EW": -1,
                    "DD_Tricks_Diff": diff,
                    "DD_Lead_Cost": 1,
                    "Lead_Is_DD_Best": False,
                    "SD_Lead_Cost": None,
                }
            )
    return rows


def _club_quality(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "session_id": pl.String,
            "board_id": pl.String,
            "Board": pl.Int32,
            "group_id": pl.String,
            "team_id": pl.String,
            "Date": pl.Date,
            "Pair_Declarer_Direction": pl.String,
            "Declarer_Direction": pl.String,
            **{f"Player_ID_{seat}": pl.String for seat in SEATS},
            "Pair_ID_NS": pl.String,
            "Pair_ID_EW": pl.String,
            "Is_Par_Suit": pl.Boolean,
            "Is_Sacrifice": pl.Boolean,
            "Sacrifice_Opportunity": pl.Boolean,
            "Par_Contract_Score_NS": pl.Int8,
            "Par_Contract_Score_EW": pl.Int8,
            "DD_Tricks_Diff": pl.Int8,
            "DD_Lead_Cost": pl.UInt8,
            "Lead_Is_DD_Best": pl.Boolean,
            "SD_Lead_Cost": pl.Float32,
        },
    ).select(*QUALITY_BOARD_COLUMNS)


class FFBridgeDealMismatchTests(unittest.TestCase):
    """Results whose club did not play the official deal count for no quality metric."""

    def _frame(self) -> pl.DataFrame:
        # Session 1: club "a" played other hands (+5 everywhere); club "b" is
        # normal except board 3, where three of four tables are far off.
        # Session 2: club "a"'s players again, now on the right deals.
        return _club_quality(
            _club_rows("1", "a", {board: [5, 5, 5, 5] for board in (1, 2, 3)})
            + _club_rows("1", "b", {1: [0, 0, 1, 0], 2: [0, -1, 0, 0], 3: [5, 5, 4, 0]})
            + _club_rows("2", "a", {1: [1, 0, 0, 0], 2: [0, 0, 0, 0], 3: [0, 0, 0, 0]})
        )

    def test_flag_marks_the_club_and_the_board_in_their_session_only(self) -> None:
        flagged = add_session_deal_mismatch(self._frame())
        by_key = flagged.group_by("session_id", "team_id", "Board").agg(
            pl.col("Deal_Mismatch").all()
        )
        club_a_1 = by_key.filter((pl.col("session_id") == "1") & pl.col("team_id").str.starts_with("a"))
        self.assertTrue(club_a_1["Deal_Mismatch"].all())
        self.assertEqual(club_a_1.height, 12)
        club_b = flagged.filter(pl.col("team_id").str.starts_with("b"))
        self.assertEqual(
            club_b.filter(pl.col("Deal_Mismatch"))["Board"].unique().to_list(), [3]
        )
        self.assertFalse(flagged.filter(pl.col("session_id") == "2")["Deal_Mismatch"].any())
        self.assertEqual(int(flagged["Deal_Mismatch"].sum()), 12 + 4)
        # Row order and every other column are unchanged.
        self.assertTrue(flagged.drop("Deal_Mismatch").equals(self._frame()))

    def test_sidecars_leave_flagged_rows_out_of_every_metric(self) -> None:
        flagged = add_session_deal_mismatch(self._frame())
        players = {row["player_id"]: row for row in build_player_sidecar(flagged).to_dicts()}
        # Club "a" North 0 declared +5 three times in session 1 and +1, 0, 0 in session 2.
        self.assertEqual(players["an0"]["dd_tricks_diff_avg"], 1 / 3)
        self.assertEqual(players["an0"]["dd_tricks_declared"], 3)
        self.assertEqual(players["an0"]["Sessions"], 1)
        self.assertEqual(players["an0"]["Board_Rows"], 3)
        # The leader's lead counts also drop the flagged session.
        self.assertEqual(players["ae0"]["leads_scored"], len(
            flagged.filter(~pl.col("Deal_Mismatch") & (pl.col("Player_ID_E") == "ae0"))
        ))
        # Club "b"'s board 3 is left out at all four tables, even the one at DD.
        self.assertEqual(players["bn3"]["dd_tricks_declared"], 2)
        self.assertEqual(players["bn0"]["dd_tricks_declared"], 2)
        self.assertEqual(players["bn0"]["dd_tricks_diff_avg"], 0.0)
        pairs = {row["pair_id"]: row for row in build_pair_sidecar(flagged).to_dicts()}
        self.assertEqual(pairs["an0_as0"]["dd_tricks_diff_avg"], 1 / 3)
        self.assertEqual(pairs["an0_as0"]["par_contract_rate"], 1.0)
        self.assertEqual(pairs["an0_as0"]["Board_Rows"], 3)

    def test_sidecars_require_the_flag(self) -> None:
        with self.assertRaisesRegex(ValueError, "Deal_Mismatch"):
            build_player_sidecar(self._frame())
        with self.assertRaisesRegex(ValueError, "Deal_Mismatch"):
            build_pair_sidecar(self._frame())


class FFBridgeQualityIncrementalTests(unittest.TestCase):
    def test_audit_manifest_reuses_complete_sessions_without_reading_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = _one_session_source(pathlib.Path(temporary))
            manifest = pathlib.Path(temporary) / "audit.json"
            first = audit_historical_cache(source, cutoff=date(2026, 1, 2), manifest_path=manifest)
            self.assertTrue(first.sessions[0].complete)
            self.assertEqual(
                json.loads(manifest.read_text()), {"complete_sessions": {"5": ["50"]}}
            )
            (source / "results" / "teams" / "50" / "session" / "5" / "scores.json").unlink()
            (source / "results" / "sessions" / "5" / "ranking.json").unlink()
            reused = audit_historical_cache(source, cutoff=date(2026, 1, 2), manifest_path=manifest)
            self.assertTrue(reused.sessions[0].complete)
            self.assertEqual(reused.sessions[0].expected_team_ids, ("50",))
            fresh = audit_historical_cache(source, cutoff=date(2026, 1, 2))
            self.assertFalse(fresh.sessions[0].complete)

    def test_identity_cache_reads_only_rankings_it_does_not_cover(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = _one_session_source(pathlib.Path(temporary))
            report = audit_historical_cache(source, cutoff=date(2026, 1, 2))
            cache = pathlib.Path(temporary) / "identity.json"
            self.assertEqual(load_identity_map(report, cache_path=cache), {"7": "70", "8": "8"})
            (source / "results" / "sessions" / "5" / "ranking.json").unlink()
            self.assertEqual(load_identity_map(report, cache_path=cache), {"7": "70", "8": "8"})

    def test_known_unusable_sessions_leave_incomplete_sessions_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary)
            _write_json(
                output / "ffbridge_quality_metadata.json",
                {
                    "unsupported_sessions": [
                        {"session_id": "1", "reason": "Raw session has no board rows"},
                        {"session_id": "2", "reason": INCOMPLETE_SESSION_REASON},
                    ]
                },
            )
            self.assertEqual(
                known_unusable_sessions(output), {"1": "Raw session has no board rows"}
            )
            self.assertEqual(known_unusable_sessions(output / "missing"), {})

    def test_build_fragments_reuses_fragments_and_skips_known_unusable(self) -> None:
        def audit(session_id: str, *, in_training: bool = False) -> SessionAudit:
            return SessionAudit(
                session_id=session_id,
                session_date="2024-01-02",
                metadata_path="",
                in_training=in_training,
                ranking_present=True,
                expected_team_ids=("1",),
                present_team_ids=("1",),
                missing_team_ids=(),
            )

        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary)
            fragment = normalize_quality_frame(_quality_input(), session_dates=_dates())
            (output / "session_fragments").mkdir()
            fragment.write_parquet(output / "session_fragments" / "10.parquet")
            report = AuditReport(
                source_dir=str(output / "source"),
                cutoff="2024-12-31",
                training_session_count=1,
                cached_session_count=3,
                sessions=(audit("10"), audit("11"), audit("12", in_training=True)),
            )
            with mock.patch("ffbridge_quality_pipeline._import_mlbridge") as imported:
                fragments, unmapped, unsupported = build_historical_fragments(
                    report,
                    output,
                    _dates(),
                    show_progress=False,
                    known_unsupported={"11": "Raw session has no board rows"},
                )
            imported.assert_not_called()
            self.assertEqual([frame.height for frame in fragments], [fragment.height])
            self.assertEqual(unmapped, 0)
            self.assertEqual(
                unsupported, [{"session_id": "11", "reason": "Raw session has no board rows"}]
            )

    def test_session_deals_requires_embedded_dd_table(self) -> None:
        frame = pl.DataFrame({"PBN": ["N:..."], "Board": [1], "Vul": ["None"]})
        self.assertIsNone(session_deals(frame))
        with_dd = frame.with_columns(
            *[pl.lit(7).alias(column) for column in EMBEDDED_DD_COLUMNS]
        )
        deals = session_deals(pl.concat([with_dd, with_dd]))
        self.assertEqual(deals.select("PBN", "Dealer", "Vul").rows(), [("N:...", "N", "None")])

    def test_dd_audit_solves_only_deals_missing_from_solved_dd(self) -> None:
        def table(value: int) -> dict[str, int]:
            return {column: value for column in EMBEDDED_DD_COLUMNS}

        frame = pl.DataFrame(
            [{"PBN": "known", **table(5)}, {"PBN": "new", **table(5)}]
        )
        solved_dd = pl.DataFrame([{"PBN": "known", **table(6)}])
        with mock.patch(
            "ffbridge_quality_pipeline.solve_ddss_tables",
            return_value=pl.DataFrame([{"PBN": "new", **table(4)}]),
        ) as solve:
            corrected, force_pbns = _apply_lancelot_dd_audit(
                frame, rate=1.0, solved_dd=solved_dd, quiet=True
            )
        solve.assert_called_once_with(["new"])
        by_pbn = {row["PBN"]: row["DD_N_S"] for row in corrected.iter_rows(named=True)}
        self.assertEqual(by_pbn, {"known": 6, "new": 4})
        self.assertEqual(force_pbns, {"new"})


if __name__ == "__main__":
    unittest.main()

