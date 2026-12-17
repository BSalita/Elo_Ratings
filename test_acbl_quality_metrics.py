from __future__ import annotations

from datetime import datetime
import unittest

import duckdb
import polars as pl

from acbl_api_server import (
    QUALITY_METRIC_DEFINITIONS,
    SKILL_GATE_DISABLED,
    _missing_lead_columns_sql,
    _required_columns_for_mode,
    acbl_favorites_meta,
)
from clone_elo import empty_clone_ratings, register_clone_ratings
from elo_common import default_min_skill_z
from elo_favorites import load_favorites, process_sql_macros, run_favorite, vetted_prompt_sql


def _quality_fixture() -> pl.DataFrame:
    rows = [
        {
            "Date": datetime(2026, 1, 1),
            "session_id": "session-1",
            "Round": 1,
            "Board": 1,
            "Declarer_Direction": "N",
            "Declarer_Pair_Direction": "NS",
            "BidSuit": "S",
            "ParContracts": [{"Strain": "S"}, {"Strain": "N"}],
            "DD_Tricks_Diff": 2,
            "DD_Score_NS": -100,
            "DD_Score_EW": 100,
            "Par_NS": -100,
            "Par_EW": 100,
            "DD_Score_Declarer": -100,
            "Par_Declarer": -100,
        },
        {
            "Date": datetime(2026, 1, 1),
            "session_id": "session-1",
            "Round": 1,
            "Board": 2,
            "Declarer_Direction": "E",
            "Declarer_Pair_Direction": "EW",
            "BidSuit": "H",
            "ParContracts": [{"Strain": "S"}],
            "DD_Tricks_Diff": -1,
            "DD_Score_NS": 50,
            "DD_Score_EW": -50,
            "Par_NS": 100,
            "Par_EW": -100,
            "DD_Score_Declarer": 40,
            "Par_Declarer": -50,
        },
        {
            "Date": datetime(2026, 1, 1),
            "session_id": "session-1",
            "Round": 1,
            "Board": 3,
            "Declarer_Direction": None,
            "Declarer_Pair_Direction": None,
            "BidSuit": None,
            "ParContracts": None,
            "DD_Tricks_Diff": None,
            "DD_Score_NS": None,
            "DD_Score_EW": 0,
            "Par_NS": 0,
            "Par_EW": 0,
            "DD_Score_Declarer": None,
            "Par_Declarer": None,
        },
    ]
    for row in rows:
        for seat, player_id in zip("NESW", ("1", "2", "3", "4"), strict=True):
            row[f"Player_ID_{seat}"] = player_id
            row[f"Player_Name_{seat}"] = f"Player {seat}"
            row[f"MasterPoints_{seat}"] = 100.0 + int(player_id)
            row[f"Elo_R_{seat}"] = 1500.0 + int(player_id)
        row["Elo_R_NS"] = 1510.0
        row["Elo_R_EW"] = 1490.0
    # Board 1: N declares, E (2) leads. Board 2: E declares, S (3) leads.
    leads = {1: (1, False, 0.5), 2: (0, True, None), 3: (None, None, None)}
    for row in rows:
        row["DD_Lead_Cost"], row["Lead_Is_DD_Best"], row["SD_Lead_Cost"] = leads[row["Board"]]
    return pl.DataFrame(rows).with_columns(
        pl.col("DD_Lead_Cost").cast(pl.UInt8), pl.col("SD_Lead_Cost").cast(pl.Float32)
    )


def _meta(*, rating_type: str = "Players", min_skill_z: float = SKILL_GATE_DISABLED) -> dict:
    return acbl_favorites_meta(
        top_n=10,
        min_sessions=1,
        rating_method="Latest",
        elo_rating_type="Current Rating (End of Session)",
        rating_type=rating_type,
        prior_anchor=None,
        prior_sessions=0,
        min_skill_z=min_skill_z,
        club_or_tournament="club",
    )


def _run(prompt_id: str, meta: dict) -> pl.DataFrame:
    con = duckdb.connect()
    try:
        con.register("self", _quality_fixture())
        register_clone_ratings(con, empty_clone_ratings())
        result, _sql = run_favorite(con, load_favorites("acbl"), prompt_id, meta)
        return result
    finally:
        con.close()


class AcblQualityMetricSqlTests(unittest.TestCase):
    def test_player_sql_applies_pair_metrics_to_members_and_tdd_to_declarer(self) -> None:
        result = _run("Top_Players", _meta())
        players = {row["Player_ID"]: row for row in result.to_dicts()}

        for player_id in ("1", "3"):
            self.assertEqual(players[player_id]["Par_Suit_Rate_Pct"], 100.0)
            self.assertEqual(players[player_id]["Sacrifice_Rate_Pct"], 100.0)
        for player_id in ("2", "4"):
            self.assertEqual(players[player_id]["Par_Suit_Rate_Pct"], 0.0)
            self.assertEqual(players[player_id]["Sacrifice_Rate_Pct"], 0.0)
        self.assertEqual(players["1"]["Par_Contract_Rate_Pct"], 50.0)
        self.assertEqual(players["2"]["Par_Contract_Rate_Pct"], 100.0)
        self.assertEqual(players["1"]["DD_Tricks_Diff_Avg"], 2.0)
        self.assertEqual(players["2"]["DD_Tricks_Diff_Avg"], -1.0)
        self.assertIsNone(players["3"]["DD_Tricks_Diff_Avg"])
        self.assertIsNone(players["4"]["DD_Tricks_Diff_Avg"])

    def test_pair_sql_uses_directional_and_declaration_denominators(self) -> None:
        result = _run("Top_Pairs", _meta(rating_type="Pairs"))
        pairs = {row["Pair_IDs"]: row for row in result.to_dicts()}
        ns = pairs["1-3"]
        ew = pairs["2-4"]

        self.assertEqual(ns["Par_Contract_Rate_Pct"], 50.0)
        self.assertEqual(ew["Par_Contract_Rate_Pct"], 100.0)
        self.assertEqual(ns["Par_Suit_Rate_Pct"], 100.0)
        self.assertEqual(ew["Par_Suit_Rate_Pct"], 0.0)
        self.assertEqual(ns["Sacrifice_Rate_Pct"], 100.0)
        self.assertEqual(ew["Sacrifice_Rate_Pct"], 0.0)
        self.assertEqual(ns["DD_Tricks_Diff_Avg"], 2.0)
        self.assertEqual(ew["DD_Tricks_Diff_Avg"], -1.0)

    def test_required_raw_columns_and_metadata_are_explicit(self) -> None:
        required = set(
            _required_columns_for_mode(
                "Players", "Current Rating (End of Session)"
            )
        )
        self.assertTrue(
            {
                "Declarer_Direction",
                "Declarer_Pair_Direction",
                "BidSuit",
                "ParContracts",
                "DD_Score_NS",
                "DD_Score_EW",
                "Par_NS",
                "Par_EW",
                "DD_Score_Declarer",
                "Par_Declarer",
            }.issubset(required)
        )
        self.assertEqual(
            set(QUALITY_METRIC_DEFINITIONS),
            {
                "DD_Tricks_Diff_Avg",
                "Par_Contract_Rate_Pct",
                "Par_Suit_Rate_Pct",
                "Sacrifice_Rate_Pct",
                "Lead_Cost_Avg",
                "Lead_Best_Pct",
                "Leads_Scored",
                "SD_Lead_Cost_Avg",
            },
        )

    def test_player_sql_credits_leads_to_the_opening_leader(self) -> None:
        result = _run("Top_Players", _meta())
        players = {row["Player_ID"]: row for row in result.to_dicts()}

        self.assertEqual(players["2"]["Lead_Cost_Avg"], 1.0)
        self.assertEqual(players["2"]["Lead_Best_Pct"], 0.0)
        self.assertEqual(players["2"]["Leads_Scored"], 1)
        self.assertEqual(players["2"]["SD_Lead_Cost_Avg"], 0.5)
        self.assertEqual(players["3"]["Lead_Cost_Avg"], 0.0)
        self.assertEqual(players["3"]["Lead_Best_Pct"], 100.0)
        self.assertIsNone(players["3"]["SD_Lead_Cost_Avg"])
        for player_id in ("1", "4"):
            self.assertEqual(players[player_id]["Leads_Scored"], 0)
            self.assertIsNone(players[player_id]["Lead_Cost_Avg"])

    def test_pair_sql_credits_leads_to_the_defending_pair(self) -> None:
        result = _run("Top_Pairs", _meta(rating_type="Pairs"))
        pairs = {row["Pair_IDs"]: row for row in result.to_dicts()}

        self.assertEqual(pairs["2-4"]["Lead_Cost_Avg"], 1.0)
        self.assertEqual(pairs["2-4"]["Leads_Scored"], 1)
        self.assertEqual(pairs["1-3"]["Lead_Cost_Avg"], 0.0)
        self.assertEqual(pairs["1-3"]["Lead_Best_Pct"], 100.0)

    def test_tournament_frames_get_null_lead_columns(self) -> None:
        frame = _quality_fixture().drop("DD_Lead_Cost", "Lead_Is_DD_Best", "SD_Lead_Cost")
        extra = _missing_lead_columns_sql(frame.columns, "tournament")
        self.assertEqual(
            extra,
            [
                "CAST(NULL AS UTINYINT) AS DD_Lead_Cost",
                "CAST(NULL AS BOOLEAN) AS Lead_Is_DD_Best",
                "CAST(NULL AS FLOAT) AS SD_Lead_Cost",
            ],
        )
        con = duckdb.connect()
        try:
            con.register("_full", frame)
            con.execute(f"CREATE TEMP VIEW self AS SELECT *, {', '.join(extra)} FROM _full")
            register_clone_ratings(con, empty_clone_ratings())
            result, _sql = run_favorite(con, load_favorites("acbl"), "Top_Players", _meta())
        finally:
            con.close()
        self.assertTrue(all(value is None for value in result["Lead_Cost_Avg"].to_list()))
        self.assertEqual(set(result["Leads_Scored"].to_list()), {0})

    def test_club_frame_without_lead_columns_fails(self) -> None:
        frame = _quality_fixture().drop("DD_Lead_Cost", "Lead_Is_DD_Best", "SD_Lead_Cost")
        with self.assertRaisesRegex(ValueError, "lacks opening-lead columns"):
            _missing_lead_columns_sql(frame.columns, "club")
        self.assertEqual(
            _missing_lead_columns_sql(frame.columns + ["DD_Lead_Cost", "Lead_Is_DD_Best"], "club"),
            ["CAST(NULL AS FLOAT) AS SD_Lead_Cost"],
        )

    def test_skill_gate_defaults_are_stricter_for_club(self) -> None:
        self.assertEqual(default_min_skill_z("tournament"), 0.0)
        self.assertEqual(default_min_skill_z("Club"), 0.7)
        with self.assertRaises(ValueError):
            default_min_skill_z("league")

    def test_player_sql_skill_gate_is_opt_in(self) -> None:
        sql = vetted_prompt_sql(load_favorites("acbl"), "Top_Players")
        ungated = process_sql_macros(sql, _meta(min_skill_z=SKILL_GATE_DISABLED))
        self.assertIn("(-90.0 <= -90 OR Skill_Z >= -90.0)", ungated)
        gated = process_sql_macros(sql, _meta(min_skill_z=0.0))
        self.assertIn("(0.0 <= -90 OR Skill_Z >= 0.0)", gated)
        disabled = process_sql_macros(sql, _meta(min_skill_z=SKILL_GATE_DISABLED))
        self.assertIn("(-90.0 <= -90 OR Skill_Z >= -90.0)", disabled)


if __name__ == "__main__":
    unittest.main()
