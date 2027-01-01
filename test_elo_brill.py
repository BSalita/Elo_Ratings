from __future__ import annotations

import math
import unittest

import numpy as np
import polars as pl

import brill_deviations
import elo_brill
from acbl_display_scale import display_scale
from elo_common import DEFAULT_ELO


def _board_rows(scores: dict[str, list[int]], tournament_id: str = "t1", event_time: str = "2026-11-01T11:00:00+00:00",
                declarers: list[str] | None = None, types: dict[str, str] | None = None) -> pl.DataFrame:
    """Augmented-looking board rows: one per player per board, scores listed by board."""
    rows = []
    for player, per_board in scores.items():
        for index, score in enumerate(per_board):
            declarer = (declarers or ["S"] * len(per_board))[index]
            rows.append({
                "tournament_id": tournament_id, "Event": "Daily MP — 2026-11-01", "Event_Type": "Daily MP",
                "Scoring": "MP", "Event_Time": event_time, "Date": event_time[:10],
                "Boards_In_Event": len(per_board), "Board": index + 1,
                "Player_ID": player, "Player_Name": player.split(":")[1],
                "Player_Type": (types or {}).get(player, elo_brill.HUMAN), "Table": 1, "Site_Rank": None,
                "Declarer_Direction": declarer, "Score_NS": score,
                "DD_Tricks_Diff": 1 if score > 0 else -1,
                "DD_Lead_Cost": 0 if score > 0 else 2, "Lead_Is_DD_Best": score > 0,
                "Is_Par_Contract": score > 0, "Is_Par_Suit": True, "Is_Par_Score": score >= 100,
                "Par_Diff_NS": score - 100, "Sacrifice_Opportunity": False, "Is_Sacrifice": False,
                # 1NT by the declarer: made when the score is positive, one down otherwise.
                "BidLvl": 1, "BidSuit": "N", "Dbl": "", "Vul": "None", "DD_Tricks": 7 if score > 0 else 6,
                "ParScore_NS": 100, "Dealer": "S", "Contract": "1N",
                # South (12 HCP, 3-3-3-4) opens 1NT, off-system (15-17), on the first board only.
                "PBN": "N:AKQJ.AKQ.AKQ.AKQ 5432.432.432.432 T98.T98.T98.T987 76.J765.J765.J65",
                "Auction": ("1N P P P" if index == 0 else "P P P P"),
            })
    frame = pl.DataFrame(rows, schema_overrides={"Site_Rank": pl.Int32})
    return brill_deviations.add_deviation_flags(elo_brill.add_bidding_scores(elo_brill.add_field_scores(frame)))


def _contract_rows(tables: list[tuple[str, int | None, str | None, str, int | None, str]], vul: str = "None") -> pl.DataFrame:
    """One board: (player, level, strain, declarer, double-dummy tricks, double) per table."""
    return pl.DataFrame([
        {"tournament_id": "t1", "Board": 1, "Player_ID": player, "BidLvl": level, "BidSuit": strain,
         "Declarer_Direction": declarer or None, "DD_Tricks": tricks, "Dbl": dbl, "Vul": vul}
        for player, level, strain, declarer, tricks, dbl in tables
    ], schema_overrides={"BidLvl": pl.Int32, "DD_Tricks": pl.Int32})


class IdentityTests(unittest.TestCase):
    def test_human_id_is_stable_and_hides_the_account_id(self) -> None:
        a = elo_brill.player_identity({"participant_type": "human", "user_id": "abc-123", "display_name": "Ann"})
        b = elo_brill.player_identity({"participant_type": "human", "user_id": "abc-123", "display_name": "Ann B"})
        self.assertEqual(a[0], b[0])
        self.assertNotIn("abc-123", a[0])
        self.assertEqual(a[1:], ("Ann", elo_brill.HUMAN))

    def test_robot_is_its_robot_name(self) -> None:
        self.assertEqual(
            elo_brill.player_identity({"participant_type": "robot", "robot_name": "WBridge5", "display_name": "WBridge5"}),
            ("R:WBridge5", "WBridge5", elo_brill.ROBOT),
        )

    def test_event_type_drops_the_date(self) -> None:
        self.assertEqual(elo_brill.event_type("Daily MP — 2026-11-13"), "Daily MP")
        self.assertEqual(elo_brill.event_type("Daily IMP - strongest hand — 2026-11-13"), "Daily IMP - strongest hand")
        self.assertEqual(elo_brill.event_type("EBU Sunday"), "EBU Sunday")


class BiddingScoreTests(unittest.TestCase):
    def test_contract_score_follows_the_laws(self) -> None:
        cases = [
            ((4, "S", 10, False, ""), 420), ((4, "S", 11, True, ""), 650), ((3, "N", 9, False, ""), 400),
            ((2, "S", 9, False, ""), 140), ((1, "N", 7, False, ""), 90), ((5, "C", 11, True, ""), 600),
            ((6, "H", 12, False, ""), 980), ((7, "N", 13, True, ""), 2220),
            ((4, "S", 9, False, ""), -50), ((4, "S", 7, True, ""), -300),
            ((2, "H", 8, False, "X"), 470), ((2, "H", 9, True, "X"), 870), ((1, "N", 7, False, "XX"), 560),
            ((1, "N", 8, False, "XX"), 760),
            ((4, "S", 7, False, "X"), -500), ((4, "S", 6, False, "X"), -800), ((4, "S", 7, True, "X"), -800),
            ((3, "N", 7, False, "XX"), -600), ((3, "N", 6, False, "XX"), -1000),
        ]
        for args, score in cases:
            self.assertEqual(elo_brill.contract_score(*args), score, args)

    def test_contracts_are_compared_double_dummy_with_the_other_tables(self) -> None:
        frame = elo_brill.add_bidding_scores(_contract_rows([
            ("H:game", 4, "S", "S", 10, ""),      # +420
            ("H:part", 2, "S", "S", 10, ""),      # +170
            ("H:part2", 2, "S", "N", 10, ""),     # +170
            ("H:sac", 5, "D", "E", 9, "X"),       # East two down doubled, NS +300
            ("H:pass", None, None, "", None, ""),  # 0
        ]))
        got = {r["Player_ID"]: r for r in frame.iter_rows(named=True)}
        self.assertEqual({p: r["Bid_Score_NS"] for p, r in got.items()},
                         {"H:game": 420, "H:part": 170, "H:part2": 170, "H:sac": 300, "H:pass": 0})
        # 420 v 170, 170, 300, 0 = 6, 6, 3, 9 IMPs.
        self.assertEqual(got["H:game"]["Bid_IMP_NS"], 6.0)
        self.assertEqual(got["H:game"]["Bid_Pct_NS"], 100.0)
        self.assertEqual(got["H:part"]["Bid_Pct_NS"], 37.5)
        self.assertAlmostEqual(float(frame["Bid_IMP_NS"].sum()), 0.0)
        # 2S by North and by South is the same contract: the most common one.
        self.assertEqual({p for p, r in got.items() if r["Is_Field_Contract"]}, {"H:part", "H:part2"})

    def test_bidding_ranking_orders_by_bid_imps(self) -> None:
        boards = _board_rows({"H:a": [100, 100], "H:b": [-50, 100], "H:c": [-50, -50]})
        sessions = elo_brill.rate_sessions(elo_brill.session_table(boards))
        table = elo_brill.order_for_ranking(elo_brill.leaderboard(boards, sessions, (DEFAULT_ELO, 1.0)), "Bidding")
        self.assertEqual(table.columns[:8], ["Bidding_Rank", "Player_Name", "Type", "Events_Left", "Bid_IMP_Avg", "Bid_IMP_HW", "Bid_Pct", "Field_Contract_Rate_Pct"])
        self.assertEqual(table["Player_Name"].to_list(), ["a", "b", "c"])
        self.assertEqual(table["Bidding_Rank"].to_list(), [1, 2, 3])


class RetiredEventTests(unittest.TestCase):
    def test_retired_events_count_for_nothing_and_others_stay(self) -> None:
        keep = _board_rows({"robot:A": [100, -50], "robot:B": [-50, 100]})
        gone = pl.concat([
            _board_rows({"robot:A": [100], "robot:C": [-50]}, tournament_id=f"old{n}").with_columns(pl.lit(name).alias("Event_Type"))
            for n, name in enumerate(elo_brill.RETIRED_EVENT_TYPES)])
        left = elo_brill.without_retired_events(pl.concat([gone, keep]))
        self.assertEqual(left["tournament_id"].unique().to_list(), ["t1"])
        self.assertEqual(left.height, keep.height)


class FieldScoreTests(unittest.TestCase):
    def test_imp_scale_is_the_wbf_table_at_every_band_edge(self) -> None:
        # (difference, IMPs) at each band's bottom and top edge: WBF table and Brill's js/scoring.js.
        top = [10, 40, 80, 120, 160, 210, 260, 310, 360, 420, 490, 590, 740, 890, 1090, 1290,
               1490, 1740, 1990, 2240, 2490, 2990, 3490, 3990]
        bottom = [0, 20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100,
                  1300, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000]
        for n, lo in enumerate(bottom):
            self.assertEqual(int(elo_brill.imps(lo)), n, lo)
            self.assertEqual(int(elo_brill.imps(-lo)), -n, -lo)
        for n, hi in enumerate(top):
            self.assertEqual(int(elo_brill.imps(hi)), n, hi)
            self.assertEqual(int(elo_brill.imps(-hi)), -n, -hi)
        self.assertEqual(int(elo_brill.imps(7600)), 24)
        self.assertEqual(elo_brill.imps(np.array([0, 10, 20, 40, 50, 80, 90])).tolist(), [0, 0, 1, 1, 2, 2, 3])

    def test_cross_imps_at_band_edges(self) -> None:
        # 10 points is a push in IMPs; 40 is 1; 80 is 2.
        self.assertEqual(elo_brill.cross_imps(np.array([420, 410])).tolist(), [0.0, 0.0])
        self.assertEqual(elo_brill.cross_imps(np.array([140, 100])).tolist(), [1.0, -1.0])
        self.assertEqual(elo_brill.cross_imps(np.array([-50, -130])).tolist(), [2.0, -2.0])

    def test_cross_imps_are_the_mean_against_the_other_tables(self) -> None:
        imps = elo_brill.cross_imps(np.array([620, 170, -100]))
        # 620 v 170 = 450 -> 10 IMPs; 620 v -100 = 720 -> 12; 170 v -100 = 270 -> 7.
        self.assertEqual(imps.tolist(), [11.0, -1.5, -9.5])
        self.assertAlmostEqual(float(imps.sum()), 0.0)

    def test_matchpoint_percentage_shares_ties(self) -> None:
        frame = _board_rows({"H:a": [100], "H:b": [100], "H:c": [-50]})
        pct = dict(zip(frame["Player_ID"], frame["Pct_NS"]))
        self.assertEqual(pct, {"H:a": 75.0, "H:b": 75.0, "H:c": 0.0})

    def test_single_table_board_has_no_percentage(self) -> None:
        frame = _board_rows({"H:a": [100]})
        self.assertIsNone(frame["Pct_NS"][0])


class EloTests(unittest.TestCase):
    def test_first_event_moves_ratings_by_k_times_score_minus_half(self) -> None:
        boards = _board_rows({"H:a": [100, 100], "H:b": [0, 0], "H:c": [-100, -100]})
        rated = elo_brill.rate_sessions(elo_brill.session_table(boards), k_factor=32)
        after = dict(zip(rated["Player_ID"], rated["Elo_After"]))
        self.assertAlmostEqual(after["H:a"], DEFAULT_ELO + 16)
        self.assertAlmostEqual(after["H:b"], DEFAULT_ELO)
        self.assertAlmostEqual(after["H:c"], DEFAULT_ELO - 16)
        self.assertEqual(rated["Elo_Before"].to_list(), [DEFAULT_ELO] * 3)

    def test_ratings_carry_into_the_next_event_in_time_order(self) -> None:
        first = _board_rows({"H:a": [100], "H:b": [-100]}, "t1", "2026-11-01T11:00:00+00:00")
        second = _board_rows({"H:a": [100], "H:b": [-100]}, "t2", "2026-11-02T11:00:00+00:00")
        rated = elo_brill.rate_sessions(elo_brill.session_table(pl.concat([second, first])))
        a = rated.filter(pl.col("Player_ID") == "H:a").sort("Event_Time")
        self.assertEqual(a["tournament_id"].to_list(), ["t1", "t2"])
        self.assertAlmostEqual(a["Elo_Before"][1], a["Elo_After"][0])
        # The favourite gains less the second time.
        self.assertLess(a["Elo_Delta"][1], a["Elo_Delta"][0])

    def test_partial_event_counts_in_proportion_to_boards_played(self) -> None:
        full = _board_rows({"H:a": [100, 100], "H:b": [-100, -100]})
        partial = full.filter(~((pl.col("Player_ID") == "H:a") & (pl.col("Board") == 2)))
        partial = elo_brill.add_field_scores(partial.drop("Pct_NS", "IMP_NS"))
        rated = elo_brill.rate_sessions(elo_brill.session_table(partial), k_factor=32)
        delta = dict(zip(rated["Player_ID"], rated["Elo_Delta"]))
        self.assertAlmostEqual(delta["H:a"], 8.0)  # half the boards, half the K


class RatingRangeTests(unittest.TestCase):
    """Elo_HW: the 95% range of a rating from the luck of the deals."""

    scale = (DEFAULT_ELO, 20.0)          # 400 / 20: one rating point shows as 20

    def setUp(self) -> None:
        # Four events; ann finishes only half of the third.
        self.events = [_board_rows({"H:ann": ann, "H:bob": [50, 50], "R:bot": [-50, 120]}, f"t{day}",
                                   f"2026-11-0{day}T11:00:00+00:00", types={"R:bot": elo_brill.ROBOT})
                       for day, ann in enumerate(([200, 200], [-100, 200], [200, 200], [-100, -100]), start=1)]
        self.events[2] = self.events[2].filter(~((pl.col("Player_ID") == "H:ann") & (pl.col("Board") == 2)))
        self.boards = pl.concat(self.events)

    def test_formula_on_a_small_history(self) -> None:
        # Changes +10, -6, +4 at steps 32, 29.2119, 27.0449. Each later event takes back K x ln(10)/400/4 of an error.
        pull = math.log(10) / 1600
        k2, k3 = 32 / math.sqrt(1.2), 32 / math.sqrt(1.4)
        by_hand = 100 * (1 - k2 * pull) ** 2 * (1 - k3 * pull) ** 2 + 36 * (1 - k3 * pull) ** 2 + 16
        got = None
        for n, change in enumerate((10.0, -6.0, 4.0)):
            got = elo_brill.luck_variance(got, elo_brill.k_for(n), change)
        self.assertAlmostEqual(got, by_hand)
        self.assertAlmostEqual(got, 134.0167, places=3)

    def test_leaderboard_range_follows_from_the_changes_of_the_rating(self) -> None:
        for options in ({}, {"exclude_psych": True}, {"board_left_lost": True}, {"exclude_psych": True, "board_left_lost": True}):
            boards, sessions = elo_brill.rated_selection(self.boards, **options)
            table = elo_brill.leaderboard(boards, sessions, self.scale)
            for row in table.iter_rows(named=True):
                changes = sessions.filter(pl.col("Player_ID") == row["Player_ID"]).sort("Event_Time")["Elo_Delta"].to_list()
                # An event whose boards were all flagged is not rated: it moves nothing and takes nothing back.
                changes = [change for change in changes if change]
                shrink = [1 - elo_brill.k_for(n) * math.log(10) / 1600 for n in range(len(changes))]
                variance = sum((change * math.prod(shrink[n + 1:])) ** 2 for n, change in enumerate(changes))
                self.assertEqual(row["Elo_HW"], round(1.96 * math.sqrt(variance) * 20), (options, row["Player_Name"]))

    def test_every_ranked_entrant_has_a_range_beside_the_elo(self) -> None:
        for scoring_boards in (self.boards, self.events[0]):
            table = elo_brill.leaderboard(*elo_brill.rated_selection(scoring_boards), self.scale)
            self.assertEqual(table.height, 3)
            self.assertEqual(table["Elo_HW"].null_count(), 0)
            self.assertGreater(table["Elo_HW"].min(), 0)
            self.assertEqual(table.columns[table.columns.index("Elo") + 1], "Elo_HW")
        self.assertIn("Elo_HW", elo_brill.METRIC_DEFINITIONS)

    def test_a_date_window_keeps_the_luck_of_the_earlier_events(self) -> None:
        # The rating of a window is that of its last event, built on the whole history: so is its range.
        boards, sessions = elo_brill.rated_selection(self.boards)
        whole = elo_brill.leaderboard(boards, sessions, self.scale)
        last_day = elo_brill.leaderboard(*(elo_brill.filter_frame(f, date_from="2026-11-04") for f in (boards, sessions)), self.scale)
        self.assertEqual(last_day["Games"].to_list(), [1, 1, 1])
        self.assertEqual(last_day.select("Player_ID", "Elo", "Elo_HW").to_dicts(),
                         whole.select("Player_ID", "Elo", "Elo_HW").to_dicts())


class LeaderboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.types = {"R:bot": elo_brill.ROBOT}
        self.boards = _board_rows(
            {"H:ann": [420, 100, 200], "H:bob": [-50, 100, -100], "R:bot": [170, -100, 50]},
            declarers=["S", "W", "E"], types=self.types,
        )
        self.sessions = elo_brill.rate_sessions(elo_brill.session_table(self.boards))
        self.scale = elo_brill.elo_scale(self.sessions, min_games=1)

    def test_type_column_and_ranks(self) -> None:
        table = elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=1)
        rows = {row["Player_Name"]: row for row in table.to_dicts()}
        self.assertEqual(rows["bot"]["Type"], elo_brill.ROBOT)
        self.assertEqual(rows["ann"]["Type"], elo_brill.HUMAN)
        self.assertEqual(rows["ann"]["Elo_Rank"], 1)
        # Board 1 is declared by South, board 2 defended, board 3 led against.
        self.assertEqual(rows["ann"]["DD_Tricks_Declared"], 1)
        self.assertEqual(rows["ann"]["Boards_Defended"], 2)
        self.assertEqual(rows["ann"]["Leads_Scored"], 1)
        self.assertEqual(rows["ann"]["Lead_Cost_Avg"], 0.0)
        self.assertEqual(rows["bob"]["Lead_Cost_Avg"], 2.0)
        self.assertEqual(rows["ann"]["Leader_Rank"], 1)
        self.assertEqual(rows["ann"]["Par_Contract_Rate_Pct"], 100.0)
        # Defence is the declarer's double-dummy difference with the sign turned.
        self.assertEqual(rows["ann"]["Defense_Tricks_Diff_Avg"], -1.0)

    def test_field_residuals_compare_with_the_other_tables_on_the_board(self) -> None:
        # ann and bob both declared board 1 (South): +1 and -1 double-dummy tricks.
        boards = _board_rows({"H:ann": [100], "H:bob": [-100], "H:cid": [100]}, declarers=["S"])
        boards = boards.with_columns(
            pl.when(pl.col("Player_ID") == "H:cid").then(pl.lit("E")).otherwise(pl.col("Declarer_Direction")).alias("Declarer_Direction"))
        got = {r["Player_ID"]: r for r in elo_brill.add_field_residuals(boards).iter_rows(named=True)}
        self.assertEqual(got["H:ann"]["Declarer_Resid"], 2.0)   # +1 against bob's -1
        self.assertEqual(got["H:bob"]["Declarer_Resid"], -2.0)
        self.assertIsNone(got["H:cid"]["Declarer_Resid"])        # cid defended
        self.assertIsNone(got["H:cid"]["Defense_Resid"])         # no other table defended
        # Par: ann and cid reached par, bob did not -> ann +50 points, bob -100.
        self.assertEqual(got["H:ann"]["Par_Rate_Resid"], 50.0)
        self.assertEqual(got["H:bob"]["Par_Rate_Resid"], -100.0)

    def test_harder_boards_do_not_lower_a_field_rank(self) -> None:
        # ann played only a hard board where every declarer lost 2 tricks and she lost 1;
        # bob played only an easy board where every declarer gained 1 and he gained 1.
        hard = _board_rows({"H:ann": [100], "H:x": [100], "H:y": [100]}, tournament_id="hard")
        easy = _board_rows({"H:bob": [100], "H:p": [100], "H:q": [100]}, tournament_id="easy",
                           event_time="2026-11-02T11:00:00+00:00")
        hard = hard.with_columns(pl.when(pl.col("Player_ID") == "H:ann").then(-1).otherwise(-2).cast(easy["DD_Tricks_Diff"].dtype).alias("DD_Tricks_Diff"))
        boards = pl.concat([hard, easy])
        sessions = elo_brill.rate_sessions(elo_brill.session_table(boards))
        table = elo_brill.leaderboard(boards, sessions, elo_brill.elo_scale(sessions, min_games=1), min_games=1)
        rows = {r["Player_Name"]: r for r in table.to_dicts()}
        self.assertLess(rows["ann"]["DD_Tricks_Diff_Avg"], rows["bob"]["DD_Tricks_Diff_Avg"])
        self.assertEqual(rows["ann"]["Declarer_vs_Field"], 1.0)
        self.assertEqual(rows["bob"]["Declarer_vs_Field"], 0.0)
        self.assertEqual(rows["ann"]["Declarer_Rank"], 1)

    def test_off_system_columns(self) -> None:
        table = elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=1)
        rows = {row["Player_Name"]: row for row in table.to_dicts()}
        # Every player bid 3 boards; the 1NT on board 1 is flagged for all.
        self.assertEqual(rows["ann"]["Boards_Bid"], 3)
        self.assertEqual(rows["ann"]["OffSys_Boards"], 1)
        self.assertAlmostEqual(rows["ann"]["OffSys_Per_100"], 33.33)
        # ann: flagged board 100% against the field, boards 2 and 3 75% and 100% -> +12.5.
        self.assertEqual(rows["ann"]["OffSys_Pct"], 100.0)
        self.assertEqual(rows["ann"]["OffSys_Pct_Effect"], 12.5)
        self.assertEqual(rows["ann"]["OffSys_Rank"], 1)
        flagged = elo_brill.player_offsys_boards(self.boards, "H:ann")
        self.assertEqual(flagged["Board"].to_list(), [1])
        self.assertIn("tournament=t1&entrant=ann", flagged["Postmortem_URL"][0])
        ordered = elo_brill.order_for_ranking(table, "Off-system calls")
        self.assertEqual(ordered.columns[:5], ["OffSys_Rank", "Player_Name", "Type", "Events_Left", "OffSys_Per_100"])

    def test_exclude_psych_rerates_only_entrants_with_flagged_boards(self) -> None:
        # Board 1 (a 12-count 1NT) is flagged for everyone in the fixture; flag it for ann only.
        boards = self.boards.with_columns((pl.col("Is_OffSys") & (pl.col("Player_ID") == "H:ann")).alias("Is_OffSys"))
        _, plain = elo_brill.rated_selection(boards)
        _, excluded = elo_brill.rated_selection(boards, exclude_psych=True)
        self.assertTrue(plain.equals(elo_brill.rate_sessions(elo_brill.session_table(boards))))
        others = pl.col("Player_ID") != "H:ann"
        self.assertTrue(plain.filter(others).equals(excluded.filter(others)))     # bob and the robot do not move
        ann0 = plain.filter(~others).row(0, named=True)
        ann1 = excluded.filter(~others).row(0, named=True)
        # The event is shown as it was played: only the ratings differ.
        ratings = {"Elo_Before", "Elo_After", "Elo_Delta", "Elo_Luck_Var"}
        self.assertEqual({k: v for k, v in ann1.items() if k not in ratings},
                         {k: v for k, v in ann0.items() if k not in ratings})
        # ann's flagged board was her best (100%); without it her score is 87.5%, against the same field.
        self.assertLess(ann1["Elo_After"], ann0["Elo_After"])
        self.assertAlmostEqual(ann1["Elo_After"], elo_brill.calculate_elo_from_percentage(
            ann0["Elo_Before"], 87.5, ann0["Field_Elo"], k_factor=elo_brill.k_for(0) * 2 / 3))
        # every board flagged in her only event: it is shown as played, she has no rating and no place on the list
        all_flagged = self.boards.with_columns((pl.col("Player_ID") == "H:ann").alias("Is_OffSys"))
        _, rated = elo_brill.rated_selection(all_flagged, exclude_psych=True)
        ann2 = rated.filter(~others).row(0, named=True)
        self.assertEqual((ann2["Boards"], ann2["Pct_Rank"], ann2["Elo_After"]), (3, ann0["Pct_Rank"], None))
        table = elo_brill.leaderboard(all_flagged, rated, self.scale, min_games=1)
        self.assertEqual(sorted(table["Player_Name"].to_list()), ["bob", "bot"])
        # the same in a second event: her rating stays where the first one left it
        second = all_flagged.with_columns(
            pl.lit("t2").alias("tournament_id"), pl.lit("2026-11-02T11:00:00+00:00").alias("Event_Time"))
        _, both = elo_brill.rated_selection(pl.concat([boards, second]), exclude_psych=True)
        first, last = both.filter(~others).sort("Event_Time").to_dicts()
        self.assertEqual(first["Elo_After"], ann1["Elo_After"])
        self.assertEqual((last["Elo_After"], last["Elo_Delta"]), (ann1["Elo_After"], 0.0))
        # nothing flagged: unchanged
        none = self.boards.with_columns(pl.lit(False).alias("Is_OffSys"))
        self.assertTrue(elo_brill.rated_selection(none)[1].equals(elo_brill.rated_selection(none, exclude_psych=True)[1]))

    def _left_event(self) -> pl.DataFrame:
        """Three boards; ann finished only board 1, bob and the robot all of them."""
        boards = _board_rows({"H:ann": [400, 400, 400], "H:bob": [100, -50, 200], "R:bot": [-100, 150, -100]},
                             types={"R:bot": elo_brill.ROBOT})
        kept = boards.filter((pl.col("Player_ID") != "H:ann") | (pl.col("Board") == 1)).drop("Pct_NS", "IMP_NS")
        return elo_brill.add_field_scores(kept)

    def test_board_left_is_the_first_without_a_result_at_its_worst_score(self) -> None:
        boards = self._left_event()
        left = elo_brill.board_left_pct(boards).to_dicts()
        self.assertEqual(left, [{"tournament_id": "t1", "Player_ID": "H:ann", "Board_Left_Pct": 0.0}])
        # three tables tied for the worst result: the tie's percentage, not zero
        tied = pl.concat([_board_rows({"H:x": [100, 100], "H:y": [100, 100], "H:z": [100, 100]})])
        tied = tied.filter((pl.col("Player_ID") != "H:z") | (pl.col("Board") == 1))
        self.assertEqual(elo_brill.board_left_pct(tied)["Board_Left_Pct"].to_list(), [50.0])
        self.assertTrue(elo_brill.board_left_pct(self.boards).is_empty())          # everybody finished

    def test_board_left_counts_as_one_more_board_and_the_later_ones_do_not(self) -> None:
        boards = self._left_event()
        _, plain = elo_brill.rated_selection(boards)
        _, lost = elo_brill.rated_selection(boards, board_left_lost=True)
        ann, others = pl.col("Player_ID") == "H:ann", pl.col("Player_ID") != "H:ann"
        a, b = plain.filter(ann).row(0, named=True), lost.filter(ann).row(0, named=True)
        # 100% on one board of three; with the board left 50% over two boards of three
        self.assertAlmostEqual(a["Elo_After"], elo_brill.calculate_elo_from_percentage(
            a["Elo_Before"], 100.0, a["Field_Elo"], k_factor=elo_brill.k_for(0) * 1 / 3))
        self.assertAlmostEqual(b["Elo_After"], elo_brill.calculate_elo_from_percentage(
            b["Elo_Before"], 50.0, b["Field_Elo"], k_factor=elo_brill.k_for(0) * 2 / 3))
        # only the rating changes: boards, percentage and ranks stay those of the finished boards
        ratings = ("Elo_Before", "Elo_After", "Elo_Delta", "Field_Elo", "Elo_Luck_Var")
        self.assertTrue(plain.drop(ratings).equals(lost.drop(ratings)))
        self.assertTrue(plain.filter(others).equals(lost.filter(others)))          # one event: the others don't move
        table = elo_brill.leaderboard(boards, lost, self.scale, min_games=1)
        self.assertEqual({r["Player_Name"]: r["Events_Left"] for r in table.to_dicts()}, {"ann": 1, "bob": 0, "bot": 0})
        self.assertEqual(table.filter(elo_brill.left_often())["Player_Name"].to_list(), ["ann"])
        edge = pl.DataFrame({"Games": [10, 70, 100, 10], "Events_Left": [1, 7, 9, 0]})              # exactly 10% is marked
        self.assertEqual(edge.select(elo_brill.left_often()).to_series().to_list(), [True, True, False, False])
        for ranking, (rank_column, _) in elo_brill.RANKINGS.items():               # beside the name in every skill ranking
            self.assertEqual(elo_brill.order_for_ranking(table, ranking).columns[:4],
                             [rank_column, "Player_Name", "Type", "Elo" if ranking == "Elo" else "Events_Left"])
        history = elo_brill.player_sessions(lost, "H:ann").row(0, named=True)
        self.assertEqual((history["Boards"], history["Boards_In_Event"], history["Pct"]), (1, 3, 100.0))

    def test_board_left_counts_without_the_psych_boards_too(self) -> None:
        # ann's only finished board is a flagged 1NT: without it only the board she left is rated.
        boards = self._left_event().with_columns((pl.col("Player_ID") == "H:ann").alias("Is_OffSys"))
        ann = pl.col("Player_ID") == "H:ann"
        _, off = elo_brill.rated_selection(boards, exclude_psych=True)
        self.assertIsNone(off.filter(ann)["Elo_After"][0])
        _, on = elo_brill.rated_selection(boards, exclude_psych=True, board_left_lost=True)
        row = on.filter(ann).row(0, named=True)
        self.assertAlmostEqual(row["Elo_After"], elo_brill.calculate_elo_from_percentage(
            DEFAULT_ELO, 0.0, row["Field_Elo"], k_factor=elo_brill.k_for(0) * 1 / 3))

    def test_board_left_changes_nothing_when_everybody_finished(self) -> None:
        for psych in (False, True):
            plain = elo_brill.rated_selection(self.boards, exclude_psych=psych)[1]
            self.assertTrue(plain.equals(elo_brill.rated_selection(self.boards, exclude_psych=psych, board_left_lost=True)[1]))

    def test_min_games_drops_players_before_ranking(self) -> None:
        self.assertTrue(elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=2).is_empty())

    def test_ranking_order_and_display_filters(self) -> None:
        table = elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=1)
        leaders = elo_brill.order_for_ranking(table, "Opening Lead")
        self.assertEqual(leaders.columns[:3], ["Leader_Rank", "Player_Name", "Type"])
        self.assertEqual(leaders["Leader_Rank"].to_list(), sorted(leaders["Leader_Rank"].to_list()))
        robots = elo_brill.filter_players(table, "Robots")
        self.assertEqual(robots["Player_Name"].to_list(), ["bot"])
        # A display filter leaves the rank among all listed players.
        self.assertEqual(robots["Elo_Rank"][0], table.filter(pl.col("Player_Name") == "bot")["Elo_Rank"][0])
        self.assertEqual(elo_brill.filter_players(table, "All", "AN")["Player_Name"].to_list(), ["ann"])

    def test_event_filters(self) -> None:
        self.assertTrue(elo_brill.filter_frame(self.sessions, "Daily IMP").is_empty())
        self.assertEqual(elo_brill.filter_frame(self.sessions, scoring="MP").height, 3)
        self.assertTrue(elo_brill.filter_frame(self.sessions, date_from="2026-11-02").is_empty())

    def test_player_detail_tables(self) -> None:
        history = elo_brill.player_sessions(self.sessions, "H:ann")
        self.assertEqual(history.height, 1)
        self.assertIn("tournament=t1&entrant=ann", history["Postmortem_URL"][0])
        standings = elo_brill.event_standings(self.sessions, "t1")
        self.assertEqual(standings["Player_Name"][0], "ann")


class AcblEquivalentTests(unittest.TestCase):
    """The anchor entrant maps to its ACBL rating; others move by twice their raw Brill difference. All of it is
    shown as the ACBL page shows a club player."""

    def setUp(self) -> None:
        anchor = elo_brill.ACBL_ANCHOR_PLAYER_ID
        self.boards = _board_rows({anchor: [100, 100], "H:ann": [420, 200], "H:bob": [-50, -100]},
                                  types={anchor: elo_brill.ROBOT})
        self.sessions = elo_brill.rate_sessions(elo_brill.session_table(self.boards))
        self.scale = elo_brill.elo_scale(self.sessions, min_games=1)

    def test_anchor_and_conversion(self) -> None:
        table = elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=1)
        rows = {r["Player_ID"]: r for r in table.to_dicts()}
        anchor = rows[elo_brill.ACBL_ANCHOR_PLAYER_ID]
        # A rating of 1547 in ACBL's files reads 1863 on the ACBL page's list of club players.
        self.assertEqual([anchor[column] for column in elo_brill.ACBL_EQUIVALENT_COLUMNS], [1863, 1688, 2026])
        for pid in ("H:ann", "H:bob"):
            r = rows[pid]
            expected = elo_brill.acbl_shown(elo_brill.ACBL_ANCHOR_ELO + 2 * (r["Elo_Raw"] - anchor["Elo_Raw"]))
            # Elo_Raw is rounded, and a rating point is about ten points of the page.
            self.assertLessEqual(abs(r["ACBL_Elo_Est"] - expected), 11.0)
            self.assertLessEqual(abs(r["ACBL_Elo_Hi"] - r["ACBL_Elo_Lo"] - (2026 - 1688)), 1)
        self.assertGreater(rows["H:ann"]["ACBL_Elo_Est"], anchor["ACBL_Elo_Est"])
        self.assertLess(rows["H:bob"]["ACBL_Elo_Est"], anchor["ACBL_Elo_Est"])

    def test_same_as_displayed_difference_times_sd(self) -> None:
        mean, sd = self.scale
        table = elo_brill.leaderboard(self.boards, self.sessions, self.scale, min_games=1)
        rows = {r["Player_ID"]: r for r in table.to_dicts()}
        a, b = rows["H:ann"], rows[elo_brill.ACBL_ANCHOR_PLAYER_ID]
        # 2 x (Brill SD / ACBL SD) x displayed difference, within the rounding of the displayed Elo
        step = 2 * sd / display_scale("club", "player")[1]
        via_display = step * (a["Elo"] - b["Elo"])
        self.assertLessEqual(abs((a["ACBL_Elo_Est"] - b["ACBL_Elo_Est"]) - via_display), step + 1)

    def test_the_estimate_keeps_the_limits_of_the_acbl_page(self) -> None:
        anchor = elo_brill.ACBL_ANCHOR_PLAYER_ID
        table = pl.DataFrame({"Player_ID": [anchor, "H:weak", "H:strong"], "Elo_Raw": [1200.0, 1000.0, 1400.0]})
        sessions = pl.DataFrame({"Player_ID": [anchor], "Event_Time": ["t"], "tournament_id": ["t1"], "Elo_After": [1200.0]})
        rows = elo_brill.acbl_equivalent(table, sessions).select(elo_brill.ACBL_EQUIVALENT_COLUMNS).rows()
        self.assertEqual(rows, [(1863, 1688, 2026), (0, 0, 0), (3500, 3500, 3500)])

    def test_no_anchor_in_view_gives_nulls(self) -> None:
        boards = self.boards.filter(pl.col("Player_ID") != elo_brill.ACBL_ANCHOR_PLAYER_ID)
        sessions = elo_brill.rate_sessions(elo_brill.session_table(boards))
        table = elo_brill.leaderboard(boards, sessions, self.scale, min_games=1)
        self.assertEqual(table["ACBL_Elo_Est"].null_count(), table.height)


class SelectionAndScaleTests(unittest.TestCase):
    """An MP-only or IMP-only view is its own rating, and every view shares one scale."""

    def setUp(self) -> None:
        # ann wins the MP event and loses the IMP event to bob; cat is always in the middle.
        mp = _board_rows({"H:ann": [100], "H:bob": [-100], "H:cat": [0]}, "t1", "2026-11-01T11:00:00+00:00")
        imp = _board_rows({"H:ann": [-100], "H:bob": [100], "H:cat": [0]}, "t2", "2026-11-02T11:00:00+00:00")
        imp = imp.with_columns(pl.lit("IMP").alias("Scoring"), pl.lit("Daily IMP").alias("Event_Type"))
        self.boards = pl.concat([mp, imp])
        self.sessions = elo_brill.rate_sessions(elo_brill.session_table(self.boards))
        self.scale = elo_brill.elo_scale(self.sessions, min_games=1)

    def _elo_raw(self, scoring: str) -> dict[str, float]:
        boards, sessions = elo_brill.rated_selection(self.boards, scoring=scoring)
        table = elo_brill.leaderboard(boards, sessions, self.scale, min_games=1)
        return dict(zip(table["Player_Name"], table["Elo_Raw"]))

    def test_k_falls_with_events_played(self) -> None:
        self.assertEqual(elo_brill.k_for(0), 32.0)
        self.assertAlmostEqual(elo_brill.k_for(15), 16.0)
        self.assertEqual(elo_brill.k_for(10_000), elo_brill.K_FLOOR)
        self.assertTrue(all(elo_brill.k_for(n) >= elo_brill.k_for(n + 1) for n in range(200)))

    def test_one_scoring_is_replayed_over_its_own_events(self) -> None:
        mp, imp, everything = self._elo_raw("MP"), self._elo_raw("IMP"), self._elo_raw("All")
        self.assertAlmostEqual(mp["ann"], DEFAULT_ELO + 16)
        self.assertAlmostEqual(imp["ann"], DEFAULT_ELO - 16)
        # The IMP event starts from 1200 in its own replay, not from ann's MP gain (in the all-event replay it is
        # her second event, from 1216, with the smaller step k_for(1)).
        self.assertTrue(imp["ann"] < everything["ann"] < mp["ann"])

    def test_selection_keeps_only_its_events(self) -> None:
        boards, sessions = elo_brill.rated_selection(self.boards, scoring="IMP")
        self.assertEqual(sessions["tournament_id"].unique().to_list(), ["t2"])
        self.assertEqual(boards["Scoring"].unique().to_list(), ["IMP"])
        self.assertEqual(sessions["Elo_Before"].to_list(), [DEFAULT_ELO] * 3)

    def test_empty_selection_gives_an_empty_leaderboard(self) -> None:
        boards, sessions = elo_brill.rated_selection(self.boards, "No such series")
        self.assertTrue(elo_brill.leaderboard(boards, sessions, self.scale).is_empty())

    def test_scale_is_the_mean_and_spread_of_latest_ratings(self) -> None:
        mean, sd = elo_brill.elo_scale(self.sessions, min_games=1)
        latest = self.sessions.sort("Event_Time").group_by("Player_ID").agg(pl.col("Elo_After").last())["Elo_After"]
        self.assertAlmostEqual(mean, latest.mean())
        self.assertAlmostEqual(sd, latest.std(ddof=0))
        with self.assertRaises(ValueError):
            elo_brill.elo_scale(self.sessions, min_games=3)

    def test_elo_does_not_depend_on_who_is_listed(self) -> None:
        # Two events for everyone, then one more for ann and bob only.
        extra = _board_rows({"H:ann": [100], "H:bob": [-100]}, "t3", "2026-11-03T11:00:00+00:00")
        boards = pl.concat([self.boards, extra])
        sessions = elo_brill.rate_sessions(elo_brill.session_table(boards))
        everyone = elo_brill.leaderboard(boards, sessions, self.scale, min_games=1)
        regulars = elo_brill.leaderboard(boards, sessions, self.scale, min_games=3)
        self.assertEqual(sorted(regulars["Player_Name"].to_list()), ["ann", "bob"])
        elo = dict(zip(everyone["Player_Name"], everyone["Elo"]))
        for row in regulars.to_dicts():
            self.assertEqual(row["Elo"], elo[row["Player_Name"]])
        # The rank is among the listed players.
        self.assertEqual(sorted(regulars["Elo_Rank"].to_list()), [1, 2])

    def test_scale_maps_its_mean_to_1500_and_one_sd_to_400(self) -> None:
        table = elo_brill.leaderboard(self.boards, self.sessions, (DEFAULT_ELO, 16.0), min_games=1)
        raw = dict(zip(table["Player_Name"], zip(table["Elo_Raw"], table["Elo"])))
        self.assertEqual(raw["cat"][1], 1500)  # cat's rating is the scale's mean
        for rating, shown in raw.values():
            # Elo_Raw is shown to one decimal, worth up to 1.25 points on this scale.
            self.assertLessEqual(abs(shown - (1500 + (rating - DEFAULT_ELO) / 16.0 * 400)), 1.5)


if __name__ == "__main__":
    unittest.main()


def test_incomplete_event_needs_ranks_and_the_ranked_field():
    from elo_brill import incomplete_event
    standings = [{"display_name": n, "final_rank": i + 1} for i, n in enumerate(["Ann", "Bob", "Brill", "BEN"])]
    full = [{"Player_Name": n, "Player_ID": pid} for n, pid in
            [("Ann", "H:1"), ("Bob", "H:2"), ("Brill", "R:Brill"), ("BEN", "R:BEN")]]
    assert incomplete_event(full, standings) is None
    # 2026-12-01: only the signed-in user's rows were readable
    assert incomplete_event(full[:1], standings) == "board rows for 1 of 4 ranked entrants"
    # closed, but Brill has not ranked the field yet
    assert incomplete_event(full, [{**s, "final_rank": None} for s in standings]) == "no final ranks yet"
    # an unfinished entrant without a rank is not required
    assert incomplete_event(full, standings + [{"display_name": "Robo", "final_rank": None}]) is None


def test_recent_skipped_events_are_retried():
    from datetime import date
    closed = [
        {"id": "old", "starts_at": "2026-11-01T10:00:00+00:00"},
        {"id": "new", "starts_at": "2026-12-08T10:00:00+00:00"},
        {"id": "built", "starts_at": "2026-12-09T10:00:00+00:00"},
        {"id": "created", "starts_at": None, "created_at": "2026-12-10T08:00:00+00:00"},
    ]
    skipped = {"old": "no board results", "new": "no board results", "created": "no field round"}
    assert elo_brill.skips_to_retry(closed, skipped, date(2026, 12, 12)) == {"new", "created"}
    assert elo_brill.skips_to_retry(closed, skipped, date(2027, 1, 30)) == set()
