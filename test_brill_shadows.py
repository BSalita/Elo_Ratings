from __future__ import annotations

import polars as pl
import pytest

import brill_deviations
import brill_shadows
import elo_brill
from elo_common import DEFAULT_ELO, K_FACTOR, calculate_elo_from_percentage
from test_elo_brill import _board_rows


def _real(event_type: str = "Daily MP", tournament_id: str = "t1", time: str = "2026-11-01T11:00:00+00:00") -> pl.DataFrame:
    """Three entrants, two boards (board 1: 100, -50, 100; board 2: -50, 100, 100)."""
    rows = _board_rows({"H:ann": [100, -50], "H:bob": [-50, 100], "R:bot": [100, 100]},
                       tournament_id=tournament_id, event_time=time,
                       types={"R:bot": elo_brill.ROBOT})
    return rows.with_columns(pl.lit(event_type).alias("Event_Type"), pl.lit("1N= S").alias("ParContracts"))


def _raw(scores: list[int], tournament_id: str = "t1", pid: str = "S:MortyAI") -> pl.DataFrame:
    rows = []
    for index, score in enumerate(scores):
        made = score > 0
        rows.append({
            "Player_ID": pid, "Player_Name": brill_shadows.SHADOW_ROBOTS[pid]["name"], "Model_Key": "m", "Model": "model",
            "tournament_id": tournament_id, "Board": index + 1, "Contract": "1N", "BidLvl": 1, "BidSuit": "N",
            "Dbl": "", "Declarer_Direction": "S", "Tricks": 7 if made else 6, "Score_NS": score,
            "Auction": "P P P P" if index else "P 1N P P P", "DD_Tricks": 7 if made else 6, "Result_Source": "autoplay",
        })
    return pl.DataFrame(rows, schema=brill_shadows.RAW_SCHEMA)


def _shadows(real: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    return brill_deviations.add_deviation_flags(brill_shadows.shadow_boards(real, raw))


def test_shadow_is_scored_against_the_real_tables_only():
    real = _real()
    sb = _shadows(real, _raw([100, 100]))
    by_board = dict(zip(sb["Board"].to_list(), sb["Pct_NS"].to_list()))
    # board 1: real 100, -50, 100 -> beats one, ties two: (1 + 0.5 * 2) / 3
    assert by_board[1] == pytest.approx(200 / 3)
    assert by_board[2] == pytest.approx(200 / 3)
    imps = dict(zip(sb["Board"].to_list(), sb["IMP_NS"].to_list()))
    assert imps[1] == pytest.approx(float(elo_brill.imps(150)) / 3)


def test_real_rows_do_not_change_with_shadows():
    real = _real()
    sb = _shadows(real, _raw([100, 100]))
    scale = (DEFAULT_ELO, 10.0)
    b0, s0 = elo_brill.rated_selection(real)
    b1, s1 = elo_brill.rated_selection(real, shadow_boards=sb, shadows=("S:MortyAI",))
    real1 = s1.filter(~brill_shadows.shadow_flag())
    assert real1.sort("Player_ID").equals(s0.sort("Player_ID"))
    t0 = elo_brill.leaderboard(b0, s0, scale)
    t1 = elo_brill.leaderboard(b1, s1, scale)
    assert t1.filter(~brill_shadows.shadow_flag()).sort("Player_ID").equals(t0.sort("Player_ID"))
    assert t1.height == t0.height + 1


def test_shadow_rank_is_as_if_entered_and_takes_no_place():
    real = _real()
    sb = _shadows(real, _raw([100, 100]))
    _, sessions = elo_brill.rated_selection(real, shadow_boards=sb, shadows=("S:MortyAI",))
    shadow = sessions.filter(brill_shadows.shadow_flag()).row(0, named=True)
    # bot 100%, ann 50%, bob 50%: the shadow (66.7%) would have been second
    assert shadow["Pct_Rank"] == 2 and shadow["Site_Rank"] == 2
    assert shadow["Field_Size"] == 3
    assert sorted(sessions.filter(~brill_shadows.shadow_flag())["Pct_Rank"].to_list()) == [1, 2, 2]


def test_shadow_elo_uses_the_real_field_rating():
    real = _real()
    sb = _shadows(real, _raw([100, 100]))
    _, sessions = elo_brill.rated_selection(real, shadow_boards=sb, shadows=("S:MortyAI",))
    shadow = sessions.filter(brill_shadows.shadow_flag()).row(0, named=True)
    assert shadow["Field_Elo"] == pytest.approx(DEFAULT_ELO)
    expected = calculate_elo_from_percentage(DEFAULT_ELO, 200 / 3, DEFAULT_ELO, k_factor=K_FACTOR)
    assert shadow["Elo_After"] == pytest.approx(expected)


def test_shadow_event_is_shown_as_played_when_psych_bids_are_excluded():
    real = _real()
    sb = _shadows(real, _raw([100, -50])).with_columns((pl.col("Board") == 2).alias("Is_OffSys"))

    def row(exclude: bool) -> dict:
        _, sessions = elo_brill.rated_selection(real, exclude_psych=exclude, shadow_boards=sb, shadows=("S:MortyAI",))
        return sessions.filter(brill_shadows.shadow_flag()).row(0, named=True)

    played, rated = row(False), row(True)
    ratings = {"Elo_Before", "Elo_After", "Elo_Delta", "Elo_Luck_Var"}
    assert rated["Elo_Luck_Var"] == pytest.approx(rated["Elo_Delta"] ** 2)      # a first event: its change alone
    assert {k: v for k, v in rated.items() if k not in ratings} == {k: v for k, v in played.items() if k not in ratings}
    # Board 1 alone (66.7%) rates it, with half the weight: one of the two boards.
    assert rated["Elo_After"] == pytest.approx(
        calculate_elo_from_percentage(DEFAULT_ELO, 200 / 3, DEFAULT_ELO, k_factor=K_FACTOR / 2))


def test_shadow_leaves_out_events_where_the_entrant_does_not_bid():
    real = pl.concat([_real(), _real("Daily IMP - Declare only", "t2", "2026-11-02T11:00:00+00:00")])
    sb = _shadows(real, pl.concat([_raw([100, 100]), _raw([100, 100], "t2")]))
    assert sb["tournament_id"].unique().to_list() == ["t1"]


def test_shadow_residuals_compare_with_all_real_tables():
    real = _real()
    sb = _shadows(real, _raw([100, 100]))
    boards = elo_brill.add_field_residuals(pl.concat([real, sb], how="diagonal_relaxed"))
    plain = elo_brill.add_field_residuals(real)
    mixed = boards.filter(~brill_shadows.shadow_flag()).sort("Player_ID", "Board")
    assert mixed["Declarer_Resid"].to_list() == plain.sort("Player_ID", "Board")["Declarer_Resid"].to_list()
    # board 1 declared by all three: real DD_Tricks_Diff 1, -1, 1 (mean 1/3); the shadow made it (+0 vs DD)
    shadow_b1 = boards.filter(brill_shadows.shadow_flag() & (pl.col("Board") == 1)).row(0, named=True)
    assert shadow_b1["Declarer_Resid"] == pytest.approx(0 - 1 / 3)


def test_parse_ids_accepts_names_short_names_and_ids():
    known = ["S:MortyAI", "S:MortyAINovel"]
    assert brill_shadows.parse_ids("MortyAINovel, morty ai (replay)", known) == ("S:MortyAI", "S:MortyAINovel")
    assert brill_shadows.parse_ids(["S:MortyAI", "nobody"], known) == ("S:MortyAI",)
    assert brill_shadows.parse_ids(None, known) == ()


def test_raw_from_replay_reads_contracts():
    replay = pl.DataFrame({
        "tournament_id": ["t1", "t1"], "board": [1, 2], "contract": ["4SX", "Pass"], "declarer": ["S", None],
        "tricks": [9, None], "score": [-100, 0], "auction": ["1S P 4S X P P P", "P P P P"],
        "dd_tricks": [10, None], "result_source": ["autoplay", "passout"],
    })
    raw = brill_shadows.raw_from_replay(replay, "S:MortyAI", "Morty AI (replay)", "k", "m")
    assert raw.select("Contract", "BidLvl", "BidSuit", "Dbl", "Declarer_Direction").rows() == [
        ("4SX", 4, "S", "X", "S"), ("Pass", None, None, "", None)]


def test_sort_by_rank_interleaves_replay_rows() -> None:
    # Real entrants ranked 1-3 by Elo; replay A beat everyone (as-if 1), replay B sits between ranks 2 and 3.
    table = pl.DataFrame({
        "Player_Name": ["kel", "ben", "lia", "A", "B"],
        "Type": [elo_brill.HUMAN, elo_brill.ROBOT, elo_brill.ROBOT, brill_shadows.SHADOW_TYPE, brill_shadows.SHADOW_TYPE],
        "Elo_Raw": [1229.0, 1223.0, 1220.0, 1232.0, 1221.0],
        "Elo_Rank": [1, 2, 3, 1, 3],
    })
    ordered = elo_brill.sort_by_rank(table, "Elo_Rank")
    assert ordered["Player_Name"].to_list() == ["A", "kel", "ben", "B", "lia"]
    # two replay rows with the same as-if rank: the better value first
    table = table.with_columns(pl.when(pl.col("Player_Name") == "B").then(1229.5).otherwise(pl.col("Elo_Raw")).alias("Elo_Raw"),
                               pl.when(pl.col("Player_Name") == "B").then(1).otherwise(pl.col("Elo_Rank")).alias("Elo_Rank"))
    assert elo_brill.sort_by_rank(table, "Elo_Rank")["Player_Name"].to_list()[:3] == ["A", "B", "kel"]
    # lower is better (Leader_Rank on Lead_Cost_vs_Field): ties go to the smaller value
    lead = pl.DataFrame({"Player_Name": ["x", "R1", "R2"], "Type": [elo_brill.HUMAN] + [brill_shadows.SHADOW_TYPE] * 2,
                         "Lead_Cost_vs_Field": [0.1, 0.05, 0.02], "Leader_Rank": [1, 1, 1]})
    assert elo_brill.sort_by_rank(lead, "Leader_Rank")["Player_Name"].to_list() == ["R2", "R1", "x"]
