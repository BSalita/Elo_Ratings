import polars as pl
import pytest

import ffbridge_quality_pipeline as q


def boards(n_boards=30):
    rows = []
    for b in range(1, n_boards + 1):
        # 4 tables of one board: declarer N each time; table 1 makes a trick more than the others.
        for t, (ns, ew, tdd, lc) in enumerate([("A", "X", 1.0, 0.0), ("B", "Y", 0.0, 1.0), ("C", "Z", 0.0, 1.0),
                                              ("D", "W", 0.0, 1.0)]):
            rows.append({"session_id": "s1", "board_id": f"{b}", "Board": b, "group_id": "g", "team_id": f"t{t}",
                         "Date": None, "Pair_Declarer_Direction": "NS", "Declarer_Direction": "N",
                         "Player_ID_N": f"{ns}1", "Player_ID_S": f"{ns}2", "Player_ID_E": f"{ew}1", "Player_ID_W": f"{ew}2",
                         "Pair_ID_NS": ns, "Pair_ID_EW": ew, "Is_Par_Suit": True, "Is_Sacrifice": False,
                         "Sacrifice_Opportunity": False, "Par_Contract_Score_NS": 1, "Par_Contract_Score_EW": -1,
                         "DD_Tricks_Diff": tdd, "DD_Lead_Cost": lc, "Lead_Is_DD_Best": True, "SD_Lead_Cost": 0.0,
                         "Deal_Mismatch": False})
    return pl.DataFrame(rows)


def test_player_field_residuals():
    s = q.build_player_sidecar(boards()).filter(pl.col("player_id").is_in(["A1", "B1", "X1", "Y2"]))
    r = {row["player_id"]: row for row in s.iter_rows(named=True)}
    assert r["A1"]["decl_vs_field"] == pytest.approx(1.0)          # 1 - mean(0, 0, 0)
    assert r["B1"]["decl_vs_field"] == pytest.approx(-1 / 3)       # 0 - mean(1, 0, 0)
    assert r["X1"]["def_vs_field"] == pytest.approx(-1.0)          # defenders of table 1
    # Leader against declarer N is E (X1/Y1...): table 1 lead 0 vs mean(1,1,1) = -1.
    assert r["X1"]["lead_vs_field"] == pytest.approx(-1.0)
    assert r["Y2"]["lead_vs_field"] is None                         # W never leads here


def test_min_boards():
    s = q.build_player_sidecar(boards(10))
    assert s["decl_vs_field"].is_null().all()


def test_pair_field_residuals():
    s = q.build_pair_sidecar(boards())
    r = {row["pair_id"]: row for row in s.iter_rows(named=True)}
    assert r["A"]["decl_vs_field"] == pytest.approx(1.0)
    assert r["X"]["def_vs_field"] == pytest.approx(-1.0) and r["X"]["lead_vs_field"] == pytest.approx(-1.0)
