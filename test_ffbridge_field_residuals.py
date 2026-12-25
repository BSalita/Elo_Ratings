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


def test_the_rows_of_all_seats_are_never_built_whole(monkeypatch):
    """Four rows a board for players, two for pairs: 30 million for all sessions, 7 GB when built as one frame."""
    seen, real = [], q._quality_aggregates
    monkeypatch.setattr(q, "_quality_aggregates", lambda frame, column: seen.append(type(frame)) or real(frame, column))
    assert q.build_player_sidecar(boards()).height == 16 and q.build_pair_sidecar(boards()).height == 8
    assert seen == [pl.LazyFrame, pl.LazyFrame]


def test_min_boards():
    s = q.build_player_sidecar(boards(10))
    assert s["decl_vs_field"].is_null().all()


def test_pair_field_residuals():
    s = q.build_pair_sidecar(boards())
    r = {row["pair_id"]: row for row in s.iter_rows(named=True)}
    assert r["A"]["decl_vs_field"] == pytest.approx(1.0)
    assert r["X"]["def_vs_field"] == pytest.approx(-1.0) and r["X"]["lead_vs_field"] == pytest.approx(-1.0)


def club_results(tmp_path, scores):
    """Club board-results rows for boards(): table t of every board declares N with the given DD score."""
    rows = []
    for b in range(1, 31):
        for t, (ns, ew, score, decl) in enumerate(scores):
            rows.append({"session_id": "s1", "Board": b, "Player_ID_N": f"{ns}1", "Player_ID_E": f"{ew}1",
                         "Declarer_Direction": decl, "DD_Score_Declarer": score})
    path = tmp_path / "club.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_dd_scores_join_signs_and_pass(tmp_path):
    path = club_results(tmp_path, [("A", "X", 420, "N"), ("B", "Y", 420, "E"), ("C", "Z", 0, "-"), ("D", "W", None, None)])
    out = q.attach_dd_scores(boards(), path).filter(pl.col("Board") == 1).sort("Pair_ID_NS")
    assert out[q.DD_SCORE_COLUMN].to_list() == [420, -420, 0, None]


def test_dd_scores_without_file():
    out = q.attach_dd_scores(boards(), None)
    assert out[q.DD_SCORE_COLUMN].is_null().all()


def test_bid_dd_pct(tmp_path):
    path = club_results(tmp_path, [("A", "X", 420, "N"), ("B", "Y", 170, "N"), ("C", "Z", 170, "N"), ("D", "W", -50, "N")])
    s = q.build_player_sidecar(q.attach_dd_scores(boards(), path))
    r = {row["player_id"]: row for row in s.iter_rows(named=True)}
    assert r["A1"]["bid_dd_pct"] == pytest.approx(1.0)          # beats all 3
    assert r["B1"]["bid_dd_pct"] == pytest.approx(1.5 / 3)      # beats 1, ties 1
    assert r["D2"]["bid_dd_pct"] == pytest.approx(0.0)
    assert r["X1"]["bid_dd_pct"] == pytest.approx(0.0)          # EW of the top NS score
    assert r["W2"]["bid_dd_pct"] == pytest.approx(1.0)
    p = q.build_pair_sidecar(q.attach_dd_scores(boards(), path))
    assert {row["pair_id"]: row["bid_dd_pct"] for row in p.iter_rows(named=True)}["B"] == pytest.approx(0.5)


def test_persisted_sidecar_keeps_field_columns(tmp_path):
    """The unfiltered leaderboard reads the persisted sidecar: its field columns must survive validation."""
    import ffbridge_report_service as svc
    players = q.build_player_sidecar(boards())
    path = tmp_path / "players.parquet"
    players.write_parquet(path)
    out = svc._validate_quality_frame(pl.read_parquet(path), id_column="player_id", path=path)
    assert set(svc._FIELD_SIDECAR_COLUMNS) & set(players.columns) <= set(out.columns)
    a1 = out.filter(pl.col("player_id") == "A1").row(0, named=True)
    assert a1["decl_vs_field"] == pytest.approx(1.0)
