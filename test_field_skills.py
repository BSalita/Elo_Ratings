import duckdb
import polars as pl
import pytest

import field_skills as fs


def boards():
    # One session, one board, 4 tables. NS ids 1..4 with partners 11..14; EW ids 21..24 / 31..34.
    return pl.DataFrame({
        "session_id": [1] * 4, "Board": [1] * 4,
        "Player_ID_N": [1, 2, 3, 4], "Player_ID_S": [11, 12, 13, 14],
        "Player_ID_E": [21, 22, 23, 24], "Player_ID_W": [31, 32, 33, 34],
        "Declarer_Direction": ["N", "N", "E", "S"], "Declarer_Pair_Direction": ["NS", "NS", "EW", "NS"],
        "DD_Score_NS": [420.0, 420.0, -100.0, 170.0], "DD_Tricks_Diff": [1.0, 0.0, -1.0, 0.0],
        "DD_Lead_Cost": [0.0, 1.0, 0.0, 2.0],
    })


def run(rating_type, df):
    con = duckdb.connect()
    con.register("self", df)
    stats, status = fs.acbl_field_stats(con, columns=set(df.columns), rating_type=rating_type)
    return stats, status


def get(stats, entity, m):
    r = stats.filter((pl.col("entity_id") == entity) & (pl.col("m") == m))
    return r["mean"].item() if r.height else None


def test_bidding_matchpoints_against_the_board():
    stats, status = run("Players", boards())
    assert status["bid"] == "ok"
    # NS scores 420, 420, -100, 170: 420 beats 2 and ties 1 of 3 others -> (2 + 0.5)/3.
    assert get(stats, "1", "bid") == pytest.approx(2.5 / 3)
    assert get(stats, "3", "bid") == pytest.approx(0.0)          # -100 beats nobody
    assert get(stats, "23", "bid") == pytest.approx(1.0)         # EW of table 3: 1 - 0
    assert get(stats, "4", "bid") == pytest.approx(1 / 3)


def test_declarer_defense_and_lead_residuals():
    stats, _ = run("Players", boards())
    # Table 1 declarer N (id 1): 1 - mean(0, -1, 0) = 1 + 1/3.
    assert get(stats, "1", "decl") == pytest.approx(4 / 3)
    # Its defenders E/W (21, 31) get the opposite.
    assert get(stats, "21", "def") == pytest.approx(-4 / 3)
    # Table 3 declarer E (id 23): leader is S (13): lead 0 - mean(0, 1, 2) = -1.
    assert get(stats, "13", "lead") == pytest.approx(-1.0)
    # Table 4 declarer S (14), leader W (34): 2 - mean(0, 1, 0) = 5/3.
    assert get(stats, "34", "lead") == pytest.approx(5 / 3)


def test_pairs():
    stats, _ = run("Pairs", boards())
    assert get(stats, "1-11", "bid") == pytest.approx(2.5 / 3)
    assert get(stats, "1-11", "decl") == pytest.approx(4 / 3)
    assert get(stats, "21-31", "def") == pytest.approx(-4 / 3)


def test_small_boards_are_left_out():
    stats, _ = run("Players", boards().head(2))
    assert stats.is_empty() or stats["mean"].is_null().all()


def test_wide_and_attach_min_boards():
    stats = pl.DataFrame({"entity_id": ["1", "1"], "m": ["bid", "decl"], "n": [40, 10],
                          "mean": [0.55, 0.2], "sd": [0.3, 1.0]})
    board = pl.DataFrame({"Player_ID": ["1", "S:MortyAI"], "Player_Elo_Score": [1800, 1700]})
    out = fs.attach_field(board, stats, id_column="Player_ID")
    assert out["Bid_DD_Pct"].to_list() == [55.0, None]
    assert out["Declarer_vs_Field"].to_list() == [None, None]  # 10 boards < 30


def test_missing_columns():
    df = boards().drop("DD_Score_NS")
    con = duckdb.connect()
    con.register("self", df)
    stats, status = fs.acbl_field_stats(con, columns=set(df.columns), rating_type="Players")
    assert stats.is_empty() and "unavailable" in status["all"]


def test_sidecar_sums_match_direct(tmp_path):
    df = pl.concat([boards(), boards().with_columns(pl.lit(2, dtype=pl.Int64).alias("session_id"))])
    con = duckdb.connect()
    con.register("self", df)
    direct = con.sql(fs.acbl_field_sql("Players", True)).pl()
    side = tmp_path / "side.parquet"
    con.sql(f"COPY ({fs.acbl_field_sql('Players', True, by_session=True)}) TO '{side.as_posix()}' (FORMAT PARQUET)")
    con.register("sess", pl.DataFrame({"session_id": ["1", "2"]}))
    via = con.sql(fs.sidecar_stats_sql(str(side), "sess")).pl()
    j = direct.join(via, on=["entity_id", "m"], suffix="_s")
    assert j.height == direct.height
    assert (j["n"] == j["n_s"]).all()
    assert ((j["mean"] - j["mean_s"]).abs() < 1e-9).all()
    assert ((j["sd"].fill_null(0) - j["sd_s"].fill_null(0)).abs() < 1e-9).all()
    pol = fs.sidecar_stats(side, pl.Series(["1", "2"]))
    k = direct.join(pol, on=["entity_id", "m"], suffix="_p")
    assert k.height == direct.height and ((k["mean"] - k["mean_p"]).abs() < 1e-9).all()
    assert ((k["sd"].fill_null(0) - k["sd_p"].fill_null(0)).abs() < 1e-9).all()
    only1 = fs.sidecar_stats(side, pl.Series(["1"]))
    assert only1.filter(pl.col("entity_id") == "1")["n"].sum() < j.filter(pl.col("entity_id") == "1")["n"].sum()
