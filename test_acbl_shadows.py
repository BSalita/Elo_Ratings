import json

import polars as pl
import pytest

import acbl_shadows as sh

RATINGS = {"acbl": {
    "club": {"rating": 1540.3, "lo": 1538.1, "hi": 1542.6, "sessions": 1989, "boards": 51656, "first": "2025-12-01",
             "last": "2026-11-30", "robot_pct": 51.45, "field_elo": 1520.1, "scale": "players"},
    "tournament": {"rating": 1549.4, "lo": 1547.2, "hi": 1551.6, "sessions": 1994, "boards": 91600,
                   "first": "2025-11-21", "last": "2026-08-13", "robot_pct": 51.47, "field_elo": 1528.9,
                   "scale": "players"}}}
POOL = {"mean": 1510.0, "sd": 40.0, "players": 50000}


def board(scores):
    return pl.DataFrame({"Player_Elo_Rank": list(range(1, len(scores) + 1)), "Player_Elo_Score": scores,
                         "Player_ID": [str(1000 + i) for i in range(len(scores))],
                         "Player_Name": [f"P{i}" for i in range(len(scores))],
                         "Pool_Elo_Mean": [POOL["mean"]] * len(scores), "Pool_Elo_SD": [POOL["sd"]] * len(scores),
                         "Pool_Players": [POOL["players"]] * len(scores)})


def test_split_pool_drops_columns_and_reads_once():
    df, pool = sh.split_pool(board([2000, 1900]))
    assert pool == POOL
    assert not set(sh.POOL_COLUMNS) & set(df.columns)


def test_split_pool_absent_columns():
    df = pl.DataFrame({"Pair_Elo_Score": [1600]})
    out, pool = sh.split_pool(df)
    assert pool is None and out.equals(df)


def test_chess_scale_matches_leaderboard_formula():
    assert sh.chess_scale(1540.3, 1510.0, 40.0) == round(1500 + 30.3 / 40 * 400)
    assert sh.chess_scale(9999, 1510.0, 40.0) == 3500
    assert sh.chess_scale(1500, 1510.0, 0.0) == 1500


def test_real_rows_unchanged_and_robot_placed():
    real, pool = sh.split_pool(board([2200, 1900, 1700, 1600]))
    out, infos = sh.shadow_rows(real, RATINGS, "club", ("S:MortyAI",), pool, None, 0, top_n=100, display=(POOL["mean"], POOL["sd"]))
    score = sh.chess_scale(1540.3, POOL["mean"], POOL["sd"])  # 1803
    assert infos[0]["score"] == score and infos[0]["as_if_rank"] == 3 and not infos[0]["below_list"]
    assert out.get_column("Player_ID").to_list() == ["1000", "1001", "S:MortyAI", "1002", "1003"]
    back = out.filter(~pl.col("Player_ID").str.starts_with("S:")).select(real.columns)
    assert back.equals(real)


def test_robot_below_full_list():
    real, pool = sh.split_pool(board([2400, 2300]))
    out, infos = sh.shadow_rows(real, RATINGS, "tournament", ("S:MortyAI",), pool, None, 0, top_n=2, display=(POOL["mean"], POOL["sd"]))
    assert infos[0]["below_list"] and infos[0]["as_if_rank"] == 3
    assert out.get_column("Player_ID").to_list()[-1] == "S:MortyAI"
    assert 0 < infos[0]["pool_top_pct"] < 50


def test_venues_never_blended():
    real, pool = sh.split_pool(board([1700]))
    _, club = sh.shadow_rows(real, RATINGS, "club", ("S:MortyAI",), pool, None, 0, 100, (POOL["mean"], POOL["sd"]))
    _, tour = sh.shadow_rows(real, RATINGS, "tournament", ("S:MortyAI",), pool, None, 0, 100, (POOL["mean"], POOL["sd"]))
    assert club[0]["rating"] == 1540.3 and tour[0]["rating"] == 1549.4
    assert club[0]["coverage"].startswith("club,") and tour[0]["coverage"].startswith("tournament,")


def test_no_rows_without_rating_or_ids():
    real, pool = sh.split_pool(board([1700]))
    assert sh.shadow_rows(real, RATINGS, "club", (), pool, None, 0, 100, (POOL["mean"], POOL["sd"]))[1] == []
    assert sh.shadow_rows(real, {"acbl": {}}, "club", ("S:MortyAI",), pool, None, 0, 100, (POOL["mean"], POOL["sd"]))[1] == []
    assert sh.shadow_rows(real, None, "club", ("S:MortyAI",), pool, None, 0, 100, (POOL["mean"], POOL["sd"]))[0].equals(real)


def test_shrinkage_applied_like_real_players():
    assert sh.published(1540.0, 2000, 1510.0, 20) == pytest.approx((2000 * 1540 + 20 * 1510) / 2020)
    assert sh.published(1540.0, 2000, None, 20) == 1540.0


def test_parse_ids():
    assert sh.parse_ids("MortyAI") == ("S:MortyAI",)
    assert sh.parse_ids("mortyai, S:MortyAI, nobody") == ("S:MortyAI",)
    assert sh.parse_ids("") == ()


def test_load_ratings(tmp_path):
    assert sh.load_ratings(tmp_path) is None
    (tmp_path / "ratings.json").write_text(json.dumps(RATINGS), encoding="utf-8")
    assert sh.load_ratings(tmp_path)["acbl"]["club"]["rating"] == 1540.3
