import polars as pl

import ffbridge_shadows as sh

RATINGS = {"ffbridge": {"rating": 1216.3, "lo": 1211.9, "hi": 1220.8,
                        "rated_sessions": 97, "rated_boards": 1696, "rated_first": "2023-12-08",
                        "rated_last": "2026-10-23", "robot_pct": 51.38, "percentile": 68.7,
                        "display": 1716, "display_lo": 1648, "display_hi": 1785}}


def board(scores):
    return pl.DataFrame({"Rank": list(range(1, len(scores) + 1)), "Player_Elo": scores,
                         "Player_ID": [str(100 + i) for i in range(len(scores))],
                         "Player_Name": [f"P{i}" for i in range(len(scores))]})


def test_placed_on_frozen_scale_and_real_rows_unchanged():
    real = board([2200, 1900, 1700, 1600])
    out, infos = sh.shadow_rows(real, RATINGS, ("S:MortyAI",), 250, "Player_Elo", None, 0)
    expect = sh.chess_scale(2 * 1216.3, 2404.59, 51.92)
    assert infos[0]["score"] == expect and infos[0]["as_if_rank"] == 3
    assert out["Player_ID"].to_list() == ["100", "101", "S:MortyAI", "102", "103"]
    assert out.filter(~pl.col("Player_ID").str.starts_with("S:")).select(real.columns).equals(real)


def test_notes():
    ids = ("S:MortyAI",)
    assert sh.note_for(ids, rating_type="Pairs", use_handicap=False, identity_search=False, ratings=RATINGS)
    assert "handicap" in sh.note_for(ids, rating_type="Players", use_handicap=True, identity_search=False, ratings=RATINGS)
    assert sh.note_for(ids, rating_type="Players", use_handicap=False, identity_search=False, ratings={"ffbridge": {"rating": None}})
    assert sh.note_for(ids, rating_type="Players", use_handicap=False, identity_search=False, ratings=RATINGS) is None
    assert sh.note_for((), rating_type="Pairs", use_handicap=True, identity_search=True, ratings=None) is None


def test_no_rating_no_rows():
    real = board([1700])
    out, infos = sh.shadow_rows(real, {"ffbridge": {"rating": None}}, ("S:MortyAI",), 250, "Player_Elo", None, 0)
    assert infos == [] and out.equals(real)


def test_range_shrunk_like_the_score():
    real = board([1700])
    _, infos = sh.shadow_rows(real, RATINGS, ("S:MortyAI",), 250, "Player_Elo", 1525.0, 50)
    i = infos[0]
    assert i["score_lo"] <= i["score"] <= i["score_hi"]
    assert i["score"] < sh.chess_scale(2 * 1216.3, 2404.59, 51.92)  # pulled toward the anchor
