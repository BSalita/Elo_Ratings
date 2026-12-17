"""Replay (shadow) robots on the ACBL Elo leaderboard: Morty AI, our robot, rated on real ACBL sessions it did not play.

Morty bid one partnership's seats on every board of a sample of real sessions (robots bid the other seats, since
ACBL records no auctions); its contract was scored with a model of average ACBL card play against every real table
of the board. Its rating is a performance rating against the real field with every real rating held fixed: the
rating at which its expected percentages match its real ones, read on the players' scale (each real partnership
rated as the mean of its two players' ratings at event start). Morty's own rating is then one player's rating with a
partner at the field mean: 2 x partnership performance - field mean. Nothing flows back: every real player's
rating and rank is the same with or without the replay rows.

Club and tournament are rated separately and never blended. The batch job (outside this repository) writes
SHADOW_ROBOTS_DIR (default DATA_ROOT/shadow_robots):

  ratings.json              Morty's rating per venue with its 95% range, halves and coverage
  acbl_boards.parquet       per session board and side: Morty's auction, contract, expected tricks, MP fraction
  acbl_sessions.parquet     per session: Morty's percentage and its as-if rank among the real pairs
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import threading
from typing import Any

import polars as pl

SHADOW_ROBOTS: dict[str, dict[str, str]] = {
    "S:MortyAI": {"name": "Morty AI (replay)", "short": "MortyAI"},
}
POOL_COLUMNS = ("Pool_Elo_Mean", "Pool_Elo_SD", "Pool_Players")
VENUES = ("club", "tournament")

CAVEATS = [
    "Morty did not play these sessions. Its calls were replayed on the real deals: Morty bid one partnership's "
    "seats and robots bid the other two, since ACBL records no auctions.",
    "Card play is a model of average ACBL declarers and defenders, not Morty's own play; there are no opening leads.",
    "Its rating is a performance rating against the real field's ratings at event start, which it never changes. "
    "It is one player's rating with a partner of the field's average strength.",
    "Club and tournament are rated separately. Morty plays its own 2/1 GIB-style system.",
]

_LOCK = threading.Lock()
_CACHE: dict = {}


def data_dir(default_root: pathlib.Path) -> pathlib.Path:
    raw = os.environ.get("SHADOW_ROBOTS_DIR", "").strip()
    return pathlib.Path(raw) if raw else default_root / "shadow_robots"


def load_ratings(d: pathlib.Path) -> dict | None:
    """ratings.json, cached until it changes; None when there is none."""
    p = d / "ratings.json"
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime)
    with _LOCK:
        if _CACHE.get("key") != key:
            _CACHE["key"] = key
            _CACHE["ratings"] = json.loads(p.read_text(encoding="utf-8"))
        return _CACHE["ratings"]


def parse_ids(text: str | None) -> tuple[str, ...]:
    """Robot ids from a comma-separated list of short names or ids (URL replays=); unknown names are ignored."""
    by_short = {v["short"].lower(): k for k, v in SHADOW_ROBOTS.items()}
    out = []
    for part in (text or "").split(","):
        p = part.strip()
        pid = p if p in SHADOW_ROBOTS else by_short.get(p.lower())
        if pid and pid not in out:
            out.append(pid)
    return tuple(out)


def is_shadow(player_id: Any) -> bool:
    return isinstance(player_id, str) and player_id.startswith("S:")


def title_for(score: int) -> str:
    for floor, title in ((2600, "SGM"), (2500, "GM"), (2400, "IM"), (2300, "FM"), (2200, "CM"), (2000, "Expert"),
                         (1800, "Advanced"), (1600, "Intermediate"), (1400, "Novice")):
        if score >= floor:
            return title
    return "Beginner"


def chess_scale(value: float, mean: float, sd: float) -> int:
    """The leaderboard's display scale: 1500 + 400 z over the qualifying pool, clipped to 0..3500, rounded."""
    if not sd or sd <= 0:
        return 1500
    return int(min(max(round(1500.0 + (value - mean) / sd * 400.0), 0), 3500))


def published(raw: float, sessions: int, prior_anchor: float | None, prior_sessions: int) -> float:
    """The same Bayesian shrinkage the leaderboard applies to real players (negligible over thousands of sessions)."""
    if prior_anchor is None or prior_sessions <= 0:
        return raw
    return (sessions * raw + prior_sessions * prior_anchor) / (sessions + prior_sessions)


def split_pool(result: pl.DataFrame) -> tuple[pl.DataFrame, dict | None]:
    """Drop the pool columns from the leaderboard rows; return them once ({mean, sd, players}) or None."""
    present = [c for c in POOL_COLUMNS if c in result.columns]
    if not present:
        return result, None
    pool = None
    if result.height and len(present) == len(POOL_COLUMNS):
        row = result.select(POOL_COLUMNS).row(0)
        if row[0] is not None and row[1] is not None:
            pool = {"mean": float(row[0]), "sd": float(row[1]), "players": int(row[2])}
    return result.drop(present), pool


def _normal_upper(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def shadow_rows(result: pl.DataFrame, ratings: dict | None, venue: str, ids: tuple[str, ...], pool: dict | None,
                prior_anchor: float | None, prior_sessions: int, top_n: int,
                display: tuple[float, float]) -> tuple[pl.DataFrame, list[dict]]:
    """The leaderboard with the chosen replay robots placed by their score, and one info dict per robot shown.

    display: the frozen (mean, SD) the leaderboard's Elo uses (acbl_display_scale); pool: the listed pool's mean,
    SD and size, used only for the robot's approximate place in the pool.

    Real rows keep their values, ranks and order. A robot's Player_Elo_Rank is its as-if place among the listed
    rows (the first real row it outscores); below the listed rows it is top_n + 1 and `below_list` is set, with
    its approximate place in the whole qualifying pool (normal approximation on the display scale)."""
    if not ids or ratings is None or pool is None or venue not in VENUES:
        return result, []
    acbl = ratings.get("acbl") or {}
    r = acbl.get(venue)
    if not r:
        return result, []
    scores = result.get_column("Player_Elo_Score").cast(pl.Float64) if "Player_Elo_Score" in result.columns else pl.Series([], dtype=pl.Float64)
    rows, infos = [], []
    for pid in ids:
        meta = SHADOW_ROBOTS[pid]
        n = int(r["sessions"])
        pub = published(float(r["rating"]), n, prior_anchor, prior_sessions)
        score = chess_scale(pub, *display)
        better = int((scores > score).sum())
        below = result.height >= top_n and better >= result.height
        rank = top_n + 1 if below else better + 1
        z = (pub - pool["mean"]) / pool["sd"] if pool["sd"] else 0.0
        info = {
            "player_id": pid, "name": meta["name"], "venue": venue, "scale": r.get("scale", "players"),
            "rating": r["rating"], "lo": r["lo"], "hi": r["hi"],
            "score": score, "score_lo": chess_scale(published(float(r["lo"]), n, prior_anchor, prior_sessions), *display),
            "score_hi": chess_scale(published(float(r["hi"]), n, prior_anchor, prior_sessions), *display),
            "title": title_for(score), "as_if_rank": rank, "below_list": below,
            "pool_players": pool["players"], "pool_top_pct": round(100 * _normal_upper(z), 1),
            "sessions": n, "boards": r["boards"], "first": r["first"], "last": r["last"],
            "robot_pct": r["robot_pct"], "field_elo": r["field_elo"],
            "coverage": coverage_label(venue, r),
        }
        infos.append(info)
        rows.append({"Player_Elo_Rank": rank, "Player_Elo_Score": score, "Player_Elo_Raw": chess_scale(float(r["rating"]), *display),
                     "Player_Elo_Published": score, "Title": info["title"], "Player_ID": pid, "Player_Name": meta["name"],
                     "Sessions_Played": n, "Replay_Coverage": info["coverage"]})
    if not rows:
        return result, []
    shadows = pl.DataFrame(rows)
    real = result.with_columns(pl.lit(None, dtype=pl.String).alias("Replay_Coverage")) if result.height else result
    # Each robot sits just above the first real row it outscores (that row's rank is the robot's as-if rank).
    out = real.with_columns(pl.int_range(pl.len()).cast(pl.Float64).alias("_order"))
    shadows = shadows.with_columns((pl.col("Player_Elo_Rank").cast(pl.Float64) - 1.5).alias("_order"))
    out = pl.concat([out, shadows], how="diagonal_relaxed").sort("_order", maintain_order=True).drop("_order")
    return out, infos


def coverage_label(venue: str, r: dict) -> str:
    return (f"{venue}, {int(r['sessions']):,} sessions {r['first']} to {r['last']} (sample), players' scale, "
            f"rating {r['rating']:.0f} ({r['lo']:.0f}-{r['hi']:.0f})")
