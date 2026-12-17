"""Replay (shadow) robot on the FFBridge Elo leaderboard: Morty AI, our robot, rated on real FFBridge sessions it did
not play.

Morty bid one partnership's seats on every board of a sample of real simultaneous sessions (robots bid the other
seats, since FFBridge records no auctions); its contract was scored with a model of average card play against every
real table of the board. FFBridge's Elo rates each player against the mean rating of the tournament's field, so
Morty's rating is its performance rating on that model: the rating at which its expected percentages match its real
ones, every real rating held fixed. It is shown on the scratch leaderboard only (it has no handicap), on the app's
frozen display scale (ffbridge_display_scale). Nothing flows back: every real player's rating and rank is unchanged.

The figures come from SHADOW_ROBOTS_DIR/ratings.json ("ffbridge" block), written outside this repository.
"""
from __future__ import annotations

import polars as pl

import acbl_shadows
import ffbridge_display_scale
from acbl_shadows import SHADOW_ROBOTS, chess_scale, is_shadow, parse_ids, published, title_for  # noqa: F401

CAVEATS = [
    "Morty did not play these sessions. Its calls were replayed on the real deals: Morty bid one partnership's "
    "seats and robots bid the other two, since FFBridge records no auctions.",
    "Card play is a model of average card play, not Morty's own play; there are no opening leads.",
    "Its rating is a performance rating against the real fields' ratings, which it never changes. Only the "
    "simultaneous sessions among the replays are rated, because the FFBridge Elo rates only those.",
    "Scratch only: Morty has no handicap. Morty plays its own 2/1 GIB-style system, not SEF.",
]


def coverage_label(r: dict) -> str:
    return (f"{int(r['rated_sessions']):,} simultaneous sessions {r['rated_first']} to {r['rated_last']} (sample), "
            f"rating {r['display']} ({r['display_lo']}-{r['display_hi']})")


def shadow_rows(result: pl.DataFrame, ratings: dict | None, ids: tuple[str, ...], top_n: int, elo_col: str,
                prior_anchor: float | None, prior_sessions: int) -> tuple[pl.DataFrame, list[dict]]:
    """The scratch Players leaderboard with the chosen replay robots placed by their Elo; real rows unchanged.

    Rank is the robot's as-if place among the listed rows (top_n + 1 below a full list)."""
    r = ((ratings or {}).get("ffbridge") or {})
    if not ids or r.get("rating") is None:
        return result, []
    mean2, sd2 = ffbridge_display_scale.display_scale("scratch")  # the app's frozen scale
    scores = result.get_column(elo_col).cast(pl.Float64) if elo_col in result.columns else pl.Series([], dtype=pl.Float64)
    rows, infos = [], []
    for pid in ids:
        meta = SHADOW_ROBOTS[pid]
        n = int(r["rated_sessions"])
        # The leaderboard's Elo is the display value; shrinkage, when on, pulls toward the anchor on that scale.
        shown = chess_scale(2 * float(r["rating"]), mean2, sd2)
        score = int(round(published(float(shown), n, prior_anchor, prior_sessions)))
        better = int((scores > score).sum())
        below = result.height >= top_n and better >= result.height
        rank = top_n + 1 if below else better + 1
        def shown_published(v: float) -> int:  # the range on the same (shrunk) footing as the score
            return int(round(published(float(chess_scale(2 * v, mean2, sd2)), n, prior_anchor, prior_sessions)))
        info = {"player_id": pid, "name": meta["name"], "score": score,
                "score_lo": shown_published(float(r["lo"])), "score_hi": shown_published(float(r["hi"])),
                "title": title_for(score), "as_if_rank": rank, "below_list": below, "percentile": r.get("percentile"),
                "sessions": n, "boards": r["rated_boards"], "first": r["rated_first"], "last": r["rated_last"],
                "robot_pct": r["robot_pct"], "coverage": coverage_label(r)}
        infos.append(info)
        rows.append({"Rank": rank, elo_col: score, f"{elo_col}_Raw": chess_scale(2 * float(r["rating"]), mean2, sd2),
                     "Title": info["title"], "Player_ID": pid, "Player_Name": meta["name"], "Games": n,
                     "Replay_Coverage": info["coverage"]})
    shadows = pl.DataFrame(rows)
    real = result.with_columns(pl.lit(None, dtype=pl.String).alias("Replay_Coverage")) if result.height else result
    out = real.with_columns(pl.int_range(pl.len()).cast(pl.Float64).alias("_order"))
    shadows = shadows.with_columns((pl.col("Rank").cast(pl.Float64) - 1.5).alias("_order"))
    out = pl.concat([out, shadows], how="diagonal_relaxed").sort("_order", maintain_order=True).drop("_order")
    return out, infos


def note_for(ids: tuple[str, ...], *, rating_type: str, use_handicap: bool, identity_search: bool,
             ratings: dict | None) -> str | None:
    """Why the requested replay robots are not placed, or None when they are."""
    if not ids:
        return None
    if rating_type != "Players":
        return "Replay robots are rated as players; switch to Players to see them."
    if use_handicap:
        return "Replay robots have no handicap; switch to Scratch to see them."
    if identity_search:
        return "Replay robots are not shown while searching for a player."
    if ((ratings or {}).get("ffbridge") or {}).get("rating") is None:
        return "No FFBridge rating for the replay robots yet."
    return None


def load_ratings(default_root) -> dict | None:
    return acbl_shadows.load_ratings(acbl_shadows.data_dir(default_root))
