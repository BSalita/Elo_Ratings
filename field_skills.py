"""Skills measured against the field on the same boards (Brill Elo parity, 2026-12-17).

Each figure compares a table with the other tables that played the same board in the same session, so the deal's
difficulty cancels out; a player's figure is the mean over their boards with a 95% half-width.

- ``Bid_DD_Pct``: bidding. Each table's contract is scored as bid at double-dummy tricks (DD_Score_NS), then
  matchpointed against the other tables' double-dummy scores on the board: 50 is the field's level, above 50 means
  the partnership reached better contracts. Card play and leads do not enter. (Brill's "Bidding" rank.)
- ``Declarer_vs_Field``: tricks taken as declarer above double dummy (DD_Tricks_Diff), minus the mean of the other
  tables' declarers on the board. Credited to the declarer.
- ``Defense_vs_Field``: the same figure with its sign reversed, credited to both defenders: tricks held below what
  the field's declarers made.
- ``Lead_Cost_vs_Field``: the opening lead's double-dummy cost minus the other tables' mean on the board (lower is
  better). Club only (tournament data has no lead costs).

Boards need 3 or more tables; a figure needs 30 or more boards (FIELD_MIN_BOARDS) to be shown.
"""
from __future__ import annotations

from typing import Any, Mapping

import polars as pl

FIELD_COLUMNS = (
    "Bid_DD_Pct", "Bid_DD_HW",
    "Declarer_vs_Field", "Declarer_vs_Field_HW",
    "Defense_vs_Field", "Defense_vs_Field_HW",
    "Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW",
)
FIELD_MIN_TABLES = 3
FIELD_MIN_BOARDS = 30

FIELD_METRIC_DEFINITIONS = {
    "Bid_DD_Pct": {"label": "Bidding vs field (MP%, double dummy)",
                   "calculation": "Mean matchpoint % of the contract's double-dummy score against the other tables "
                                  "on the board; 50 = field level. Bid_DD_HW is its 95% half-width."},
    "Declarer_vs_Field": {"label": "Declarer vs field (tricks)",
                          "calculation": "Declarer's tricks above double dummy minus the other tables' declarers' "
                                         "mean on the board. Higher is better."},
    "Defense_vs_Field": {"label": "Defense vs field (tricks)",
                         "calculation": "Minus the declarer's figure above, credited to both defenders. Higher is "
                                        "better."},
    "Lead_Cost_vs_Field": {"label": "Opening lead vs field (tricks)",
                           "calculation": "Lead's double-dummy cost minus the other tables' mean on the board. Lower "
                                          "is better. Club only."},
}

_SEATS = ("N", "E", "S", "W")
_LEADER = {"N": "E", "E": "S", "S": "W", "W": "N"}  # declarer -> opening leader
_DEFENDERS = {"N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S")}
_PAIR = {"NS": ("N", "S"), "EW": ("E", "W")}


def _pair_id(a: str, b: str) -> str:
    return (f"CASE WHEN CAST(Player_ID_{a} AS VARCHAR) < CAST(Player_ID_{b} AS VARCHAR) "
            f"THEN CAST(Player_ID_{a} AS VARCHAR) || '-' || CAST(Player_ID_{b} AS VARCHAR) "
            f"ELSE CAST(Player_ID_{b} AS VARCHAR) || '-' || CAST(Player_ID_{a} AS VARCHAR) END")


def acbl_field_sql(rating_type: str, has_lead: bool, by_session: bool = False) -> str:
    """One statement over view ``self``: per entity, n / mean / sd of each figure. ``by_session``: per entity and
    session, n / sum / sum of squares instead (the sidecar build_acbl_field_skills.py writes)."""
    if rating_type not in ("Players", "Pairs"):
        raise ValueError(f"Unknown rating_type {rating_type!r}")
    lc = "CAST(DD_Lead_Cost AS DOUBLE)" if has_lead else "CAST(NULL AS DOUBLE)"
    # entity rows: (entity, metric, value)
    parts = []
    if rating_type == "Players":
        for s in _SEATS:
            side_sign = "bid_ns" if s in "NS" else "1.0 - bid_ns"
            parts.append(f"SELECT CAST(Player_ID_{s} AS VARCHAR) AS entity_id, session_id, 'bid' AS m, {side_sign} AS v FROM w "
                         f"WHERE bid_ns IS NOT NULL")
            parts.append(f"SELECT CAST(Player_ID_{s} AS VARCHAR), session_id, 'decl', decl_res FROM w "
                         f"WHERE Declarer_Direction = '{s}' AND decl_res IS NOT NULL")
            parts.append(f"SELECT CAST(Player_ID_{s} AS VARCHAR), session_id, 'def', -decl_res FROM w "
                         f"WHERE Declarer_Direction IN ({', '.join(repr(d) for d, dd in _DEFENDERS.items() if s in dd)}) "
                         f"AND decl_res IS NOT NULL")
            decl = [d for d, ld in _LEADER.items() if ld == s][0]
            parts.append(f"SELECT CAST(Player_ID_{s} AS VARCHAR), session_id, 'lead', lead_res FROM w "
                         f"WHERE Declarer_Direction = '{decl}' AND lead_res IS NOT NULL")
    else:
        for side, (a, b) in _PAIR.items():
            other = "EW" if side == "NS" else "NS"
            pid = _pair_id(a, b)
            parts.append(f"SELECT {pid} AS entity_id, session_id, 'bid' AS m, {'bid_ns' if side == 'NS' else '1.0 - bid_ns'} AS v "
                         f"FROM w WHERE bid_ns IS NOT NULL")
            parts.append(f"SELECT {pid}, session_id, 'decl', decl_res FROM w WHERE Declarer_Pair_Direction = '{side}' "
                         f"AND decl_res IS NOT NULL")
            parts.append(f"SELECT {pid}, session_id, 'def', -decl_res FROM w WHERE Declarer_Pair_Direction = '{other}' "
                         f"AND decl_res IS NOT NULL")
            parts.append(f"SELECT {pid}, session_id, 'lead', lead_res FROM w WHERE Declarer_Pair_Direction = '{other}' "
                         f"AND lead_res IS NOT NULL")
    union = "\n  UNION ALL ".join(parts)
    return f"""
WITH b AS (
  SELECT session_id, Board, Player_ID_N, Player_ID_E, Player_ID_S, Player_ID_W,
         Declarer_Direction, Declarer_Pair_Direction,
         CASE WHEN DD_Score_NS IS NULL OR isnan(CAST(DD_Score_NS AS DOUBLE)) THEN NULL ELSE CAST(DD_Score_NS AS DOUBLE) END AS dd,
         CASE WHEN DD_Tricks_Diff IS NULL OR isnan(CAST(DD_Tricks_Diff AS DOUBLE)) THEN NULL ELSE CAST(DD_Tricks_Diff AS DOUBLE) END AS tdd,
         {lc} AS lc
  FROM self
),
w AS (
  SELECT *,
    CASE WHEN dd IS NULL OR COUNT(dd) OVER brd < {FIELD_MIN_TABLES} THEN NULL ELSE
      (COUNT(dd) OVER (PARTITION BY session_id, Board ORDER BY dd RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
       - (COUNT(dd) OVER (PARTITION BY session_id, Board, dd) + 1) / 2.0)
      / (COUNT(dd) OVER brd - 1) END AS bid_ns,
    CASE WHEN tdd IS NULL OR COUNT(tdd) OVER brd < {FIELD_MIN_TABLES} THEN NULL
         ELSE tdd - (SUM(tdd) OVER brd - tdd) / (COUNT(tdd) OVER brd - 1) END AS decl_res,
    CASE WHEN lc IS NULL OR COUNT(lc) OVER brd < {FIELD_MIN_TABLES} THEN NULL
         ELSE lc - (SUM(lc) OVER brd - lc) / (COUNT(lc) OVER brd - 1) END AS lead_res
  FROM b
  WINDOW brd AS (PARTITION BY session_id, Board)
),
e AS (
  {union}
)
{_final(by_session)}
"""


def _final(by_session: bool) -> str:
    if by_session:
        return ("SELECT CAST(session_id AS VARCHAR) AS session_id, entity_id, m, COUNT(*) AS n, SUM(v) AS s, "
                "SUM(v * v) AS ss FROM e WHERE entity_id IS NOT NULL GROUP BY session_id, entity_id, m")
    return ("SELECT entity_id, m, COUNT(*) AS n, AVG(v) AS mean, STDDEV_SAMP(v) AS sd FROM e "
            "WHERE entity_id IS NOT NULL GROUP BY entity_id, m")


def sidecar_stats_sql(sidecar: str, sessions_table: str | None) -> str:
    """Per entity n / mean / sd from a sidecar (build_acbl_field_skills.py), over the sessions in ``sessions_table``
    (a registered table with one VARCHAR column session_id) or all sessions."""
    path = sidecar.replace("'", "''")
    where = f"WHERE session_id IN (SELECT session_id FROM {sessions_table})" if sessions_table else ""
    return f"""
SELECT entity_id, m, SUM(n) AS n, SUM(s) / SUM(n) AS mean,
       CASE WHEN SUM(n) > 1 THEN sqrt(greatest(0, (SUM(ss) - SUM(s) * SUM(s) / SUM(n)) / (SUM(n) - 1))) END AS sd
FROM read_parquet('{path}') {where}
GROUP BY entity_id, m
"""


def sidecar_stats(sidecar, session_ids: pl.Series | None) -> pl.DataFrame:
    """Per entity n / mean / sd from a sidecar over the given sessions (all when None). Polars streaming: the API's
    DuckDB connection has external file access disabled (SQL lockdown)."""
    lf = pl.scan_parquet(sidecar)
    if session_ids is not None:
        lf = lf.filter(pl.col("session_id").is_in(session_ids.cast(pl.String).implode()))
    g = lf.group_by("entity_id", "m").agg(pl.col("n").sum(), pl.col("s").sum(), pl.col("ss").sum())
    return g.select(
        "entity_id", "m", "n", (pl.col("s") / pl.col("n")).alias("mean"),
        pl.when(pl.col("n") > 1).then(((pl.col("ss") - pl.col("s") ** 2 / pl.col("n")) / (pl.col("n") - 1)).clip(lower_bound=0).sqrt())
        .alias("sd"),
    ).collect(engine="streaming")


def sidecar_path(data_root, club_or_tournament: str, rating_type: str):
    return data_root / f"acbl_{club_or_tournament.lower()}_field_skills_{'players' if rating_type == 'Players' else 'pairs'}.parquet"


def acbl_field_stats(con: Any, *, columns: set[str], rating_type: str) -> tuple[pl.DataFrame, dict[str, str]]:
    """Per-entity statistics from DuckDB view ``self`` and a status per figure."""
    need = {"DD_Score_NS", "DD_Tricks_Diff", "Declarer_Direction", "Declarer_Pair_Direction", "Board", "session_id"}
    missing = sorted(need - columns)
    if missing:
        return pl.DataFrame(), {"all": f"unavailable: Elo parquet lacks {missing}"}
    has_lead = "DD_Lead_Cost" in columns
    stats = con.sql(acbl_field_sql(rating_type, has_lead)).pl()
    status = {"bid": "ok", "decl": "ok", "def": "ok",
              "lead": "ok" if has_lead else "unavailable: no DD_Lead_Cost (tournament data has no lead costs)"}
    return stats, status


def wide(stats: pl.DataFrame) -> pl.DataFrame:
    """entity_id + FIELD_COLUMNS from the long statistics (figures below FIELD_MIN_BOARDS left null)."""
    if stats.is_empty():
        return pl.DataFrame(schema={"entity_id": pl.String, **{c: pl.Float64 for c in FIELD_COLUMNS}})
    s = stats.with_columns(
        pl.when(pl.col("n") >= FIELD_MIN_BOARDS).then(pl.col("mean")).alias("mean"),
        pl.when(pl.col("n") >= FIELD_MIN_BOARDS).then(1.96 * pl.col("sd") / pl.col("n").sqrt()).alias("hw"),
    )
    names = {"bid": ("Bid_DD_Pct", "Bid_DD_HW", 100.0, 1), "decl": ("Declarer_vs_Field", "Declarer_vs_Field_HW", 1.0, 3),
             "def": ("Defense_vs_Field", "Defense_vs_Field_HW", 1.0, 3),
             "lead": ("Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW", 1.0, 3)}
    out = s.select("entity_id").unique()
    for m, (col, hw, mult, digits) in names.items():
        part = s.filter(pl.col("m") == m).select(
            "entity_id", (pl.col("mean") * mult).round(digits).alias(col), (pl.col("hw") * mult).round(digits).alias(hw))
        out = out.join(part, on="entity_id", how="left")
    return out.select("entity_id", *FIELD_COLUMNS)


def attach_field(leaderboard: pl.DataFrame, stats: pl.DataFrame, *, id_column: str) -> pl.DataFrame:
    """Left-join FIELD_COLUMNS onto the leaderboard rows (replay robot rows get nulls)."""
    if id_column not in leaderboard.columns:
        raise ValueError(f"Leaderboard lacks {id_column}")
    w = wide(stats)
    return leaderboard.with_columns(pl.col(id_column).cast(pl.Utf8)).join(
        w, left_on=id_column, right_on="entity_id", how="left")


def field_caption(status: Mapping[str, str]) -> str:
    off = [f"{k}: {v}" for k, v in status.items() if v != "ok"]
    base = ("**Against the field on the same boards:** Bid_DD_Pct (bidding scored at double dummy, MP%, 50 = field), "
            "Declarer_vs_Field and Defense_vs_Field (tricks), Lead_Cost_vs_Field (tricks, lower is better); _HW = 95% "
            f"half-width; shown from {FIELD_MIN_BOARDS} boards.")
    return base + (" Not available: " + "; ".join(off) if off else "")
