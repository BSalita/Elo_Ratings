# brill_shadows.py
"""
Shadow robots for the Brill Elo app: robots that did not enter an event, scored
as if they had.

A shadow robot's calls are its current model's replay of the real boards (the
Brill leaderboard's replay views, src/data/brill-replay/board-table/views/
replay-<model>/boards.parquet): our robot bids South, Brill's robots bid the
other seats and play the contract. Its result on each board is scored against
the real tables of that board, the same way an entrant is scored against the
other tables, and its Elo is replayed against the real field with the real
entrants' ratings held fixed. Nothing flows back: every real entrant's score,
rank and Elo is the same with or without the shadows.

The data file (shadow_robots.parquet next to the Elo dataset) is written by
scripts/export_shadow_robots.py: one row per shadow robot per board.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from elo_common import DEFAULT_ELO, calculate_elo_from_percentage

SHADOW_FILE = "shadow_robots.parquet"
SHADOW_TYPE = "Robot (replay)"

# Shadow robots that may be shown: id -> (display name, replay model of the
# current version). The export script reads the model keys from here unless told
# otherwise; one entry per robot, never older versions.
SHADOW_ROBOTS: Dict[str, Dict[str, str]] = {
    "S:MortyAI": {"name": "Morty AI (replay)", "short": "MortyAI"},
    "S:MortyAINovel": {"name": "Morty AI Novel (replay)", "short": "MortyAINovel"},
}

# Raw columns of shadow_robots.parquet.
RAW_SCHEMA = {
    "Player_ID": pl.String, "Player_Name": pl.String, "Model_Key": pl.String, "Model": pl.String,
    "tournament_id": pl.String, "Board": pl.Int32, "Contract": pl.String, "BidLvl": pl.Int32,
    "BidSuit": pl.String, "Dbl": pl.String, "Declarer_Direction": pl.String, "Tricks": pl.Int32,
    "Score_NS": pl.Int32, "Auction": pl.String, "DD_Tricks": pl.Int32, "Result_Source": pl.String,
}

# The entrant only plays in these series (Brill's robots bid), so a bidding replay says nothing there.
NOT_BID_BY_ENTRANT = ("Daily IMP - Declare only", "Daily IMP - Defend only")

_CONTRACT_RE = re.compile(r"^([1-7])([CDHSN])(XX|X)?$")
_PAR_STRAIN_RE = re.compile(r"[1-7]([CDHSN])")
_BOARD_FACTS = (
    "Event", "Event_Type", "Scoring", "Event_Time", "Date", "Boards_In_Event", "PBN", "Dealer", "Vul",
    "ParScore_NS", "ParContracts",
)


def is_shadow(player_id: Any) -> bool:
    return isinstance(player_id, str) and player_id.startswith("S:")


def shadow_flag() -> pl.Expr:
    return pl.col("Player_ID").str.starts_with("S:")


def parse_contract(text: Optional[str]) -> Tuple[Optional[int], Optional[str], str, str]:
    """'4SX' -> (4, 'S', 'X', '4SX'); 'Pass' or None -> (None, None, '', 'Pass')."""
    match = _CONTRACT_RE.match((text or "").upper().replace("NT", "N"))
    if not match:
        return None, None, "", "Pass"
    level, strain, dbl = int(match.group(1)), match.group(2), match.group(3) or ""
    return level, strain, dbl, f"{level}{strain}{dbl}"


def raw_from_replay(replay: pl.DataFrame, player_id: str, name: str, model_key: str, model: str) -> pl.DataFrame:
    """shadow_robots.parquet rows from one replay view's boards.parquet."""
    rows: List[Dict[str, Any]] = []
    for r in replay.iter_rows(named=True):
        level, strain, dbl, contract = parse_contract(r.get("contract"))
        declarer = r.get("declarer") if level is not None and r.get("declarer") in ("N", "E", "S", "W") else None
        rows.append({
            "Player_ID": player_id, "Player_Name": name, "Model_Key": model_key, "Model": model,
            "tournament_id": r["tournament_id"], "Board": r["board"],
            "Contract": contract, "BidLvl": level, "BidSuit": strain, "Dbl": dbl,
            "Declarer_Direction": declarer,
            "Tricks": r.get("tricks") if declarer else None,
            "Score_NS": r.get("score"),
            "Auction": r.get("auction"),
            "DD_Tricks": r.get("dd_tricks") if declarer else None,
            "Result_Source": r.get("result_source"),
        })
    return pl.DataFrame(rows, schema=RAW_SCHEMA)


# ---------------------------------------------------------------------------
# Boards: each shadow board scored against the real tables of that board
# ---------------------------------------------------------------------------

def _vulnerable(vul: str, declarer: str) -> bool:
    return vul in (("N_S", "Both") if declarer in ("N", "S") else ("E_W", "Both"))


def _mp_against(own: float, others: np.ndarray) -> Optional[float]:
    if len(others) == 0:
        return None
    return float(((others < own).sum() + 0.5 * (others == own).sum()) / len(others) * 100)


def _imps_against(own: float, others: np.ndarray, imps_fn) -> Optional[float]:
    if len(others) == 0:
        return None
    return float(imps_fn(own - others).mean())


def _contract_key(level: Any, strain: Any, declarer: Any) -> str:
    side = "NS" if declarer in ("N", "S") else ("EW" if declarer in ("E", "W") else "")
    return f"{'' if level is None else level}{strain or 'Pass'}{side}"


def shadow_boards(real: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    """Shadow board rows with the columns the leaderboard reads, each scored against the real tables of its board.

    real is the Elo dataset's boards with add_bidding_scores applied (it supplies the field and the board facts);
    raw is shadow_robots.parquet. Boards that are not in real, and boards of the series where the entrant does not
    bid, are left out. Lead columns are null (the replay records the contract and the result, not the cards).
    """
    from elo_brill import contract_score, imps  # late: elo_brill imports this module

    if raw.is_empty():
        return pl.DataFrame()
    board = ["tournament_id", "Board"]
    real = real.filter(~shadow_flag())
    fields = real.group_by(board, maintain_order=True).agg(
        *[pl.col(c).first() for c in _BOARD_FACTS],
        pl.col("Score_NS").alias("_scores"),
        pl.col("Bid_Score_NS").alias("_bid_scores"),
        pl.col("BidLvl").alias("_lvls"), pl.col("BidSuit").alias("_strains"),
        pl.col("Declarer_Direction").alias("_decls"),
        pl.col("Declarer_Direction").is_in(["N", "S"]).alias("_ns_declared"),
        pl.col("DD_Tricks_Diff").alias("_dd_diffs"),
        pl.col("Is_Par_Contract").alias("_par_contracts"),
    )
    joined = raw.join(fields, on=board, how="inner").filter(~pl.col("Event_Type").is_in(list(NOT_BID_BY_ENTRANT)))
    out: List[Dict[str, Any]] = []
    for r in joined.iter_rows(named=True):
        declarer, level, strain, dbl = r["Declarer_Direction"], r["BidLvl"], r["BidSuit"], r["Dbl"] or ""
        passed = declarer is None or level is None
        ns = declarer in ("N", "S")
        par_ns = r["ParScore_NS"]
        row = {k: r[k] for k in (
            "tournament_id", "Board", "Player_ID", "Player_Name", "Contract", "BidLvl", "BidSuit", "Dbl",
            "Declarer_Direction", "Tricks", "Score_NS", "Auction", "DD_Tricks", "Model_Key", "Model",
            "Result_Source", *_BOARD_FACTS)}
        row.update({"Player_Type": SHADOW_TYPE, "Table": None, "Site_Rank": None, "Lead": None,
                    "DD_Lead_Cost": None, "Lead_Is_DD_Best": None})
        if passed:
            row.update({"Result": None, "DD_Tricks_Diff": None, "DD_Score_NS": 0, "Bid_Score_NS": 0,
                        "Is_Par_Suit": None, "Sacrifice_Opportunity": None, "Is_Sacrifice": None})
        else:
            dd = r["DD_Tricks"]
            vul = _vulnerable(r["Vul"], declarer)
            made = dd is not None and dd >= level + 6
            dd_declarer = None if dd is None else contract_score(level, strain, dd, vul, "" if made else "X")
            bid_declarer = None if dd is None else contract_score(level, strain, dd, vul, dbl)
            sign = 1 if ns else -1
            par_declarer = sign * par_ns if par_ns is not None else None
            row.update({
                "Result": None if r["Tricks"] is None else r["Tricks"] - level - 6,
                "DD_Tricks_Diff": None if r["Tricks"] is None or dd is None else r["Tricks"] - dd,
                "DD_Score_NS": None if dd_declarer is None else sign * dd_declarer,
                "Bid_Score_NS": None if bid_declarer is None else sign * bid_declarer,
                "Is_Par_Suit": strain in set(_PAR_STRAIN_RE.findall(r["ParContracts"] or "")),
                "Sacrifice_Opportunity": None if par_declarer is None else par_declarer < 0,
                "Is_Sacrifice": None if par_declarer is None or dd_declarer is None
                else (par_declarer < 0 and par_declarer == dd_declarer),
            })
        score = r["Score_NS"]
        row["Is_Par_Contract"] = None if row["DD_Score_NS"] is None or par_ns is None else row["DD_Score_NS"] >= par_ns
        row["Is_Par_Score"] = None if score is None or par_ns is None else score >= par_ns
        row["Par_Diff_NS"] = None if score is None or par_ns is None else score - par_ns

        scores = np.asarray([s for s in r["_scores"] if s is not None], dtype=np.int64)
        row["Pct_NS"] = None if score is None else _mp_against(score, scores)
        row["IMP_NS"] = None if score is None else _imps_against(score, scores, imps)
        bids = np.asarray([s for s in r["_bid_scores"] if s is not None], dtype=np.int64)
        own_bid = row["Bid_Score_NS"]
        row["Bid_Pct_NS"] = None if own_bid is None else _mp_against(own_bid, bids)
        row["Bid_IMP_NS"] = None if own_bid is None else _imps_against(own_bid, bids, imps)
        keys = [_contract_key(lv, st, dc) for lv, st, dc in zip(r["_lvls"], r["_strains"], r["_decls"])]
        counts: Dict[str, int] = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        top = max(counts.values()) if counts else 0
        row["Is_Field_Contract"] = counts.get(_contract_key(level, strain, declarer), 0) == top and top > 0

        # Field residuals against all the real tables of the board (the leaderboard's add_field_residuals keeps
        # these for shadow rows).
        diffs = r["_dd_diffs"]
        decl_others = [d for d, isns in zip(diffs, r["_ns_declared"]) if isns and d is not None]
        def_others = [-d for d, dc in zip(diffs, r["_decls"]) if dc in ("E", "W") and d is not None]
        par_others = [100.0 * p for p in r["_par_contracts"] if p is not None]
        own_diff = row["DD_Tricks_Diff"]
        row["Declarer_Resid"] = (own_diff - float(np.mean(decl_others))
                                 if ns and own_diff is not None and decl_others else None)
        row["Defense_Resid"] = (-own_diff - float(np.mean(def_others))
                                if declarer in ("E", "W") and own_diff is not None and def_others else None)
        row["Lead_Cost_Resid"] = None
        row["Par_Rate_Resid"] = (100.0 * row["Is_Par_Contract"] - float(np.mean(par_others))
                                 if row["Is_Par_Contract"] is not None and par_others else None)
        out.append(row)
    frame = pl.DataFrame(out, infer_schema_length=None)
    casts = {c: real.schema[c] for c in frame.columns if c in real.schema and c not in ("Player_Type",)}
    return frame.with_columns(*[pl.col(c).cast(t) for c, t in casts.items()])


# ---------------------------------------------------------------------------
# Sessions and Elo
# ---------------------------------------------------------------------------

def _as_if_rank(value: Optional[float], others: Sequence[Optional[float]]) -> Optional[int]:
    """Rank the shadow would have among the real values (higher is better), ties sharing the better rank."""
    if value is None:
        return None
    return 1 + sum(1 for o in others if o is not None and o > value)


def shadow_sessions(boards: pl.DataFrame, real_sessions: pl.DataFrame, k_factor: Optional[float] = None) -> pl.DataFrame:
    """One row per shadow per event, columns as session_table + rate_sessions give real entrants.

    Field_Size is the real field; Pct_Rank / IMP_Rank / Site_Rank are the ranks the shadow would have had among the
    real entrants' figures (Site_Rank by the event's own measure: Pct at MP, IMP at IMP), the entrants themselves
    keeping theirs. Elo is replayed in time order against Field_Elo, the mean pre-event rating of the real entrants
    (real_sessions, rated without the shadows), so no shadow moves anyone. K is the entrants' (elo_brill.k_for of the
    shadow's own rated events so far) unless k_factor fixes it.
    """
    from elo_brill import _k, luck_variance, session_table  # late: elo_brill imports this module

    k = _k(k_factor)
    games: Dict[str, int] = {}

    if boards.is_empty():
        return real_sessions.clear()
    sessions = session_table(boards).drop("Field_Size", "Pct_Rank", "IMP_Rank", "Site_Rank")
    field = real_sessions.group_by("tournament_id").agg(
        pl.len().cast(pl.Int32).alias("Field_Size"),
        pl.col("Pct").alias("_pcts"), pl.col("IMP").alias("_imps"),
        pl.col("Elo_Before").mean().alias("Field_Elo"),
    )
    sessions = sessions.join(field, on="tournament_id", how="inner").sort("Event_Time", "tournament_id", "Player_ID")
    pct_rank, imp_rank, site_rank, before, after = [], [], [], [], []
    luck: List[Optional[float]] = []
    ratings: Dict[str, float] = {}
    variances: Dict[str, float] = {}
    for r in sessions.iter_rows(named=True):
        p_rank = _as_if_rank(r["Pct"], r["_pcts"])
        i_rank = _as_if_rank(r["IMP"], r["_imps"])
        pct_rank.append(p_rank)
        imp_rank.append(i_rank)
        site_rank.append(i_rank if r["Scoring"] == "IMP" else p_rank)
        rating = ratings.get(r["Player_ID"], DEFAULT_ELO)
        before.append(rating)
        if r["Pct"] is not None and r["Field_Elo"] is not None and r["Field_Size"] >= 1:
            n = games.get(r["Player_ID"], 0)
            rating = calculate_elo_from_percentage(
                rating, r["Pct"], r["Field_Elo"], k_factor=k(n) * r["Boards"] / r["Boards_In_Event"])
            ratings[r["Player_ID"]] = rating
            variances[r["Player_ID"]] = luck_variance(variances.get(r["Player_ID"]), k(n), rating - before[-1])
            games[r["Player_ID"]] = n + 1
        after.append(rating)
        luck.append(variances.get(r["Player_ID"]))
    sessions = sessions.drop("_pcts", "_imps").with_columns(
        pl.Series("Pct_Rank", pct_rank, dtype=pl.Int32),
        pl.Series("IMP_Rank", imp_rank, dtype=pl.Int32),
        pl.Series("Site_Rank", site_rank, dtype=pl.Int32),
        pl.Series("Elo_Before", before, dtype=pl.Float64),
        pl.Series("Elo_After", after, dtype=pl.Float64),
        pl.Series("Elo_Luck_Var", luck, dtype=pl.Float64),
    ).with_columns((pl.col("Elo_After") - pl.col("Elo_Before")).alias("Elo_Delta"))
    return sessions.select([c for c in real_sessions.columns if c in sessions.columns])


def rank_among_real(table: pl.DataFrame, column: str, alias: str, descending: bool = True) -> pl.DataFrame:
    """alias = rank by column among the real rows (shadows do not take a place); a shadow row gets the rank it
    would have had among them ("as if entered"). Null where column is null."""
    shadow = table["Player_ID"].str.starts_with("S:").to_numpy()
    values = table[column].cast(pl.Float64).to_numpy()
    real_values = values[~shadow & ~np.isnan(values)]
    ranks: List[Optional[int]] = []
    for value, sh in zip(values, shadow):
        if np.isnan(value):
            ranks.append(None)
            continue
        better = (real_values > value) if descending else (real_values < value)
        ranks.append(int(better.sum()) + 1)
    return table.with_columns(pl.Series(alias, ranks, dtype=pl.Int32))


def available(raw: pl.DataFrame) -> List[Tuple[str, str, str]]:
    """[(Player_ID, Player_Name, Model)] of the shadows in the data, in SHADOW_ROBOTS order."""
    if raw.is_empty():
        return []
    present = raw.group_by("Player_ID").agg(pl.col("Player_Name").first(), pl.col("Model").first())
    order = {pid: i for i, pid in enumerate(SHADOW_ROBOTS)}
    return sorted(((p, n, m) for p, n, m in present.iter_rows()), key=lambda t: (order.get(t[0], 99), t[1]))


def parse_ids(values: Iterable[str] | str | None, known: Iterable[str]) -> Tuple[str, ...]:
    """Shadow ids from names, short names or ids ('MortyAI', 'S:MortyAI', 'Morty AI (replay)'); unknown dropped."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = [v for v in re.split(r"[,;]", values)]
    known = list(known)
    lookup: Dict[str, str] = {}
    for pid in known:
        meta = SHADOW_ROBOTS.get(pid, {})
        for alias in (pid, pid[2:], meta.get("name"), meta.get("short")):
            if alias:
                lookup[alias.strip().casefold()] = pid
    picked = []
    for value in values:
        pid = lookup.get(str(value).strip().casefold())
        if pid and pid not in picked:
            picked.append(pid)
    return tuple(p for p in known if p in picked)
