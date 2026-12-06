"""'vs Morty': an ACBL player compared with Morty, our bridge robot, on the player's own deals.

Morty bids the player's and the partner's seats on every deal the player played (robots bid the opponents'
seats, since ACBL records no auctions). Morty's final contract and the player's real contract are scored against
the same real field. The files are written by the batch job (outside this repository) into VS_MORTY_DIR:

  vs_morty_players.parquet   one row per computed player (name, Elo, boards, engine stamp)
  vs_morty_boards.parquet    one row per board (both contracts, per-board scores, class, declarer/defense residual)
  vs_morty_optout.txt        ACBL ids that are never shown or computed
  vs_morty_requests.jsonl    requests to compute a player (written by request_player)

Every figure is a mean per board with a 95% range from a bootstrap over sessions.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

ROBOT_OPPONENT_SHIFT_MP = 1.7      # Morty's MP% with Morty, not robots, in the opponents' seats: -1.7 (pilot P1)
MIN_PARTNER_BOARDS = 300
BOOTSTRAP_REPS = 1000
COMPETITIVE = ("opp", "m_decl", "h_decl")
REQUEST_PLAYER_DAYS = 7
REQUEST_CLIENT_PER_DAY = 10

CAVEATS = [
    "ACBL records no auctions, so Morty bids against robot opponents from the first call. With Morty instead of "
    f"robots in the opponents' seats, Morty scores about {ROBOT_OPPONENT_SHIFT_MP} MP% lower; the ranking of "
    "players is unchanged.",
    "Opening leads cannot be compared: ACBL records no leads.",
    "Declarer and defense edges are the player's tricks against the other tables in the same deal; they include "
    "whatever the opponents gave away and cannot separate play from gifts.",
    "The overall line gives Morty average ACBL card play (a model fitted on ACBL games) and the player his real "
    "play, so it compares Morty's bidding plus average play with the player's whole game.",
    "Morty plays its own 2/1 GIB-style system with a copy of itself as partner.",
]

_LOCK = threading.Lock()
_CACHE: dict = {}


def data_dir(default_root: pathlib.Path | None = None) -> pathlib.Path:
    raw = os.environ.get("VS_MORTY_DIR", "").strip()
    if raw:
        return pathlib.Path(raw)
    root = default_root or pathlib.Path(__file__).resolve().parent / "data"
    return root / "vs_morty"


def optout_ids(d: pathlib.Path) -> set[str]:
    p = d / "vs_morty_optout.txt"
    if not p.exists():
        return set()
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")}


def load(d: pathlib.Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(players, boards), cached until either file changes."""
    pp, bp = d / "vs_morty_players.parquet", d / "vs_morty_boards.parquet"
    if not pp.exists() or not bp.exists():
        return pl.DataFrame(), pl.DataFrame()
    key = (str(d), pp.stat().st_mtime, bp.stat().st_mtime)
    with _LOCK:
        if _CACHE.get("key") != key:
            _CACHE["key"] = key
            _CACHE["players"] = pl.read_parquet(pp).with_columns(pl.col("player_id").cast(pl.Utf8))
            _CACHE["boards"] = pl.read_parquet(bp).with_columns(pl.col("player_id").cast(pl.Utf8))
        return _CACHE["players"], _CACHE["boards"]


def boot_mean(values, sessions, reps: int = BOOTSTRAP_REPS, seed: int = 1) -> dict:
    """{'mean', 'hw', 'n'}: mean per board and 95% half-width, resampling whole sessions."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(sessions)
    ok = ~np.isnan(v)
    v, s = v[ok], s[ok]
    if len(v) == 0:
        return {"mean": None, "hw": None, "n": 0}
    keys, inv = np.unique(s, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    if len(keys) < 2:
        return {"mean": float(v.mean()), "hw": None, "n": int(len(v))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(reps, len(keys)))
    means = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "hw": float((hi - lo) / 2), "n": int(len(v))}


def _pct(d: dict) -> dict:
    """fraction -> percentage points, rounded."""
    return {"mean": None if d["mean"] is None else round(d["mean"] * 100, 2),
            "hw": None if d["hw"] is None else round(d["hw"] * 100, 2), "n": d["n"]}


def _round(d: dict, digits: int) -> dict:
    return {"mean": None if d["mean"] is None else round(d["mean"], digits),
            "hw": None if d["hw"] is None else round(d["hw"], digits), "n": d["n"]}


def _share_pct(s: pl.Series) -> float | None:
    """Percent of true values, or None when there are none to count."""
    m = s.cast(pl.Float64).mean()
    return None if m is None else round(float(m) * 100, 1)


def headline(b: pl.DataFrame) -> dict:
    """The summary figures over a set of board rows (one player)."""
    b = b.with_columns(
        (pl.col("m_dd_mp") - pl.col("his_dd_mp")).alias("_gap"),
        (pl.col("m_dd_imp") - pl.col("his_dd_imp")).alias("_gap_imp"),
        (pl.col("m_rp_mp") - pl.col("act_mp")).alias("_overall"),
        (pl.col("m_rp_imp") - pl.col("act_imp")).alias("_overall_imp"),
    ).with_columns(
        pl.when(pl.col("cat").is_in(COMPETITIVE)).then(pl.col("_gap")).otherwise(0.0).alias("_comp"),
        pl.when(pl.col("cat").is_in(COMPETITIVE)).then(0.0).otherwise(pl.col("_gap")).alias("_cons"),
    )
    ss = b["session"].to_list()

    def col(name):
        return b[name].cast(pl.Float64).fill_nan(None).fill_null(np.nan).to_numpy()

    dec = b.filter(pl.col("role") == "declarer")
    dfn = b.filter(pl.col("role") == "defender")
    return {
        "boards": b.height,
        "sessions": b["session"].n_unique(),
        "bidding_gap_mp": _pct(boot_mean(col("_gap"), ss)),
        "bidding_gap_imp": _round(boot_mean(col("_gap_imp"), ss), 2),
        "competitive_mp": _pct(boot_mean(col("_comp"), ss)),
        "constructive_mp": _pct(boot_mean(col("_cons"), ss)),
        "his_contract_mp_dd": _pct(boot_mean(col("his_dd_mp"), ss)),
        "morty_contract_mp_dd": _pct(boot_mean(col("m_dd_mp"), ss)),
        "same_contract_pct": _share_pct(b["same_contract"]),
        "his_side_declares_pct": _share_pct(b["side_declares"]),
        "morty_side_declares_pct": _share_pct(b["m_side_declares"]),
        "declarer_edge_tricks": _round(boot_mean(dec["field_resid"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                                                 dec["session"].to_list()), 3),
        "defense_edge_tricks": _round(boot_mean((-dfn["field_resid"].cast(pl.Float64)).fill_null(np.nan).to_numpy(),
                                                dfn["session"].to_list()), 3),
        "real_mp": _pct(boot_mean(col("act_mp"), ss)),
        "morty_mp_model": _pct(boot_mean(col("m_rp_mp"), ss)),
        "overall_mp": _pct(boot_mean(col("_overall"), ss)),
        "overall_imp": _round(boot_mean(col("_overall_imp"), ss), 2),
    }


def _example(r: dict) -> dict:
    keys = ["id", "date", "session", "seat", "partner_name", "his_contract", "his_tricks", "his_act", "his_dd_mp",
            "m_contract", "m_auction", "m_lead", "m_dd_mp", "field_contracts", "n_others", "cat"]
    out = {k: r.get(k) for k in keys}
    for k in ("his_dd_mp", "m_dd_mp"):
        if out[k] is not None:
            out[k] = round(out[k] * 100, 1)
    if out["date"] is not None:
        out["date"] = str(out["date"])
    out["morty_minus_his_mp_dd"] = None if r.get("his_dd_mp") is None else round((r["m_dd_mp"] - r["his_dd_mp"]) * 100, 1)
    return out


def examples(b: pl.DataFrame, n: int = 3) -> list[dict]:
    """Morty's best board, its worst, and the biggest difference in constructive bidding, on fields of 5+."""
    b = b.filter(pl.col("n_others") >= 5).with_columns((pl.col("m_dd_mp") - pl.col("his_dd_mp")).alias("_d"))
    b = b.filter(pl.col("_d").is_not_nan() & pl.col("_d").is_not_null())
    if b.is_empty() or n <= 0:
        return []
    picks, seen = [], set()
    for frame in (b.sort("_d", descending=True), b.sort("_d"),
                  b.filter(~pl.col("cat").is_in(COMPETITIVE)).sort(pl.col("_d").abs(), descending=True)):
        for r in frame.head(5).iter_rows(named=True):
            if r["id"] not in seen:
                seen.add(r["id"])
                picks.append(_example(r))
                break
    return picks[:n]


def summarize(players: pl.DataFrame, boards: pl.DataFrame, player: str, partner: str | None = None,
              venue: str = "all", n_examples: int = 3, opted_out: set[str] | None = None) -> dict | None:
    """The 'vs Morty' answer for one player; None when the player is not computed (or opted out)."""
    player = str(player).strip()
    if opted_out and player in opted_out:
        return None
    if players.is_empty():
        return None
    meta = players.filter(pl.col("player_id") == player)
    if meta.is_empty():
        return None
    m = meta.row(0, named=True)
    b = boards.filter(pl.col("player_id") == player)
    if venue in ("club", "tournament"):
        b = b.filter(pl.col("kind") == venue)
    by_partner = []
    if b.height:
        counts = b.group_by(["partner_id"]).agg(pl.len().alias("n"), pl.col("partner_name").last()).sort("n", descending=True)
        big = counts.filter((pl.col("n") >= MIN_PARTNER_BOARDS) & pl.col("partner_id").is_not_null())
        for r in big.iter_rows(named=True):
            h = headline(b.filter(pl.col("partner_id") == r["partner_id"]))
            by_partner.append({"partner_id": r["partner_id"], "partner_name": r["partner_name"], **h})
        rest = b.filter(pl.col("partner_id").is_null() | ~pl.col("partner_id").is_in(big["partner_id"].to_list()))
        if rest.height:
            by_partner.append({"partner_id": None, "partner_name": "Others", **headline(rest)})
    if partner:
        b = b.filter(pl.col("partner_id") == str(partner))
    return {
        "player_id": player,
        "name": m.get("name"),
        "elo": None if m.get("elo") is None else round(m["elo"], 1),
        "venue": venue,
        "partner": partner,
        "headline": headline(b) if b.height else None,
        "by_partner": by_partner,
        "examples": examples(b, n_examples) if b.height else [],
        "caveats": CAVEATS,
        "robot_opponent_shift_mp": ROBOT_OPPONENT_SHIFT_MP,
        "stamp": {k: m.get(k) for k in ("engine_sha", "served_config_md5", "opponents", "method", "card_play_replay",
                                         "computed_at", "first_date", "last_date")},
        "units": "MP figures are percentage points; Morty minus the player unless named otherwise; hw = 95% half-width",
    }


def _client_key(client: str | None) -> str:
    return hashlib.sha256((client or "?").encode()).hexdigest()[:16]


def request_player(d: pathlib.Path, player: str, client: str | None, now: datetime | None = None) -> dict:
    """Queue a player for computing. One request a player a week, REQUEST_CLIENT_PER_DAY a client a day.
    Returns {'status': queued|already_queued|computed|opted_out|rate_limited|invalid, ...}."""
    now = now or datetime.now(timezone.utc)
    player = str(player).strip()
    if not player.isdigit() or len(player) > 10:
        return {"status": "invalid", "detail": "player must be an ACBL player number"}
    if player in optout_ids(d):
        return {"status": "opted_out"}
    players, _ = load(d)
    if not players.is_empty() and player in players["player_id"].to_list():
        return {"status": "computed"}
    q = d / "vs_morty_requests.jsonl"
    rows = []
    if q.exists():
        for line in q.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    week = now - timedelta(days=REQUEST_PLAYER_DAYS)
    day = now - timedelta(days=1)
    for r in rows:
        if r["player"] == player and datetime.fromisoformat(r["at"]) >= week:
            return {"status": "already_queued", "request_id": r["request_id"], "at": r["at"]}
    ck = _client_key(client)
    if sum(1 for r in rows if r.get("client") == ck and datetime.fromisoformat(r["at"]) >= day) >= REQUEST_CLIENT_PER_DAY:
        return {"status": "rate_limited", "detail": f"at most {REQUEST_CLIENT_PER_DAY} requests a day"}
    rid = hashlib.sha256(f"{player}:{now.isoformat()}".encode()).hexdigest()[:12]
    entry = {"request_id": rid, "player": player, "at": now.isoformat(timespec="seconds"), "client": ck}
    d.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(q, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"status": "queued", "request_id": rid, "at": entry["at"]}
