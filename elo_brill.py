"""Brill Bridge Challenge Elo dataset: fetch, score, rate, rank.

Brill (https://brill.aalborgdata.dk) runs daily eight-board events. Every
entrant, human or robot, sits South at their own table beside three Brill
robots, and all entrants play the same boards. There are no partnerships to
rate, only entrants.

Data path
  brill_client (postmortem-brill)   signed-in reads of the site's database
  fetch_new_tournaments()           closed events not built yet -> board rows
  augment_boards()                  double dummy, par, lead cost, matchpoints, cross-IMPs
  add_bidding_scores()              contracts scored double dummy against the other tables (at load)
  add_deviation_flags()             off-system calls by the entrant (brill_deviations, at load)
  boards/{tournament_id}.parquet    one fragment per event (the cache)
  brill_boards.parquet              all fragments, one row per entrant per board
  brill_sessions.parquet            one row per entrant per event, with Elo

Elo is replayed over every event in time order: an entrant's score is the mean
of their board matchpoint percentages against the other tables (for IMP events
as well), and the expectation comes from their rating against the mean rating
of the rest of the field. A view of one event series or one scoring replays
Elo over those events alone (rated_selection), and every view is shown on one
fixed scale (DISPLAY_SCALE, frozen; elo_scale recomputes it for a review).

The step falls as an entrant's history grows (k_for): 32 for a first event, about
9 after 60. Chosen 2026-12-16 in src/brill-elo-study (better prediction of the
next event than a fixed K 32, and less than half the larger day-to-day swings).

Env:
  BRILL_ELO_CACHE_DIR   dataset directory (default data/brill next to this file)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import sys
import threading
import urllib.parse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

import brill_deviations
import brill_shadows
from acbl_display_scale import display_scale
from elo_common import (
    CHESS_DISPLAY_MEAN,
    CHESS_DISPLAY_SD,
    DEFAULT_ELO,
    calculate_elo_from_percentage,
    get_elo_title,
    zscore_to_chess,
)

_APP_DIR = pathlib.Path(__file__).resolve().parent
CACHE_DIR = pathlib.Path(os.environ.get("BRILL_ELO_CACHE_DIR", str(_APP_DIR / "data" / "brill")))
FRAGMENT_DIR = CACHE_DIR / "boards"
BOARDS_PATH = CACHE_DIR / "brill_boards.parquet"
SESSIONS_PATH = CACHE_DIR / "brill_sessions.parquet"
METADATA_PATH = CACHE_DIR / "brill_elo_metadata.json"
# Shadow robots (brill_shadows.py): written by scripts/export_shadow_robots.py, optional.
SHADOW_PATH = CACHE_DIR / brill_shadows.SHADOW_FILE

# Bump when a fragment's columns or their meaning change; old fragments are rebuilt.
SCHEMA_VERSION = 3  # 2: IMP_NS on the WBF table (2026-11-26); 3: Auction (2026-12-12)

# Deprecated event series, one event each: they count for nothing here (owner, 2026-12-30). Their fragments stay on disk.
RETIRED_EVENT_TYPES = ("EBU Sunday", "Daily MP - 2025.08.20")

SEATS = ("N", "E", "S", "W")
STRAINS = "SHDCN"
DD_COLUMNS = tuple(f"DD_{seat}_{strain}" for seat in SEATS for strain in STRAINS)
HUMAN, ROBOT = "Human", "Robot"
# Every entrant sits South: they play the hand when North or South declares
# and make the opening lead when East declares.
ENTRANT_DECLARES = ("N", "S")
ENTRANT_LEADS_AGAINST = "E"
POSTMORTEM_URL = "https://brill.postmortem.chat"

_VUL_TO_MLBRIDGE = {"None": "None", "NS": "N_S", "EW": "E_W", "All": "Both"}
_CONTRACT_RE = re.compile(r"^([1-7])(NT|N|[SHDC])(XX|X)?$")
_CARD_RE = re.compile(r"^[SHDC][AKQJT2-9]$")
_EVENT_DATE_RE = re.compile(r"\s*[—–-]\s*\d{4}-\d{2}-\d{2}\s*$")
_RESULT_COLUMNS = (
    "board_number,contract,declarer,tricks,ns_score,dealer,vulnerability,deal_pbn,play_pbn,auction_pbn,"
    "participant_id,participant:challenge_participants!participant_id("
    "id,display_name,participant_type,robot_name,user_id,join_order)"
)
_STANDING_COLUMNS = "tournament_id,display_name,user_id,final_rank"
_ID_CHUNK = 40
# The WBF IMP table, as Brill's own site scores (js/scoring.js): a difference of at
# least each bound scores 1, 2, 3, ... IMPs (0-10 = 0, 20-40 = 1, 50-80 = 2, ...).
# Use with np.searchsorted(..., side="right"), as imps() does. Until 2026-11-26 this
# held the top edges [10, 40, 80, ...] instead, which with side="right" gave one IMP
# too many at every top edge (10 points = 1 IMP, 40 = 2, 80 = 3, ...).
_IMP_BOUNDS = np.array(
    [20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100, 1300,
     1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000]
)


def imps(diff):
    """IMPs, with their sign, for a score difference (a number or an array)."""
    diff = np.asarray(diff)
    return np.sign(diff) * np.searchsorted(_IMP_BOUNDS, np.abs(diff), side="right")

_build_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Imports that live outside this repo
# ---------------------------------------------------------------------------

def _sibling(name: str, marker: str) -> pathlib.Path:
    """A project folder beside (dev tree) or inside (container) this one."""
    for root in (_APP_DIR / name, _APP_DIR.parent / name):
        if (root / marker).exists():
            return root
    raise FileNotFoundError(f"{name} not found at {_APP_DIR / name} or {_APP_DIR.parent / name}")


def _brill_modules() -> Tuple[Any, Any]:
    """(brill_client, brill_pbn) from postmortem-brill, which holds the sign-in."""
    root = str(_sibling("postmortem-brill", "brill_client.py"))
    if root not in sys.path:
        sys.path.append(root)
    import brill_client
    import brill_pbn

    return brill_client, brill_pbn


def _augment_lib() -> Any:
    root = str(_sibling("mlBridge", "mlBridgeAugmentLib.py").parent)
    if root not in sys.path:
        sys.path.append(root)
    from mlBridge import mlBridgeAugmentLib

    return mlBridgeAugmentLib


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def player_identity(participant: Dict[str, Any]) -> Tuple[str, str, str]:
    """(Player_ID, Player_Name, Player_Type) of one challenge participant.

    A human keeps one id across events and name changes: a short hash of the
    site's account id, so the account id itself is never published. A robot is
    its robot name.
    """
    name = (participant.get("display_name") or "").strip()
    if participant.get("participant_type") == "robot":
        robot = (participant.get("robot_name") or name or "Robot").strip()
        return f"R:{robot}", name or robot, ROBOT
    user_id = participant.get("user_id")
    if user_id:
        return "H:" + hashlib.sha256(str(user_id).encode()).hexdigest()[:10], name or "Unknown", HUMAN
    return f"N:{name or 'Unknown'}", name or "Unknown", HUMAN


def event_type(name: Optional[str]) -> str:
    """'Daily MP — 2026-11-13' -> 'Daily MP'."""
    return _EVENT_DATE_RE.sub("", (name or "").strip()) or "Unknown"


def _most_common(values: Iterable[Any]) -> Any:
    counted = Counter(v for v in values if v not in (None, ""))
    return counted.most_common(1)[0][0] if counted else None


def auction_text(auction: Any, brill_pbn: Any) -> Optional[str]:
    """A stored Brill auction as calls from the dealer, space separated: 'P 1C X 1H P ...'
    (P, X, XX, 1C..7N; alert notes dropped). None when the table has no auction."""
    text, _ = brill_pbn._format_auction(auction)
    calls = []
    for token in text.split():
        if re.fullmatch(r"=\d+=", token):
            continue
        token = token.upper()
        calls.append({"PASS": "P"}.get(token, token.replace("NT", "N")))
    return " ".join(calls) or None


def tournament_board_rows(
    tournament: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    standings: Sequence[Dict[str, Any]],
    brill_pbn: Any,
) -> List[Dict[str, Any]]:
    """One row per entrant per board, before double-dummy work."""
    from endplay.types import Deal

    rank_by_user = {s["user_id"]: s.get("final_rank") for s in standings if s.get("user_id")}
    rank_by_name = {s.get("display_name"): s.get("final_rank") for s in standings if not s.get("user_id")}
    event_time = tournament.get("starts_at") or tournament.get("created_at") or ""
    boards_in_event = max((r.get("board_number") or 0 for r in results), default=0)

    # A robot's row often has no deal and a placeholder dealer and vulnerability;
    # the rows that carry the deal say what the board is.
    board_facts: Dict[int, Dict[str, Any]] = {}
    for number in {r.get("board_number") for r in results}:
        with_deal = [r for r in results if r.get("board_number") == number and r.get("deal_pbn")]
        deal = _most_common(r["deal_pbn"] for r in with_deal)
        if not deal:
            continue
        same = [r for r in with_deal if r["deal_pbn"] == deal]
        dealer = _most_common(r.get("dealer") for r in same)
        if not re.match(r"^[NESW]:", deal):
            deal = f"{dealer}:{deal}"
        vul = _most_common(brill_pbn.vulnerable_to_pbn(r.get("vulnerability")) for r in same)
        board_facts[number] = {
            "PBN": Deal(deal).to_pbn(),
            "Dealer": dealer,
            "Vul": _VUL_TO_MLBRIDGE[vul],
        }

    rows: List[Dict[str, Any]] = []
    for result in results:
        facts = board_facts.get(result.get("board_number"))
        if facts is None or result.get("ns_score") is None:
            continue
        participant = result.get("participant") or {}
        player_id, player_name, player_type = player_identity(participant)
        contract = brill_pbn.contract_to_pbn(result.get("contract")).upper().replace(" ", "")
        parsed = _CONTRACT_RE.match(contract)
        declarer = result.get("declarer") if result.get("declarer") in SEATS else None
        if parsed and declarer:
            level, strain, dbl = int(parsed.group(1)), parsed.group(2)[0], parsed.group(3) or ""
            tricks = int(result.get("tricks") or 0)
            cards = [str(c).upper() for c in brill_pbn._tokens(result.get("play_pbn"))]
            lead = cards[0] if cards and _CARD_RE.match(cards[0]) else None
            contract_text = f"{level}{strain}{dbl}"
        else:  # passed out
            level = strain = declarer = tricks = lead = None
            dbl, contract_text = "", "Pass"
        official_rank = (
            rank_by_user.get(participant.get("user_id")) if participant.get("user_id")
            else rank_by_name.get(participant.get("display_name"))
        )
        rows.append({
            "tournament_id": tournament["id"],
            "Event": tournament.get("name") or "",
            "Event_Type": event_type(tournament.get("name")),
            "Scoring": "IMP" if tournament.get("scoring_method") == "imp" else "MP",
            "Event_Time": event_time,
            "Date": event_time[:10],
            "Boards_In_Event": boards_in_event,
            "Board": result.get("board_number"),
            "Player_ID": player_id,
            "Player_Name": player_name,
            "Player_Type": player_type,
            "Table": participant.get("join_order"),
            "Site_Rank": official_rank,
            **facts,
            "Contract": contract_text,
            "BidLvl": level,
            "BidSuit": strain,
            "Dbl": dbl,
            "Declarer_Direction": declarer,
            "Tricks": tricks,
            "Score_NS": int(result["ns_score"]),
            "Lead": lead,
            "Auction": auction_text(result.get("auction_pbn"), brill_pbn),
        })
    return rows


_ROW_SCHEMA = {
    "tournament_id": pl.String, "Event": pl.String, "Event_Type": pl.String, "Scoring": pl.String,
    "Event_Time": pl.String, "Date": pl.String, "Boards_In_Event": pl.Int32, "Board": pl.Int32,
    "Player_ID": pl.String, "Player_Name": pl.String, "Player_Type": pl.String, "Table": pl.Int32,
    "Site_Rank": pl.Int32, "PBN": pl.String, "Dealer": pl.String, "Vul": pl.String,
    "Contract": pl.String, "BidLvl": pl.Int32, "BidSuit": pl.String, "Dbl": pl.String,
    "Declarer_Direction": pl.String, "Tricks": pl.Int32, "Score_NS": pl.Int32, "Lead": pl.String,
    "Auction": pl.String,
}


def incomplete_event(rows: Sequence[Dict[str, Any]], standings: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Why an event's rows are not final yet, or None when they are.

    Final means Brill has ranked the field and every ranked entrant has board rows.
    Entrants without a final rank (unfinished entries) are not required.
    """
    ranked = [s for s in standings if s.get("final_rank") is not None]
    if not ranked:
        return "no final ranks yet"
    have = {row["Player_Name"] for row in rows} | {row["Player_ID"] for row in rows}
    absent = [s.get("display_name") for s in ranked
              if s.get("display_name") not in have and f"R:{s.get('display_name')}" not in have]
    if len(absent) > len(ranked) // 2:
        return f"board rows for {len(ranked) - len(absent)} of {len(ranked)} ranked entrants"
    return None


def list_closed_tournaments() -> List[Dict[str, Any]]:
    """Every closed field event on the site, oldest first."""
    client, _ = _brill_modules()
    # brill_client has no public "all tournaments" read; its paginated select is the same call.
    rows = client._select("tournaments", {
        "select": client._TOURNAMENT_COLUMNS,
        "tournament_type": f'in.({",".join(client.FIELD_TYPES)})',
        "order": "created_at.asc",
    })
    return [row for row in rows if client.is_closed(row)]


# Skipped events this recent are tried again at every refresh: Brill can close an event before its
# results are readable, and an event fetched then has "no board results" (2026-12-08/09: four
# Declare only / Defend only events stayed out of the ratings for good).
RETRY_SKIPPED_DAYS = 14


def skips_to_retry(closed: Sequence[Dict[str, Any]], skipped: Dict[str, str], today: date) -> set[str]:
    """Skipped events played within RETRY_SKIPPED_DAYS of today: fetch them again."""
    since = (today - timedelta(days=RETRY_SKIPPED_DAYS)).isoformat()
    return {
        t["id"] for t in closed
        if t["id"] in skipped and (t.get("starts_at") or t.get("created_at") or "")[:10] >= since
    }


def built_tournament_ids() -> set[str]:
    if not FRAGMENT_DIR.is_dir():
        return set()
    return {path.stem for path in FRAGMENT_DIR.glob("*.parquet")}


def _skipped_ids() -> Dict[str, str]:
    """Closed events with nothing to rate (no challenge, or no readable boards): id -> reason."""
    return dict(read_metadata().get("skipped") or {})


def fetch_board_rows(
    tournaments: Sequence[Dict[str, Any]],
    progress: Optional[Callable[[Iterable], Iterable]] = None,
) -> Tuple[pl.DataFrame, Dict[str, str]]:
    """Board rows for these tournaments, and the ones that had none: id -> reason."""
    client, brill_pbn = _brill_modules()
    ids = [t["id"] for t in tournaments]
    challenge_of: Dict[str, str] = {}
    standings: Dict[str, List[Dict[str, Any]]] = {}
    for start in range(0, len(ids), _ID_CHUNK):
        chunk = f'in.({",".join(ids[start:start + _ID_CHUNK])})'
        for row in client._select("tournament_rounds", {
            "select": "tournament_id,round_number,challenge_id",
            "tournament_id": chunk,
            "challenge_id": "not.is.null",
            "order": "tournament_id,round_number",
        }):
            challenge_of.setdefault(row["tournament_id"], row["challenge_id"])
        for row in client._select("tournament_players", {"select": _STANDING_COLUMNS, "tournament_id": chunk}):
            standings.setdefault(row["tournament_id"], []).append(row)

    rows: List[Dict[str, Any]] = []
    skipped: Dict[str, str] = {}
    for tournament in (progress(tournaments) if progress else tournaments):
        challenge_id = challenge_of.get(tournament["id"])
        if not challenge_id:
            skipped[tournament["id"]] = "no field round"
            continue
        results = client._select("challenge_board_results", {
            "select": _RESULT_COLUMNS,
            "challenge_id": f"eq.{challenge_id}",
            "order": "board_number.asc",
        })
        event_standings = standings.get(tournament["id"], [])
        found = tournament_board_rows(tournament, results, event_standings, brill_pbn)
        if not found:
            skipped[tournament["id"]] = "no board results"
            continue
        missing = incomplete_event(found, event_standings)
        if missing:
            # Brill can close an event before its field's results and final ranks are readable
            # (2026-12-01: four events were saved with the signed-in user's row only). Leave the
            # event unbuilt and unskipped, so the next refresh fetches it again.
            print(f"event {tournament['id']} ({tournament.get('name')}) not saved yet: {missing}", flush=True)
            continue
        rows.extend(found)
    return pl.DataFrame(rows, schema=_ROW_SCHEMA), skipped


# ---------------------------------------------------------------------------
# Augment: double dummy, par, lead cost, matchpoints, cross-IMPs
# ---------------------------------------------------------------------------

def _dd_tables(pbns: Sequence[str], augment_lib: Any) -> pl.DataFrame:
    from endplay.types import Deal

    tables = augment_lib.solve_dd_for_deals([Deal(pbn) for pbn in pbns])
    records = []
    for pbn, table in zip(pbns, tables):
        by_seat = table.to_list(player_major=True)
        records.append({"PBN": pbn, **{
            f"DD_{seat}_{strain}": int(by_seat[i][j])
            for i, seat in enumerate(SEATS) for j, strain in enumerate(STRAINS)
        }})
    return pl.DataFrame(records, schema={"PBN": pl.String, **{c: pl.Int32 for c in DD_COLUMNS}})


def _par_rows(deals: pl.DataFrame, augment_lib: Any) -> pl.DataFrame:
    """Par score (NS view), par strains and a readable par contract list per deal."""
    records = []
    for rec in deals.iter_rows(named=True):
        table = augment_lib._list_to_ddtable(
            [[int(rec[f"DD_{seat}_{strain}"]) for strain in STRAINS] for seat in SEATS])
        parlist = augment_lib.par(
            table, augment_lib.VulToEndplayVul_d[rec["Vul"]], augment_lib.DealerToEndPlayDealer_d[rec["Dealer"]])
        strains, texts = set(), []
        for contract in parlist:
            strain = STRAINS[int(contract.denom)]
            strains.add(strain)
            result = "=" if contract.result == 0 else f"{contract.result:+d}"
            text = f"{contract.level}{strain}{contract.penalty.abbr}{result} {contract.declarer.abbr}"
            if text not in texts:
                texts.append(text)
        records.append({
            "PBN": rec["PBN"], "Dealer": rec["Dealer"], "Vul": rec["Vul"],
            "ParScore_NS": int(parlist.score),
            "_Par_Strains": sorted(strains),
            "ParContracts": ", ".join(texts) or "Pass",
        })
    return pl.DataFrame(records, schema={
        "PBN": pl.String, "Dealer": pl.String, "Vul": pl.String, "ParScore_NS": pl.Int32,
        "_Par_Strains": pl.List(pl.String), "ParContracts": pl.String,
    })


def _dd_tricks_expr() -> pl.Expr:
    expr = pl.lit(None, dtype=pl.Int32)
    for seat in SEATS:
        for strain in STRAINS:
            expr = (
                pl.when((pl.col("Declarer_Direction") == seat) & (pl.col("BidSuit") == strain))
                .then(pl.col(f"DD_{seat}_{strain}"))
                .otherwise(expr)
            )
    return expr


def cross_imps(scores: np.ndarray) -> np.ndarray:
    """Each table's mean IMP result against every other table of the board."""
    if len(scores) < 2:
        return np.full(len(scores), np.nan)
    diff = scores[:, None] - scores[None, :]
    return imps(diff).sum(axis=1) / (len(scores) - 1)


def add_field_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Pct_NS (0-100 matchpoint percentage) and IMP_NS (cross-IMPs) against the
    other tables that played the same board of the same event."""
    board = ["tournament_id", "Board"]
    tables = pl.len().over(board)
    df = df.with_columns(
        pl.when(tables > 1)
        .then((pl.col("Score_NS").rank(method="average").over(board) - 1) / (tables - 1) * 100)
        .otherwise(None)
        .alias("Pct_NS")
    )
    imps = (
        df.group_by(board, maintain_order=True)
        .agg(pl.col("Player_ID"), pl.col("Score_NS").alias("_scores"))
        .with_columns(
            pl.col("_scores").map_elements(
                lambda s: cross_imps(np.asarray(s, dtype=np.int64)).tolist(),
                return_dtype=pl.List(pl.Float64),
            ).alias("IMP_NS")
        )
        .drop("_scores")
        .explode("Player_ID", "IMP_NS")
    )
    return df.join(imps, on=[*board, "Player_ID"], how="left", validate="1:1")


def contract_score(level: int, strain: str, tricks: int, vulnerable: bool, dbl: str = "") -> int:
    """Duplicate score for the declaring side of a contract that took tricks."""
    multiplier = {"": 1, "X": 2, "XX": 4}[dbl]
    result = tricks - level - 6
    if result < 0:
        down = -result
        if not dbl:
            return -down * (100 if vulnerable else 50)
        if vulnerable:
            penalty = 200 + 300 * (down - 1)
        else:
            penalty = 100 + 200 * min(down - 1, 2) + 300 * max(down - 3, 0)
        return -penalty * multiplier // 2
    per_trick = 20 if strain in "CD" else 30
    trick_score = (per_trick * level + (10 if strain == "N" else 0)) * multiplier
    if trick_score >= 100:
        score = trick_score + (500 if vulnerable else 300)
    else:
        score = trick_score + 50
    if level == 6:
        score += 750 if vulnerable else 500
    elif level == 7:
        score += 1500 if vulnerable else 1000
    if dbl:
        score += 50 * multiplier // 2
        score += result * (200 if vulnerable else 100) * multiplier // 2
    else:
        score += result * per_trick
    return score


def add_bidding_scores(boards: pl.DataFrame) -> pl.DataFrame:
    """Score each table's final contract double dummy, as bid (its double
    included), and compare it with the other tables of the board.

    Bid_Score_NS is that score from the entrant's (North-South) side,
    Bid_Pct_NS its matchpoint percentage and Bid_IMP_NS its cross-IMPs against
    the other tables' contracts, also played double dummy, so the play and the
    defense drop out and what is left is the auction. Is_Field_Contract says
    whether the table reached the board's most common contract (level, strain
    and declaring side; ties all count).
    """
    vulnerable = (
        pl.when(pl.col("Declarer_Direction").is_in(["N", "S"])).then(pl.col("Vul").is_in(["N_S", "Both"]))
        .otherwise(pl.col("Vul").is_in(["E_W", "Both"]))
    )
    declarer_score = pl.struct(
        "BidLvl", "BidSuit", "DD_Tricks", vulnerable.alias("_vul"), "Dbl",
    ).map_elements(
        lambda r: None if r["BidLvl"] is None else contract_score(
            r["BidLvl"], r["BidSuit"], r["DD_Tricks"], r["_vul"], r["Dbl"] or ""),
        return_dtype=pl.Int32,
    )
    declaring_side = (
        pl.when(pl.col("Declarer_Direction").is_in(["N", "S"])).then(pl.lit("NS"))
        .when(pl.col("Declarer_Direction").is_in(["E", "W"])).then(pl.lit("EW"))
        .otherwise(pl.lit(""))
    )
    board = ["tournament_id", "Board"]
    tables = pl.len().over(board)
    contract_key = pl.concat_str(
        pl.col("BidLvl").cast(pl.String).fill_null(""), pl.col("BidSuit").fill_null("Pass"), declaring_side,
    )
    df = boards.with_columns(
        pl.when(pl.col("Declarer_Direction").is_null()).then(0)
        .when(pl.col("Declarer_Direction").is_in(["N", "S"])).then(declarer_score)
        .otherwise(-declarer_score)
        .cast(pl.Int32).alias("Bid_Score_NS"),
        contract_key.alias("_contract_key"),
    ).with_columns(
        pl.when(tables > 1)
        .then((pl.col("Bid_Score_NS").rank(method="average").over(board) - 1) / (tables - 1) * 100)
        .otherwise(None)
        .alias("Bid_Pct_NS"),
        (pl.len().over(*board, "_contract_key") == pl.len().over(*board, "_contract_key").max().over(board))
        .alias("Is_Field_Contract"),
    )
    imps = (
        df.group_by(board, maintain_order=True)
        .agg(pl.col("Player_ID"), pl.col("Bid_Score_NS").alias("_scores"))
        .with_columns(
            pl.col("_scores").map_elements(
                lambda s: cross_imps(np.asarray(s, dtype=np.int64)).tolist(),
                return_dtype=pl.List(pl.Float64),
            ).alias("Bid_IMP_NS")
        )
        .drop("_scores")
        .explode("Player_ID", "Bid_IMP_NS")
    )
    return df.drop("_contract_key").join(imps, on=[*board, "Player_ID"], how="left", validate="1:1")


def augment_boards(rows: pl.DataFrame) -> pl.DataFrame:
    """Add the double-dummy, par, lead and field-comparison columns to board rows."""
    if rows.is_empty():
        return rows
    augment_lib = _augment_lib()
    scores_d = augment_lib.precompute_contract_score_tables()[1]

    df = rows.join(_dd_tables(rows["PBN"].unique(maintain_order=True).to_list(), augment_lib), on="PBN", how="left")
    deals = df.select("PBN", "Dealer", "Vul", *DD_COLUMNS).unique(subset=["PBN", "Dealer", "Vul"], maintain_order=True)
    df = df.join(_par_rows(deals, augment_lib), on=["PBN", "Dealer", "Vul"], how="left")

    declarer_ns = pl.col("Declarer_Direction").is_in(["N", "S"])
    passed_out = pl.col("Declarer_Direction").is_null()
    vul_declarer = (
        pl.when(declarer_ns).then(pl.col("Vul").is_in(["N_S", "Both"]))
        .otherwise(pl.col("Vul").is_in(["E_W", "Both"]))
    )
    df = df.with_columns(
        _dd_tricks_expr().alias("DD_Tricks"),
        (pl.col("Tricks") - pl.col("BidLvl") - 6).alias("Result"),
        vul_declarer.alias("_Vul_Declarer"),
    ).with_columns(
        (pl.col("Tricks") - pl.col("DD_Tricks")).alias("DD_Tricks_Diff"),
        # Score of the contract played double dummy. As in mlBridge, a contract
        # that goes down is scored doubled, so a sacrifice equals the par score.
        pl.struct("BidLvl", "BidSuit", "DD_Tricks", "_Vul_Declarer").map_elements(
            lambda r: scores_d.get((r["BidLvl"], r["BidSuit"], r["DD_Tricks"], r["_Vul_Declarer"])),
            return_dtype=pl.Int32,
        ).alias("_DD_Score_Declarer"),
    ).with_columns(
        pl.when(passed_out).then(0)
        .when(declarer_ns).then(pl.col("_DD_Score_Declarer"))
        .otherwise(-pl.col("_DD_Score_Declarer"))
        .cast(pl.Int32).alias("DD_Score_NS"),
        pl.when(declarer_ns).then(pl.col("ParScore_NS")).otherwise(-pl.col("ParScore_NS")).alias("_Par_Declarer"),
    ).with_columns(
        pl.when(passed_out).then(None)
        .otherwise(pl.col("_Par_Strains").list.contains(pl.col("BidSuit")))
        .alias("Is_Par_Suit"),
        (pl.col("DD_Score_NS") >= pl.col("ParScore_NS")).alias("Is_Par_Contract"),
        (pl.col("Score_NS") >= pl.col("ParScore_NS")).alias("Is_Par_Score"),
        (pl.col("Score_NS") - pl.col("ParScore_NS")).alias("Par_Diff_NS"),
        pl.when(passed_out).then(None).otherwise(pl.col("_Par_Declarer") < 0).alias("Sacrifice_Opportunity"),
        pl.when(passed_out).then(None)
        .otherwise((pl.col("_Par_Declarer") < 0) & (pl.col("_Par_Declarer") == pl.col("_DD_Score_Declarer")))
        .alias("Is_Sacrifice"),
    )
    df = augment_lib.add_dd_lead_cost(df)
    df = add_field_scores(df)
    return df.drop(*DD_COLUMNS, "_Par_Strains", "_Vul_Declarer", "_DD_Score_Declarer", "_Par_Declarer")


# ---------------------------------------------------------------------------
# Elo
# ---------------------------------------------------------------------------

def board_left_pct(boards: pl.DataFrame) -> pl.DataFrame:
    """tournament_id, Player_ID, Board_Left_Pct of every event an entrant did not finish: the lowest percentage any
    table had on the first board without a result. Null when no other table's result can be compared there."""
    entry = ["tournament_id", "Player_ID"]
    short = boards.group_by(entry).agg(
        pl.len().alias("_played"), pl.col("Boards_In_Event").first()).filter(pl.col("_played") < pl.col("Boards_In_Event"))
    worst = boards.group_by("tournament_id", "Board").agg(pl.col("Pct_NS").min().alias("Board_Left_Pct"))
    return (
        short.select(entry).join(worst, on="tournament_id")
        .join(boards.select(*entry, "Board"), on=[*entry, "Board"], how="anti")
        .sort(*entry, "Board").unique(entry, keep="first", maintain_order=True).drop("Board")
    )


def _with_board_left(pct: Optional[float], played: Optional[int], left_pct: Optional[float]) -> Tuple[Optional[float], int]:
    """(percentage, boards) of an event with the board left counted as one more board, at left_pct."""
    played = played or 0
    if left_pct is None:
        return pct, played
    if pct is None:  # no finished board to rate: only the one that was left
        return left_pct, 1
    return (pct * played + left_pct) / (played + 1), played + 1


def session_table(boards: pl.DataFrame) -> pl.DataFrame:
    """One row per entrant per event: boards played, score against the field, ranks. Boards, Pct, IMP and Score
    count the finished boards; Board_Left_Pct is set where the entrant did not finish the event (board_left_pct)."""
    sessions = boards.group_by("tournament_id", "Player_ID", maintain_order=True).agg(
        pl.col("Event").first(), pl.col("Event_Type").first(), pl.col("Scoring").first(),
        pl.col("Event_Time").first(), pl.col("Date").first(),
        pl.col("Boards_In_Event").first(),
        pl.col("Player_Name").first(), pl.col("Player_Type").first(),
        pl.col("Site_Rank").first(),
        pl.len().cast(pl.Int32).alias("Boards"),
        pl.col("Pct_NS").mean().alias("Pct"),
        pl.col("IMP_NS").mean().alias("IMP"),
        pl.col("Score_NS").sum().alias("Score"),
    )
    event = pl.col("tournament_id")
    return sessions.with_columns(
        pl.len().over(event).cast(pl.Int32).alias("Field_Size"),
        pl.col("Pct").rank(method="min", descending=True).over(event).cast(pl.Int32).alias("Pct_Rank"),
        pl.col("IMP").rank(method="min", descending=True).over(event).cast(pl.Int32).alias("IMP_Rank"),
    ).join(board_left_pct(boards), on=["tournament_id", "Player_ID"], how="left", validate="1:1").sort(
        "Event_Time", "tournament_id", "Pct_Rank", "Player_ID")


# Rating step: K falls with the entrant's rated events so far (src/brill-elo-study/PLAN.md, "Kdecay"; the user
# approved testing on 2026-12-16 and asked for this build). 32 for a first event, 16 after 15, 9 after 60, never under 4.
K_START = 32.0
K_FLOOR = 4.0
K_DECAY_EVENTS = 5.0


def k_for(events_before: int) -> float:
    """K for an entrant's next event, given how many rated events they have had."""
    return max(K_FLOOR, K_START / math.sqrt(1.0 + events_before / K_DECAY_EVENTS))


def _k(k_factor: Optional[float]) -> Callable[[int], float]:
    return k_for if k_factor is None else (lambda _n: k_factor)


# Luck in a rating. Each event's change is one draw of the luck of its deals; an error in the rating pulls the next
# expectation the same way, so every later event takes back K x _ELO_PULL of it (the slope of the Elo curve at an even
# score). Worked out and tested by simulation for the book's Appendix M (src/superhuman-paper/scripts/
# elo_interval_sim.py: within 3% of the true spread and 95% coverage from 10 to 500 events).
_ELO_PULL = math.log(10) / 400 * 0.25


def luck_variance(before: Optional[float], k: float, change: float) -> float:
    """Variance of a rating from the luck of the deals after one more event: the variance before it, shrunk by what
    that event takes back at step k, plus the square of the event's change. before is None ahead of the first."""
    return (before or 0.0) * (1.0 - k * _ELO_PULL) ** 2 + change * change


def rate_sessions(sessions: pl.DataFrame, k_factor: Optional[float] = None, board_left_lost: bool = False) -> pl.DataFrame:
    """Replay Elo over the events in time order.

    Each event moves a rating by K x (share of the boards played) x (score -
    expectation). The score is the entrant's mean board percentage; the
    expectation is the standard Elo curve of their rating against the mean
    rating of the other entrants. K is k_for(the entrant's rated events so
    far) unless k_factor fixes it.

    With board_left_lost, an event an entrant did not finish counts one board
    more: the first board without a result, at the worst result any table had
    on it (Board_Left_Pct). The later boards count in neither way, so they
    leave the rating where it was. Without it only the finished boards count,
    and leaving a bad board costs nothing.

    Elo_Luck_Var is the variance of Elo_After from the luck of the deals
    (luck_variance), null until the entrant's first rated event.
    """
    k = _k(k_factor)
    ratings: Dict[str, float] = {}
    variances: Dict[str, float] = {}
    luck: List[Optional[float]] = []
    games: Dict[str, int] = {}
    before: List[Optional[float]] = []
    after: List[Optional[float]] = []
    field: List[Optional[float]] = []
    for event in sessions.partition_by("tournament_id", maintain_order=True):
        ids = event["Player_ID"].to_list()
        pcts = event["Pct"].to_list()
        played = event["Boards"].to_list()
        if board_left_lost:
            counted = [_with_board_left(p, n, left) for p, n, left in zip(pcts, played, event["Board_Left_Pct"].to_list())]
            pcts, played = [c[0] for c in counted], [c[1] for c in counted]
        weights = [n / size for n, size in zip(played, event["Boards_In_Event"].to_list())]
        start = [ratings.get(player, DEFAULT_ELO) for player in ids]
        total = sum(start)
        for player, pct, weight, rating in zip(ids, pcts, weights, start):
            before.append(rating)
            if pct is None or len(ids) < 2:
                after.append(rating)
                field.append(None)
                luck.append(variances.get(player))
                continue
            others = (total - rating) / (len(ids) - 1)
            n = games.get(player, 0)
            ratings[player] = calculate_elo_from_percentage(rating, pct, others, k_factor=k(n) * weight)
            games[player] = n + 1
            variances[player] = luck_variance(variances.get(player), k(n), ratings[player] - rating)
            after.append(ratings[player])
            field.append(others)
            luck.append(variances[player])
    return sessions.with_columns(
        pl.Series("Elo_Before", before, dtype=pl.Float64),
        pl.Series("Elo_After", after, dtype=pl.Float64),
        pl.Series("Field_Elo", field, dtype=pl.Float64),
        pl.Series("Elo_Luck_Var", luck, dtype=pl.Float64),
    ).with_columns((pl.col("Elo_After") - pl.col("Elo_Before")).alias("Elo_Delta"))


def exclude_psych_boards(boards: pl.DataFrame, sessions: pl.DataFrame, k_factor: Optional[float] = None,
                         board_left_lost: bool = False) -> pl.DataFrame:
    """sessions with each entrant who made an off-system call (Is_OffSys, the "psych bids") re-rated without
    those boards; everyone else's rows are returned unchanged.

    Only the ratings change (Elo_Before, Elo_After, Elo_Delta, Elo_Luck_Var). Boards, Pct, IMP, Score and the
    ranks describe the event as played, so a percentage always belongs to the rank beside it. The re-rated entrant keeps the field it
    met in each event (Field_Elo of the replay over all boards), so the other entrants' ratings, robots included, do
    not move. An event whose boards were all flagged leaves the entrant's rating where it was; before the first
    rated event there is none (null), and the leaderboard leaves such an entrant out. With board_left_lost, the board
    an entrant left counts here as in rate_sessions.
    """
    flagged = boards.filter(pl.col("Is_OffSys"))["Player_ID"].unique()
    if flagged.is_empty():
        return sessions
    ids = flagged.implode()
    clean = boards.filter(pl.col("Player_ID").is_in(ids) & ~pl.col("Is_OffSys")).group_by(
        "tournament_id", "Player_ID").agg(
        pl.len().cast(pl.Int32).alias("_rated_boards"),
        pl.col("Pct_NS").mean().alias("_rated_pct"),
    )
    redo = (
        sessions.filter(pl.col("Player_ID").is_in(ids))
        .drop("Elo_Before", "Elo_After", "Elo_Delta", "Elo_Luck_Var")
        .join(clean, on=["tournament_id", "Player_ID"], how="left")
        .sort("Event_Time", "tournament_id")
    )
    k = _k(k_factor)
    ratings: Dict[str, float] = {}
    variances: Dict[str, float] = {}
    games: Dict[str, int] = {}
    before: List[Optional[float]] = []
    after: List[Optional[float]] = []
    luck: List[Optional[float]] = []
    for player, pct, played, in_event, field, left_pct in redo.select(
            "Player_ID", "_rated_pct", "_rated_boards", "Boards_In_Event", "Field_Elo", "Board_Left_Pct").iter_rows():
        if board_left_lost:
            pct, played = _with_board_left(pct, played, left_pct)
        rating = ratings.get(player, DEFAULT_ELO if played else None)
        before.append(rating)
        if pct is not None and field is not None:
            n = games.get(player, 0)
            start = rating
            rating = calculate_elo_from_percentage(start, pct, field, k_factor=k(n) * played / in_event)
            ratings[player] = rating
            variances[player] = luck_variance(variances.get(player), k(n), rating - start)
            games[player] = n + 1
        after.append(rating)
        luck.append(variances.get(player))
    redo = redo.with_columns(
        pl.Series("Elo_Before", before, dtype=pl.Float64),
        pl.Series("Elo_After", after, dtype=pl.Float64),
        pl.Series("Elo_Luck_Var", luck, dtype=pl.Float64),
    ).with_columns((pl.col("Elo_After") - pl.col("Elo_Before")).alias("Elo_Delta"))
    return pl.concat([sessions.filter(~pl.col("Player_ID").is_in(ids)), redo.select(sessions.columns)]).sort(
        "Event_Time", "tournament_id", "Pct_Rank", "Player_ID")


# ---------------------------------------------------------------------------
# Build and load
# ---------------------------------------------------------------------------

def read_metadata() -> Dict[str, Any]:
    if not METADATA_PATH.is_file():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def _write_atomic(frame: pl.DataFrame, path: pathlib.Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.write_parquet(temp)
    temp.replace(path)


def _fragment_is_current(path: pathlib.Path) -> bool:
    return pl.read_parquet_schema(path).get("Schema_Version") is not None and (
        pl.scan_parquet(path).select(pl.col("Schema_Version").first()).collect().item() == SCHEMA_VERSION
    )


def update_dataset(
    progress: Optional[Callable[[Iterable], Iterable]] = None,
    limit: Optional[int] = None,
    rebuild: bool = False,
    max_age_hours: Optional[float] = None,
) -> Dict[str, Any]:
    """Build the fragments of closed events that have none, then the two dataset files.

    Returns the metadata written beside them. One build runs at a time. With
    max_age_hours, a dataset checked against the site more recently than that
    is returned as it is. When the site has nothing new, only the metadata's
    checked_at moves, so built_at still says when the data last changed.
    """
    with _build_lock:
        if max_age_hours is not None and not rebuild and dataset_exists():
            age = dataset_age_hours()
            if age is not None and age < max_age_hours:
                return read_metadata()
        FRAGMENT_DIR.mkdir(parents=True, exist_ok=True)
        outdated = [
            path for path in FRAGMENT_DIR.glob("*.parquet")
            if rebuild or not _fragment_is_current(path)
        ]
        for path in outdated:
            path.unlink()
        closed = list_closed_tournaments()
        skipped = {} if rebuild else _skipped_ids()
        retried = skips_to_retry(closed, skipped, datetime.now(timezone.utc).date())
        skipped = {tid: why for tid, why in skipped.items() if tid not in retried}
        have = built_tournament_ids()
        wanted = [t for t in closed if t["id"] not in have and t["id"] not in skipped]
        if limit is not None:
            wanted = wanted[:limit]
        added = 0
        if wanted:
            rows, newly_skipped = fetch_board_rows(wanted, progress)
            skipped.update(newly_skipped)
            augmented = augment_boards(rows).with_columns(pl.lit(SCHEMA_VERSION, dtype=pl.Int32).alias("Schema_Version"))
            for fragment in augmented.partition_by("tournament_id", maintain_order=True):
                _write_atomic(fragment, FRAGMENT_DIR / f"{fragment['tournament_id'][0]}.parquet")
                added += 1

        checked_at = datetime.now(timezone.utc).isoformat()
        if not added and not outdated and dataset_exists():
            metadata = {**read_metadata(), "checked_at": checked_at, "closed_on_site": len(closed), "skipped": skipped}
            METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            return metadata

        fragments = sorted(FRAGMENT_DIR.glob("*.parquet"))
        if not fragments:
            raise RuntimeError("Brill returned no closed events with board results.")
        boards = pl.concat([pl.read_parquet(path) for path in fragments], how="vertical").sort(
            "Event_Time", "tournament_id", "Board", "Table", "Player_ID")
        sessions = rate_sessions(session_table(boards))
        _write_atomic(boards, BOARDS_PATH)
        _write_atomic(sessions, SESSIONS_PATH)
        metadata = {
            "built_at": checked_at,
            "checked_at": checked_at,
            "schema_version": SCHEMA_VERSION,
            "tournaments": len(fragments),
            "tournaments_added": added,
            "closed_on_site": len(closed),
            "board_rows": boards.height,
            "session_rows": sessions.height,
            "first_date": boards["Date"].min(),
            "last_date": boards["Date"].max(),
            "skipped": skipped,
        }
        METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata


def dataset_exists() -> bool:
    return BOARDS_PATH.is_file() and SESSIONS_PATH.is_file() and METADATA_PATH.is_file()


def without_retired_events(boards: pl.DataFrame) -> pl.DataFrame:
    """The board results without the events of RETIRED_EVENT_TYPES."""
    return boards.filter(~pl.col("Event_Type").is_in(RETIRED_EVENT_TYPES).fill_null(False))


def load_dataset() -> Dict[str, Any]:
    """{boards, sessions, metadata} as last built, without the retired events."""
    if not dataset_exists():
        raise FileNotFoundError(f"No Brill Elo dataset in {CACHE_DIR}. Run build_brill_elo_parquets.py.")
    boards = brill_deviations.add_deviation_flags(add_bidding_scores(without_retired_events(pl.read_parquet(BOARDS_PATH))))
    raw = pl.read_parquet(SHADOW_PATH) if SHADOW_PATH.is_file() else pl.DataFrame(schema=brill_shadows.RAW_SCHEMA)
    shadows = brill_shadows.shadow_boards(boards, raw)
    if not shadows.is_empty():
        shadows = brill_deviations.add_deviation_flags(shadows)
    return {
        "boards": boards,
        # Rated here rather than read from SESSIONS_PATH, so the ratings always follow this code's K.
        "sessions": rate_sessions(session_table(boards)),
        "metadata": {**read_metadata(), "tournaments": boards["tournament_id"].n_unique(),
                     "first_date": boards["Date"].min(), "last_date": boards["Date"].max()},
        "shadow_boards": shadows,
        "shadow_robots": brill_shadows.available(raw),
    }


def dataset_version(metadata: Optional[Dict[str, Any]] = None) -> str:
    """Cache key of what load_dataset reads: the build's built_at, and the shadow robots file's modification time
    (it is replaced by its own daily export, not by a rebuild)."""
    built_at = (metadata or read_metadata())["built_at"]
    shadow = SHADOW_PATH.stat().st_mtime_ns if SHADOW_PATH.is_file() else 0
    return f"{built_at}|{shadow}"


def dataset_age_hours() -> Optional[float]:
    """Hours since the dataset was last checked against the site."""
    checked_at = read_metadata().get("checked_at")
    if not checked_at:
        return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(checked_at)).total_seconds() / 3600


# ---------------------------------------------------------------------------
# Filters and the leaderboard
# ---------------------------------------------------------------------------

# Players with at least this many events (over all events) set the Elo scale.
SCALE_MIN_GAMES = 10
DATE_RANGE_OPTIONS = ("All time", "Last 7 days", "Last 30 days", "Last 90 days")
PLAYER_TYPE_OPTIONS = ("All", "Humans", "Robots")
ALL_EVENTS = "All Events"

# Ranking name -> (rank column, columns that lead the table after the identity columns).
RANKINGS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Elo": ("Elo_Rank", ()),
    "Declarer": ("Declarer_Rank", (
        "Declarer_Rank", "Declarer_vs_Field", "Declarer_vs_Field_HW", "DD_Tricks_Diff_Avg", "DD_Tricks_Declared",
        "Declarer_Pct")),
    "Defender": ("Defender_Rank", (
        "Defender_Rank", "Defense_vs_Field", "Defense_vs_Field_HW", "Defense_Tricks_Diff_Avg", "Boards_Defended",
        "Defender_Pct")),
    "Bidding": ("Bidding_Rank", ("Bidding_Rank", "Bid_IMP_Avg", "Bid_IMP_HW", "Bid_Pct", "Field_Contract_Rate_Pct")),
    "Opening Lead": ("Leader_Rank", (
        "Leader_Rank", "Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW", "Lead_Cost_Avg", "Lead_Best_Pct", "Leads_Scored")),
    "Par": ("Par_Rank", (
        "Par_Rank", "Par_Rate_vs_Field", "Par_Rate_vs_Field_HW", "Par_Contract_Rate_Pct", "Par_Suit_Rate_Pct",
        "Sacrifice_Rate_Pct", "Par_Score_Rate_Pct", "Par_Diff_Avg")),
    "Off-system calls": ("OffSys_Rank", (
        "OffSys_Rank", "OffSys_Per_100", "OffSys_Boards", "Boards_Bid", "OffSys_Pct", "OffSys_Pct_Effect",
        "OffSys_Pct_Effect_HW", "OffSys_IMP_Effect", "OffSys_IMP_Effect_HW", "OffSys_Bid_IMP_Effect",
        "OffSys_Bid_IMP_Effect_HW", "OffSys_Par_IMP_Effect", "OffSys_Par_IMP_Effect_HW")),
}
OFFSYS_COLUMNS = (
    "OffSys_Rank", "OffSys_Per_100", "OffSys_Boards", "Boards_Bid", "OffSys_Pct",
    "OffSys_Pct_Effect", "OffSys_Pct_Effect_HW", "OffSys_IMP_Effect", "OffSys_IMP_Effect_HW",
    "OffSys_Bid_IMP_Effect", "OffSys_Bid_IMP_Effect_HW", "OffSys_Par_IMP_Effect", "OffSys_Par_IMP_Effect_HW",
)
# ACBL-equivalent Elo (estimate). Morty AI, a Brill entrant, was measured on ACBL deals (2026-12-06 pilot of
# 20 ACBL players): its bidding with average human card play scores like an ACBL player rated 1547 (95% range
# 1530 to 1563); with its own declarer play credited, 1555. These are ratings as ACBL's files hold them; the
# columns give what the ACBL page shows for such a rating (acbl_shown). Both Elo systems use the logistic 400 curve on board
# matchpoint fractions; an ACBL player's rating counts half in a partnership, a Brill entrant's whole (its robot
# partner is the same for everyone), so equal expected matchpoints give
#   ACBL difference = 2 x Brill raw difference = 2 x (Brill SD / 400) x Brill displayed difference.
ACBL_ANCHOR_PLAYER_ID = "R:MortyAI"
ACBL_ANCHOR_ELO = 1547.0
ACBL_ANCHOR_LO = 1530.0
ACBL_ANCHOR_HI = 1563.0
ACBL_ANCHOR_ELO_DECLARER_CREDIT = 1555.0
# ACBL players with 100+ rated sessions, latest joint club + tournament rating (39,634 players, 2026-12-05).
ACBL_ELO_TOP_1PCT = 1621.0
ACBL_ELO_TOP_01PCT = 1654.0
ACBL_ELO_MEDIAN = 1524.0
ACBL_EQUIVALENT_COLUMNS = ("ACBL_Elo_Est", "ACBL_Elo_Lo", "ACBL_Elo_Hi")


def acbl_shown(rating):
    """The number the ACBL page's list of club players shows for a rating (a number or a Polars expression)."""
    mean, sd = display_scale("club", "player")
    return CHESS_DISPLAY_MEAN + CHESS_DISPLAY_SD * (rating - mean) / sd


def acbl_equivalent(table: pl.DataFrame, sessions: pl.DataFrame) -> pl.DataFrame:
    """ACBL_Elo_Est and its 95% range (the anchor's range; the entrant's own rating noise is not included) for
    every row, from Elo_Raw against the anchor's latest raw rating in the same replayed sessions. Null when the
    anchor has no event in the view."""
    anchor = (sessions.filter(pl.col("Player_ID") == ACBL_ANCHOR_PLAYER_ID)
              .sort("Event_Time", "tournament_id")["Elo_After"])
    if anchor.is_empty() or anchor[-1] is None:
        return table.with_columns(*[pl.lit(None, dtype=pl.Int32).alias(c) for c in ACBL_EQUIVALENT_COLUMNS])
    delta = 2.0 * (pl.col("Elo_Raw").cast(pl.Float64) - float(anchor[-1]))
    return table.with_columns(
        *(acbl_shown(anchor_rating + delta).clip(0, 3500).round(0).cast(pl.Int32).alias(column)  # the page's own limits
          for anchor_rating, column in zip((ACBL_ANCHOR_ELO, ACBL_ANCHOR_LO, ACBL_ANCHOR_HI), ACBL_EQUIVALENT_COLUMNS)),
    )


LEADERBOARD_COLUMNS = (
    "Elo_Rank", "Player_Name", "Type", "Elo", "Elo_HW", "Title", "ACBL_Elo_Est", "ACBL_Elo_Lo", "ACBL_Elo_Hi",
    "Games", "Events_Left", "Boards", "Avg_Pct", "Avg_IMP", "Wins",
    "Declarer_Rank", "Declarer_vs_Field", "Declarer_vs_Field_HW", "DD_Tricks_Diff_Avg", "DD_Tricks_Declared", "Declarer_Pct",
    "Defender_Rank", "Defense_vs_Field", "Defense_vs_Field_HW", "Defense_Tricks_Diff_Avg", "Boards_Defended", "Defender_Pct",
    "Leader_Rank", "Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW", "Lead_Cost_Avg", "Lead_Best_Pct", "Leads_Scored",
    "Bidding_Rank", "Bid_IMP_Avg", "Bid_IMP_HW", "Bid_Pct", "Field_Contract_Rate_Pct",
    "Par_Rank", "Par_Rate_vs_Field", "Par_Rate_vs_Field_HW", "Par_Contract_Rate_Pct", "Par_Suit_Rate_Pct", "Sacrifice_Rate_Pct",
    "Par_Score_Rate_Pct", "Par_Diff_Avg",
    *OFFSYS_COLUMNS,
    "Last_Played", "Elo_Raw", "Player_ID",
)
METRIC_DEFINITIONS = {
    "Elo": "Rating replayed over the selected events alone, as it stood after the player's latest "
           "event in the date range, on a fixed chess-style scale: 1500 and 400 are the mean and "
           "standard deviation of the all-event ratings of the players with 10 or more events.",
    "Elo_HW": "95% range of Elo (plus or minus) from the luck of the deals. Entrants whose ranges overlap are not "
              "reliably apart. It covers luck only: a new entrant's rating is also still on its way from the starting "
              "value, and with fewer than 10 events the range itself is rough.",
    "Avg_Pct": "Mean board matchpoint percentage against the other tables, IMP events included.",
    "Events_Left": "Events, of those in Games, that the entrant did not finish. Events left before the first finished "
                   "board are not in this data.",
    "ACBL_Elo_Est": "Estimated ACBL player Elo: the same result as the ACBL Elo page's list of club players would "
                    "show it, anchored on Morty AI, a robot also measured against ACBL players (about "
                    f"{acbl_shown(ACBL_ANCHOR_ELO):.0f} there). ACBL_Elo_Lo / ACBL_Elo_Hi are the 95% range of that "
                    f"anchor. For orientation: the median on that list is about {acbl_shown(ACBL_ELO_MEDIAN):.0f}, the "
                    f"top 1% start near {acbl_shown(ACBL_ELO_TOP_1PCT):.0f} and the top 0.1% near "
                    f"{acbl_shown(ACBL_ELO_TOP_01PCT):.0f}. An estimate: see the FAQ.",
    "Avg_IMP": "Mean cross-IMPs per board against the other tables.",
    "Wins": "Events where the site ranked the player first.",
    "DD_Tricks_Diff_Avg": "Declarer play: mean of tricks taken minus double-dummy tricks on boards "
                          "the player's side declared (the entrant plays North's contracts too). Higher is better.",
    "Declarer_Pct": "Mean board percentage on boards the player's side declared.",
    "Declarer_vs_Field": "The Declarer ranking: on each board the player's side declared, tricks taken minus "
                         "double dummy, less the same figure averaged over the other tables that declared "
                         "the board; then the mean. 0 is the field's level on the same boards, higher is "
                         "better. It removes how easy or hard the player's boards were.",
    "Declarer_vs_Field_HW": "95% range of Declarer_vs_Field (plus or minus). Two players whose figures differ "
                            "by less than about the larger range are not reliably apart.",
    "Defense_vs_Field": "The Defender ranking: Defense_Tricks_Diff on each board East or West declared, less "
                        "the same figure averaged over the other tables that defended the board; then the "
                        "mean. 0 is the field's level, higher is better.",
    "Defense_vs_Field_HW": "95% range of Defense_vs_Field (plus or minus).",
    "Lead_Cost_vs_Field": "The Opening Lead ranking: tricks the lead gave up against the best double-dummy "
                          "lead, less the same figure averaged over the other tables that led on the board; "
                          "then the mean. 0 is the field's level, lower is better.",
    "Lead_Cost_vs_Field_HW": "95% range of Lead_Cost_vs_Field (plus or minus).",
    "Par_Rate_vs_Field": "The Par ranking: percentage points by which the player reached a contract scoring "
                         "at least par more often than the other tables on the same boards. 0 is the "
                         "field's level, higher is better.",
    "Par_Rate_vs_Field_HW": "95% range of Par_Rate_vs_Field (plus or minus).",
    "Bid_IMP_HW": "95% range of Bid_IMP_Avg (plus or minus). Two players whose figures differ by less than "
                  "about the larger range are not reliably apart.",
    "Defense_Tricks_Diff_Avg": "Defense: mean of double-dummy tricks minus the tricks declarer took, "
                               "on boards East or West declared. Higher is better. The partner is a robot.",
    "Defender_Pct": "Mean board percentage on boards East or West declared.",
    "Lead_Cost_Avg": "Opening lead: mean tricks given up against the best double-dummy lead, on "
                     "boards East declared (the entrant leads). 0 is best, lower is better.",
    "Lead_Best_Pct": "Share of opening leads that were a best double-dummy lead.",
    "Bid_IMP_Avg": "Bidding: the final contract is scored double dummy (its double included) and compared "
                   "with every other table's contract on the board, also played double dummy, as mean "
                   "cross-IMPs. Play and defense drop out; the partner and opponents are robots. Higher is better.",
    "Bid_Pct": "Bidding: the same double-dummy contract scores as a matchpoint percentage against the other tables.",
    "Field_Contract_Rate_Pct": "Share of boards where the table reached the board's most common contract "
                               "(level, strain and declaring side).",
    "Par_Contract_Rate_Pct": "Share of boards where the final contract, played double dummy, scores at least par for the player.",
    "Par_Suit_Rate_Pct": "Share of the player's side's contracts that are in a par strain.",
    "Sacrifice_Rate_Pct": "Of the contracts declared when par was a sacrifice for the player's side, "
                          "the share that are the par sacrifice.",
    "Par_Score_Rate_Pct": "Share of boards where the actual score was at least par.",
    "Par_Diff_Avg": "Mean of actual score minus par score.",
    "OffSys_Per_100": "Off-system calls: boards with at least one call by the entrant far outside the Brill "
                      "daily's system (GIB-BBO 2/1, the robots' card), per 100 boards the entrant bid. Only clear "
                      "cases are flagged, for example a 1NT opening with 13 HCP or 19+, a strong 2C opening on a "
                      "weak hand, a weak two with 13+ HCP; the rules are listed in the FAQ. Boards of the Declare "
                      "only and Defend only series are left out (the robots bid there). Ranked most frequent first; lower is closer to the card.",
    "OffSys_Boards": "Boards with an off-system call.",
    "Boards_Bid": "Boards where the entrant did the bidding (all but the Declare only and Defend only series).",
    "OffSys_Pct": "Mean board matchpoint percentage against the field on the boards with an off-system call.",
    "OffSys_Pct_Effect": "Score effect: OffSys_Pct minus the entrant's mean percentage on the boards they bid "
                         "without an off-system call. Negative means the deviations lost.",
    "OffSys_Pct_Effect_HW": "95% range of OffSys_Pct_Effect (plus or minus). With a few flagged boards it is wide.",
    "OffSys_IMP_Effect": "The same effect in cross-IMPs per board against the field.",
    "OffSys_IMP_Effect_HW": "95% range of OffSys_IMP_Effect (plus or minus).",
    "OffSys_Bid_IMP_Effect": "The same effect in Bid_IMP_NS (the final contract scored double dummy against the "
                             "other tables' contracts), so card play drops out.",
    "OffSys_Bid_IMP_Effect_HW": "95% range of OffSys_Bid_IMP_Effect (plus or minus).",
    "OffSys_Par_IMP_Effect": "The same effect in IMPs of the actual score against the double-dummy par score.",
    "OffSys_Par_IMP_Effect_HW": "95% range of OffSys_Par_IMP_Effect (plus or minus).",
}


def date_range_start(choice: str, today: Optional[date] = None) -> Optional[str]:
    if choice == "All time":
        return None
    days = int(re.search(r"\d+", choice).group())
    return ((today or datetime.now(timezone.utc).date()) - timedelta(days=days)).isoformat()


def filter_frame(
    frame: pl.DataFrame,
    event_type_choice: str = ALL_EVENTS,
    scoring: str = "All",
    date_from: Optional[str] = None,
) -> pl.DataFrame:
    """Boards or sessions of the selected events."""
    if event_type_choice != ALL_EVENTS:
        frame = frame.filter(pl.col("Event_Type") == event_type_choice)
    if scoring != "All":
        frame = frame.filter(pl.col("Scoring") == scoring)
    if date_from:
        frame = frame.filter(pl.col("Date") >= date_from)
    return frame


def rated_selection(
    boards: pl.DataFrame,
    event_type_choice: str = ALL_EVENTS,
    scoring: str = "All",
    exclude_psych: bool = False,
    shadow_boards: Optional[pl.DataFrame] = None,
    shadows: Sequence[str] = (),
    board_left_lost: bool = False,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """(boards, sessions) of one event series and scoring, with Elo replayed
    over those events alone.

    An MP-only or IMP-only rating is its own rating: it never sees the other
    events. Filtering the all-event sessions instead would show the all-event
    rating as it stood after the player's last selected event. With
    exclude_psych, entrants with off-system calls are re-rated without those
    boards (exclude_psych_boards); the boards returned are all of them, so the
    skill columns still count every board. With board_left_lost, the board an
    entrant left counts in the ratings as the worst result any table had on it
    (rate_sessions); the other columns count the finished boards.

    shadows (Player_IDs of shadow_boards, brill_shadows.py) adds those replayed robots: scored against the real
    field, rated against the real entrants' all-board ratings, as-if ranks. The real rows are the same with or
    without them. With exclude_psych a shadow's own off-system boards leave its rating too, and like an entrant's
    row its percentage and ranks count every board.
    """
    selected = filter_frame(boards, event_type_choice, scoring)
    sessions = rate_sessions(session_table(selected), board_left_lost=board_left_lost)
    picked = pl.DataFrame()
    if shadows and shadow_boards is not None and not shadow_boards.is_empty():
        picked = filter_frame(shadow_boards.filter(pl.col("Player_ID").is_in(list(shadows))), event_type_choice, scoring)
    if not picked.is_empty():
        shadow_sessions = brill_shadows.shadow_sessions(picked, sessions)
        if exclude_psych:
            shadow_sessions = exclude_psych_boards(picked, shadow_sessions)
    if exclude_psych:
        sessions = exclude_psych_boards(selected, sessions, board_left_lost=board_left_lost)
    if picked.is_empty():
        return selected, sessions
    return (pl.concat([selected, picked], how="diagonal_relaxed"),
            pl.concat([sessions, shadow_sessions], how="diagonal_relaxed").sort(
                "Event_Time", "tournament_id", "Pct_Rank", "Player_ID"))


# The display scale, frozen so a player who doesn't play doesn't move (src/brill-elo-study): elo_scale of the
# all-event replay with k_for, on the prod data of 2026-12-16 (events to 2026-12-15, 455 events). Recomputed it
# moved every displayed Elo each day (SD 25.9 -> 24.2 on 2026-12-16). Recheck it quarterly (next 2027-03-16), and
# change it only if the spread has drifted (every displayed number moves when it does):
# python -c "import elo_brill as e; print(e.elo_scale(e.load_dataset()['sessions']))"
DISPLAY_SCALE: Tuple[float, float] = (1200.78, 21.67)
DISPLAY_SCALE_FROZEN_ON = "2026-12-16"


def elo_scale(sessions: pl.DataFrame, min_games: int = SCALE_MIN_GAMES) -> Tuple[float, float]:
    """(mean, standard deviation) of the latest ratings of the players with at
    least min_games events in sessions.

    The page and the API show every view on DISPLAY_SCALE, this figure frozen
    on DISPLAY_SCALE_FROZEN_ON, so a displayed Elo means the same whichever
    filters and Minimum Games are chosen and does not move for a player who
    doesn't play. Use this to review the frozen figure.
    """
    latest = (
        sessions.sort("Event_Time", "tournament_id").group_by("Player_ID")
        .agg(pl.len().alias("Games"), pl.col("Elo_After").last())
        .filter(pl.col("Games") >= min_games)["Elo_After"]
    )
    if latest.len() < 2:
        raise ValueError(f"Fewer than two players have {min_games} or more events; no Elo scale.")
    return float(latest.mean()), float(latest.std(ddof=0))


def _rank(column: str, alias: str, descending: bool = True) -> pl.Expr:
    return (
        pl.when(pl.col(column).is_not_null())
        .then(pl.col(column).rank(method="min", descending=descending))
        .otherwise(None)
        .cast(pl.Int32)
        .alias(alias)
    )


def _pct(expr: pl.Expr) -> pl.Expr:
    return (expr.cast(pl.Float64).mean() * 100).round(1)


def _half_width(expr: pl.Expr, digits: int) -> pl.Expr:
    """95% half-width of a mean: 1.96 standard errors; null below two values."""
    values = expr.drop_nulls().cast(pl.Float64)
    return pl.when(values.count() > 1).then(1.96 * values.std() / values.count().sqrt()).otherwise(None).round(digits)


# (value, the rows it applies to) for each figure compared with the other tables on the same board.
_FIELD_RESIDUALS = {
    "Declarer_Resid": (pl.col("DD_Tricks_Diff").cast(pl.Float64), pl.col("Declarer_Direction").is_in(list(ENTRANT_DECLARES))),
    "Defense_Resid": (-pl.col("DD_Tricks_Diff").cast(pl.Float64), pl.col("Declarer_Direction").is_in(["E", "W"])),
    "Lead_Cost_Resid": (pl.col("DD_Lead_Cost").cast(pl.Float64), pl.col("Declarer_Direction") == ENTRANT_LEADS_AGAINST),
    "Par_Rate_Resid": (pl.col("Is_Par_Contract").cast(pl.Float64) * 100, pl.lit(True)),
}


def add_field_residuals(boards: pl.DataFrame) -> pl.DataFrame:
    """Each table's figure minus the mean of the OTHER tables' same figure on the
    same board (only tables where it applies: those that declared, defended or
    led). Null where it does not apply or no other table qualifies.

    Shadow robots (Player_ID "S:...") are not tables of the board: they are left out of the real rows' field, and
    their own residuals, computed against all the real tables by brill_shadows.shadow_boards, are kept.

    Players who joined at different times play different boards; comparing
    with the field on each board removes how hard the boards were, so a player
    with harder deals is not ranked down for them.
    """
    board = ["tournament_id", "Board"]
    shadow = brill_shadows.shadow_flag()
    out = boards
    for name, (value, applies) in _FIELD_RESIDUALS.items():
        own = pl.when(applies & ~shadow).then(value).otherwise(None)
        total = own.sum().over(board)
        count = own.count().over(board)
        others_mean = (total - own) / (count - 1)
        real_resid = pl.when(own.is_not_null() & (count > 1)).then(own - others_mean).otherwise(None)
        if name in out.columns:  # shadow rows carry theirs
            real_resid = pl.when(shadow).then(pl.col(name)).otherwise(real_resid)
        out = out.with_columns(real_resid.alias(name))
    return out


def leaderboard(
    boards: pl.DataFrame,
    sessions: pl.DataFrame,
    scale: Tuple[float, float],
    min_games: int = 1,
) -> pl.DataFrame:
    """One row per player over the given (already selected) boards and sessions.

    scale is the (mean, standard deviation) of raw ratings that maps to 1500
    and 400 on the displayed Elo (see elo_scale). Players with fewer than
    min_games events are left out before anything is ranked, so every rank is
    among the listed players; the Elo does not depend on who is listed. Shadow
    robots take no place: each rank is among the real players, and a shadow's
    is the rank it would have had among them.
    """
    if sessions.is_empty():
        return pl.DataFrame(schema={column: pl.String for column in LEADERBOARD_COLUMNS})
    declares = pl.col("Declarer_Direction").is_in(list(ENTRANT_DECLARES))
    defends = pl.col("Declarer_Direction").is_in(["E", "W"])
    leads = pl.col("Declarer_Direction") == ENTRANT_LEADS_AGAINST

    played = sessions.sort("Event_Time", "tournament_id").group_by("Player_ID").agg(
        pl.col("Player_Name").last(),
        pl.col("Player_Type").last().alias("Type"),
        pl.len().cast(pl.Int32).alias("Games"),
        (pl.col("Boards") < pl.col("Boards_In_Event")).sum().cast(pl.Int32).alias("Events_Left"),
        pl.col("Boards").sum().cast(pl.Int32),
        (pl.col("Site_Rank") == 1).sum().cast(pl.Int32).alias("Wins"),
        pl.col("Date").last().alias("Last_Played"),
        pl.col("Elo_After").last().alias("Elo_Raw"),
        pl.col("Elo_Luck_Var").last(),
    ).filter((pl.col("Games") >= min_games) & pl.col("Elo_Raw").is_not_null())
    if played.is_empty():
        return pl.DataFrame(schema={column: pl.String for column in LEADERBOARD_COLUMNS})

    quality = add_field_residuals(boards).group_by("Player_ID").agg(
        pl.col("Declarer_Resid").mean().round(3).alias("Declarer_vs_Field"),
        _half_width(pl.col("Declarer_Resid"), 3).alias("Declarer_vs_Field_HW"),
        pl.col("Defense_Resid").mean().round(3).alias("Defense_vs_Field"),
        _half_width(pl.col("Defense_Resid"), 3).alias("Defense_vs_Field_HW"),
        pl.col("Lead_Cost_Resid").mean().round(3).alias("Lead_Cost_vs_Field"),
        _half_width(pl.col("Lead_Cost_Resid"), 3).alias("Lead_Cost_vs_Field_HW"),
        pl.col("Par_Rate_Resid").mean().round(1).alias("Par_Rate_vs_Field"),
        _half_width(pl.col("Par_Rate_Resid"), 1).alias("Par_Rate_vs_Field_HW"),
        _half_width(pl.col("Bid_IMP_NS"), 3).alias("Bid_IMP_HW"),
        pl.col("Pct_NS").mean().round(2).alias("Avg_Pct"),
        pl.col("IMP_NS").mean().round(2).alias("Avg_IMP"),
        pl.col("DD_Tricks_Diff").filter(declares).cast(pl.Float64).mean().round(3).alias("DD_Tricks_Diff_Avg"),
        pl.col("DD_Tricks_Diff").filter(declares).count().cast(pl.Int32).alias("DD_Tricks_Declared"),
        pl.col("Pct_NS").filter(declares).mean().round(2).alias("Declarer_Pct"),
        (-pl.col("DD_Tricks_Diff").filter(defends).cast(pl.Float64)).mean().round(3).alias("Defense_Tricks_Diff_Avg"),
        pl.col("DD_Tricks_Diff").filter(defends).count().cast(pl.Int32).alias("Boards_Defended"),
        pl.col("Pct_NS").filter(defends).mean().round(2).alias("Defender_Pct"),
        pl.col("DD_Lead_Cost").filter(leads).cast(pl.Float64).mean().round(3).alias("Lead_Cost_Avg"),
        _pct(pl.col("Lead_Is_DD_Best").filter(leads)).alias("Lead_Best_Pct"),
        pl.col("DD_Lead_Cost").filter(leads).count().cast(pl.Int32).alias("Leads_Scored"),
        pl.col("Bid_IMP_NS").mean().round(3).alias("Bid_IMP_Avg"),
        pl.col("Bid_Pct_NS").mean().round(2).alias("Bid_Pct"),
        _pct(pl.col("Is_Field_Contract")).alias("Field_Contract_Rate_Pct"),
        _pct(pl.col("Is_Par_Contract")).alias("Par_Contract_Rate_Pct"),
        _pct(pl.col("Is_Par_Suit").filter(declares)).alias("Par_Suit_Rate_Pct"),
        _pct(pl.col("Is_Sacrifice").filter(declares & pl.col("Sacrifice_Opportunity"))).alias("Sacrifice_Rate_Pct"),
        _pct(pl.col("Is_Par_Score")).alias("Par_Score_Rate_Pct"),
        pl.col("Par_Diff_NS").cast(pl.Float64).mean().round(1).alias("Par_Diff_Avg"),
        *brill_deviations.summary_aggregations(),
    )
    table = played.join(quality, on="Player_ID", how="left")

    mean, sd = scale
    table = table.with_columns(
        pl.col("Elo_Raw").map_elements(lambda r: int(round(zscore_to_chess(r, mean, sd))), return_dtype=pl.Int32).alias("Elo"),
        # On the displayed scale, like Elo itself. Empty rather than 0 when a single event went exactly as expected:
        # that says nothing about luck. A scale without spread has no range either.
        (1.96 * pl.col("Elo_Luck_Var").sqrt() * (CHESS_DISPLAY_SD / sd if sd > 0 else None))
        .round(0).cast(pl.Int32).replace(0, None).alias("Elo_HW"),
    ).with_columns(
        pl.col("Elo").map_elements(get_elo_title, return_dtype=pl.String).alias("Title"),
    )
    for alias in LEADERBOARD_RANKS:
        column, descending = RANK_VALUES[alias]
        table = brill_shadows.rank_among_real(table, column, alias, descending)
    table = table.with_columns(pl.col("Elo_Raw").round(1))
    table = acbl_equivalent(table, sessions)
    return sort_by_rank(table.select(LEADERBOARD_COLUMNS), "Elo_Rank")


# The value behind each rank column: (column, higher is better). Ranks are among the real entrants; a replay robot's
# rank is the place it would have had ("as if").
RANK_VALUES: Dict[str, Tuple[str, bool]] = {
    "Elo_Rank": ("Elo_Raw", True),
    "Declarer_Rank": ("Declarer_vs_Field", True),
    "Defender_Rank": ("Defense_vs_Field", True),
    "Leader_Rank": ("Lead_Cost_vs_Field", False),
    "Bidding_Rank": ("Bid_IMP_Avg", True),
    "Par_Rank": ("Par_Rate_vs_Field", True),
    "OffSys_Rank": ("OffSys_Per_100", True),  # most off-system calls first (user, 2026-12-15)
    "Pct_Rank": ("Pct", True),
    "IMP_Rank": ("IMP", True),
    "Site_Rank": ("Pct", True),
}
LEADERBOARD_RANKS = ("Elo_Rank", "Declarer_Rank", "Defender_Rank", "Leader_Rank", "Bidding_Rank", "Par_Rank",
                     "OffSys_Rank")


def rank_sort_key(column: str) -> pl.Expr:
    """Where a row sits when sorted by a rank column: a replay robot's as-if rank r means it beat the real entrant
    ranked r, so it goes just above that entrant (r - 0.5). Real rows keep their rank."""
    shadow = pl.col("Type") == brill_shadows.SHADOW_TYPE
    return pl.col(column).cast(pl.Float64) - pl.when(shadow).then(0.5).otherwise(0.0)


def sort_by_rank(table: pl.DataFrame, column: str) -> pl.DataFrame:
    """table in the order of one rank column with the replay robots interleaved at their own places (user,
    2026-12-16: replay rows shown as #1 were not in Elo order); ties broken by the ranked value, then Elo, name."""
    value, higher = RANK_VALUES.get(column, (None, True))
    by: List[pl.Expr] = [rank_sort_key(column)]
    descending = [False]
    if value and value in table.columns:
        by.append(pl.col(value))
        descending.append(higher)
    if column != "Elo_Rank" and "Elo_Rank" in table.columns:
        by.append(rank_sort_key("Elo_Rank"))
        descending.append(False)
    by.append(pl.col("Player_Name"))
    descending.append(False)
    return table.sort(by, descending=descending, nulls_last=True)


# An entrant who did not finish this percentage of their events, or more, is marked on the page (user, 2027-01-01).
LEFT_OFTEN_PCT = 10


def left_often() -> pl.Expr:
    """True for a leaderboard row whose entrant left LEFT_OFTEN_PCT percent or more of the events in Games."""
    return (100 * pl.col("Events_Left") >= LEFT_OFTEN_PCT * pl.col("Games")).fill_null(False)


def order_for_ranking(table: pl.DataFrame, ranking: str) -> pl.DataFrame:
    """The leaderboard sorted for one ranking, its own columns moved up front. A skill ranking counts finished
    boards only, so Events_Left stands beside the name there (user, 2027-01-01)."""
    rank_column, lead_columns = RANKINGS[ranking]
    identity = ["Player_Name", "Type"]
    if ranking != "Elo" and "Events_Left" in table.columns:
        identity.append("Events_Left")
    front = [rank_column, *identity, *[c for c in lead_columns if c != rank_column]]
    rest = [c for c in table.columns if c not in front]
    return sort_by_rank(table.select(*front, *rest), rank_column)


def filter_players(table: pl.DataFrame, player_type: str = "All", name: str = "") -> pl.DataFrame:
    """Display filters. Ranks and Elo stay as computed over all listed players."""
    if player_type == "Humans":
        table = table.filter(pl.col("Type") == HUMAN)
    elif player_type == "Robots":
        table = table.filter(pl.col("Type").is_in([ROBOT, brill_shadows.SHADOW_TYPE]))
    needle = (name or "").strip().casefold()
    if needle:
        table = table.filter(pl.col("Player_Name").str.to_lowercase().str.contains(needle.lower(), literal=True))
    return table


def player_sessions(sessions: pl.DataFrame, player_id: str) -> pl.DataFrame:
    """One player's events, newest first."""
    return (
        sessions.filter(pl.col("Player_ID") == player_id)
        .sort("Event_Time", "tournament_id", descending=True)
        .select(
            "Date", "Event", "Scoring", "Boards", "Boards_In_Event",
            pl.col("Pct").round(2), pl.col("IMP").round(2),
            "Site_Rank", "Pct_Rank", "Field_Size",
            pl.col("Field_Elo").round(1),
            pl.col("Elo_Before").round(1), pl.col("Elo_After").round(1), pl.col("Elo_Delta").round(1),
            pl.when(~brill_shadows.shadow_flag()).then(pl.format(
                "{}/?tournament={}&entrant={}", pl.lit(POSTMORTEM_URL), pl.col("tournament_id"),
                pl.col("Player_Name").map_elements(urllib.parse.quote, return_dtype=pl.String),
            )).alias("Postmortem_URL"),
            pl.col("tournament_id").alias("_tournament_id"),
        )
    )


def event_standings(sessions: pl.DataFrame, tournament_id: str) -> pl.DataFrame:
    """Every entrant of one event, best percentage first. Shadow robots, when selected, show with the ranks they
    would have had (Type "Robot (replay)")."""
    return sort_by_rank(
        sessions.filter(pl.col("tournament_id") == tournament_id)
        .select(
            "Pct_Rank", "Site_Rank", "Player_Name", pl.col("Player_Type").alias("Type"), "Boards",
            pl.col("Pct").round(2), pl.col("IMP").round(2), "Score",
            pl.col("Elo_Before").round(1), pl.col("Elo_After").round(1), pl.col("Elo_Delta").round(1),
        ),
        "Pct_Rank",
    )


def player_event_boards(boards: pl.DataFrame, tournament_id: str, player_id: str) -> pl.DataFrame:
    """One player's boards of one event."""
    return (
        boards.filter((pl.col("tournament_id") == tournament_id) & (pl.col("Player_ID") == player_id))
        .sort("Board")
        .select(
            "Board", "Dealer", "Vul", "Contract", pl.col("Declarer_Direction").alias("Declarer"),
            "Tricks", "DD_Tricks", "DD_Tricks_Diff", "Lead", "DD_Lead_Cost",
            "Score_NS", "ParScore_NS", "ParContracts",
            pl.col("Pct_NS").round(1), pl.col("IMP_NS").round(2),
            "Bid_Score_NS", pl.col("Bid_IMP_NS").round(2), "Is_Field_Contract", "Auction",
            pl.col("OffSys_Rules").alias("Off_System"), "PBN",
        )
    )


def player_offsys_boards(boards: pl.DataFrame, player_id: str) -> pl.DataFrame:
    """One player's boards with an off-system call, newest first, with a postmortem link."""
    return brill_deviations.flagged_boards(boards, player_id).with_columns(
        pl.format(
            "{}/?tournament={}&entrant={}", pl.lit(POSTMORTEM_URL), pl.col("tournament_id"),
            pl.col("Player_Name").map_elements(urllib.parse.quote, return_dtype=pl.String),
        ).alias("Postmortem_URL"),
    ).drop("Player_Name", "Player_ID", "tournament_id")
