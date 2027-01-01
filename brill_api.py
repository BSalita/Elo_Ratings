"""Read-only REST routes for Brill Elo (https://brill-elo.7nt.info), mounted on the FFBridge Elo API.

The Brill Elo Streamlit app (streamlit_app_brill_elo_ratings.py) builds and refreshes the dataset hourly
(elo_brill.update_dataset); these routes only read what it wrote in BRILL_ELO_CACHE_DIR, and load it
again when its built_at changes. Every view is computed by elo_brill as the page computes it: an event
series and a scoring replay Elo over those events alone (rated_selection), the date window then keeps
the events in it, and Elo is shown on the frozen display scale (elo_brill.DISPLAY_SCALE).

Routes (prefix /brill):
  GET  /dataset-info     when the data was built, how many events and boards, the event series
  GET  /schema           columns of the SQL tables and the metric definitions
  GET  /leaderboard      one ranking (Elo, Declarer, Defender, Bidding, Opening Lead, Par, Off-system calls)
  GET  /player           one entrant: leaderboard row and event history
  GET  /event            one event's standings, and one entrant's boards in it
  GET  /offsys-boards    boards with an off-system call (one entrant's, or the field's)
  POST /sql              DuckDB SELECT over the selection's boards, sessions and leaderboard

shadow_robots (leaderboard, player, event, offsys-boards, sql): replay robots to show beside the entrants
(brill_shadows.py), comma-separated: MortyAI, MortyAINovel (or "all"). They are scored against the real field and
rated against the real entrants' ratings; every real row is the same with or without them, and their ranks are
the places they would have had. None by default, as on the page.

board_left_lost (leaderboard, player, event, sql; true by default, as on the page): in an event the entrant did not
finish, the first board without a result counts in the Elo rating as the worst result any table had on it.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import polars as pl
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

import brill_shadows
import elo_brill
from elo_favorites import sql_time_limit

# Full paths, not a prefix: MortyBridgeMCP's drift and coverage tests read the route strings.
router = APIRouter(tags=["brill-elo"])

DEFAULT_MIN_GAMES = 10          # the page's Minimum Games default
DEFAULT_TOP_N = 50
MAX_TOP_N = 1000
DEFAULT_HISTORY_LIMIT = 30
DEFAULT_OFFSYS_LIMIT = 50
DEFAULT_SQL_LIMIT = 200
MAX_SQL_LIMIT = 5000
SCORING_OPTIONS = ("All", "MP", "IMP")
RANKING_PATTERN = "^(" + "|".join(re.escape(name) for name in elo_brill.RANKINGS) + ")$"
DATE_RANGE_PATTERN = "^(" + "|".join(elo_brill.DATE_RANGE_OPTIONS) + ")$"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SELECTIONS_KEPT = 8
# Columns every leaderboard row keeps; the rest come from the ranking (elo_brill.RANKINGS).
_IDENTITY = ("Elo_Rank", "Player_Name", "Type", "Elo", "Elo_HW", "Games", "Events_Left", "Boards", "Avg_Pct", "Avg_IMP", "Last_Played", "Player_ID")
_ELO_EXTRA = ("Title", "ACBL_Elo_Est", "ACBL_Elo_Lo", "ACBL_Elo_Hi", "Wins", "Elo_Raw")

_lock = threading.Lock()
_cache: Dict[str, Any] = {"built_at": None, "dataset": None, "selections": OrderedDict()}


# ---------------------------------------------------------------------------
# Dataset and selections
# ---------------------------------------------------------------------------

def _built_at() -> str:
    """Version of the dataset on disk (the cache key): built_at and the shadow robots file's time."""
    if not elo_brill.dataset_exists():
        raise FileNotFoundError(f"No Brill Elo dataset in {elo_brill.CACHE_DIR}.")
    return elo_brill.dataset_version()


def _load() -> Dict[str, Any]:
    dataset = elo_brill.load_dataset()
    return {**dataset, "scale": elo_brill.DISPLAY_SCALE}


def dataset() -> Dict[str, Any]:
    """{boards, sessions, metadata, scale} as last built, loaded again when the build changes."""
    built_at = _built_at()
    with _lock:
        if _cache["built_at"] != built_at:
            _cache.update(built_at=built_at, dataset=_load(), selections=OrderedDict())
        return _cache["dataset"]


def warm() -> None:
    """Load the dataset ahead of the first request (a startup thread calls this)."""
    try:
        dataset()
        print("[brill-elo-api] dataset loaded", flush=True)
    except Exception as exc:  # the API still starts; requests answer 503 until there is data
        print(f"[brill-elo-api] dataset warmup failed: {type(exc).__name__}: {exc}", flush=True)


def event_types(sessions: pl.DataFrame) -> List[Dict[str, Any]]:
    """Event series, most events first."""
    return (
        sessions.group_by("Event_Type").agg(
            pl.col("tournament_id").n_unique().alias("events"),
            pl.col("Scoring").unique().sort().alias("scoring"),
            pl.col("Date").min().alias("first_date"), pl.col("Date").max().alias("last_date"),
        ).sort(["events", "Event_Type"], descending=[True, False]).rename({"Event_Type": "event"}).to_dicts()
    )


def _check_filters(sessions: pl.DataFrame, event: str, scoring: str) -> None:
    if scoring not in SCORING_OPTIONS:
        raise ValueError(f"scoring must be one of {list(SCORING_OPTIONS)}, got {scoring!r}")
    if event != elo_brill.ALL_EVENTS:
        known = set(sessions["Event_Type"].unique().to_list())
        if event not in known:
            raise ValueError(f"Unknown event {event!r}. Event series: {[elo_brill.ALL_EVENTS, *sorted(known)]}")


def shadow_ids(text: Optional[str]) -> Tuple[str, ...]:
    """Player_IDs of the replay robots named (comma-separated short names, names or ids; "all" for every one)."""
    known = [pid for pid, _, _ in dataset().get("shadow_robots", [])]
    if not text or not text.strip():
        return ()
    if text.strip().casefold() == "all":
        return tuple(known)
    picked = brill_shadows.parse_ids(text, known)
    unknown = [v.strip() for v in text.split(",") if v.strip() and not brill_shadows.parse_ids(v, known)]
    if unknown:
        names = [brill_shadows.SHADOW_ROBOTS.get(pid, {}).get("short", pid) for pid in known]
        raise ValueError(f"Unknown shadow_robots {unknown}; available: {names} or 'all'")
    return picked


def selection(event: str, scoring: str, exclude_psych: bool, shadows: Tuple[str, ...] = (),
              board_left_lost: bool = True) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """(boards, sessions) of one event series and scoring, Elo replayed over them (elo_brill.rated_selection),
    with the replay robots in shadows beside the entrants."""
    data = dataset()
    _check_filters(data["sessions"], event, scoring)
    key = (event, scoring, bool(exclude_psych), tuple(shadows), bool(board_left_lost))
    with _lock:
        kept = _cache["selections"]
        if key not in kept:
            kept[key] = elo_brill.rated_selection(data["boards"], event, scoring, bool(exclude_psych),
                                                  shadow_boards=data.get("shadow_boards"), shadows=tuple(shadows),
                                                  board_left_lost=bool(board_left_lost))
            while len(kept) > _SELECTIONS_KEPT:
                kept.popitem(last=False)
        kept.move_to_end(key)
        return kept[key]


def date_window(date_range: str, date_from: Optional[str], date_to: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(first, last) date kept: date_from / date_to (YYYY-MM-DD) when given, else date_range."""
    for name, value in (("date_from", date_from), ("date_to", date_to)):
        if value and not _DATE.match(value):
            raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")
    if date_range not in elo_brill.DATE_RANGE_OPTIONS:
        raise ValueError(f"date_range must be one of {list(elo_brill.DATE_RANGE_OPTIONS)}, got {date_range!r}")
    return date_from or elo_brill.date_range_start(date_range), date_to or None


def windowed(frame: pl.DataFrame, first: Optional[str], last: Optional[str]) -> pl.DataFrame:
    frame = elo_brill.filter_frame(frame, date_from=first)
    return frame.filter(pl.col("Date") <= last) if last else frame


def view(event: str, scoring: str, date_range: str, date_from: Optional[str], date_to: Optional[str],
         exclude_psych: bool, shadow_robots: Optional[str] = None,
         board_left_lost: bool = True) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, Any]]:
    """(boards, sessions, filters) as the page shows them: the selection, then the date window."""
    first, last = date_window(date_range, date_from, date_to)
    shadows = shadow_ids(shadow_robots)
    boards, sessions = selection(event, scoring, exclude_psych, shadows, board_left_lost)
    filters = {"event": event, "scoring": scoring, "date_from": first, "date_to": last,
               "exclude_psych": bool(exclude_psych), "board_left_lost": bool(board_left_lost)}
    if shadows:
        filters["shadow_robots"] = [brill_shadows.SHADOW_ROBOTS.get(pid, {}).get("name", pid) for pid in shadows]
    return windowed(boards, first, last), windowed(sessions, first, last), filters


def leaderboard_table(boards: pl.DataFrame, sessions: pl.DataFrame, min_games: int) -> pl.DataFrame:
    return elo_brill.leaderboard(boards, sessions, dataset()["scale"], min_games=min_games)


# ---------------------------------------------------------------------------
# Players and events
# ---------------------------------------------------------------------------

def _norm(text: Any) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(text or "").casefold())


def known_entrants(sessions: pl.DataFrame) -> pl.DataFrame:
    """All real entrants' sessions plus the replay robots in sessions, to look a player up in."""
    shadows = sessions.filter(brill_shadows.shadow_flag())
    full = dataset()["sessions"]
    return pl.concat([full, shadows.select([c for c in full.columns if c in shadows.columns])],
                     how="diagonal_relaxed") if shadows.height else full


def resolve_player(sessions: pl.DataFrame, player: str) -> Dict[str, Any]:
    """{Player_ID, Player_Name, Type} of the one entrant player names: a Player_ID, a display name (any
    the entrant used; case, spaces and punctuation ignored) or a unique part of one."""
    text = (player or "").strip()
    if not text:
        raise ValueError("player is required")
    names = sessions.sort("Event_Time").group_by("Player_ID").agg(
        pl.col("Player_Name").unique().alias("_names"), pl.col("Player_Name").last(),
        pl.col("Player_Type").last().alias("Type"), pl.len().alias("Games"),
    )
    if text in set(names["Player_ID"].to_list()):
        found = names.filter(pl.col("Player_ID") == text)
    else:
        key = _norm(text)
        if not key:
            raise ValueError(f"No Brill entrant matches {player!r}")
        exact = names.filter(pl.col("_names").list.eval(
            pl.element().map_elements(_norm, return_dtype=pl.String) == key).list.any())
        found = exact if exact.height else names.filter(pl.col("_names").list.eval(
            pl.element().map_elements(_norm, return_dtype=pl.String).str.contains(key, literal=True)).list.any())
    if found.is_empty():
        raise LookupError(f"No Brill entrant matches {player!r}")
    if found.height > 1:
        listed = "; ".join(
            f"{row['Player_Name']} ({row['Type']}, {row['Games']} events, id {row['Player_ID']})"
            for row in found.sort("Games", descending=True).head(15).to_dicts()
        )
        raise ValueError(f"{found.height} entrants match {player!r}; pass one name or id: {listed}")
    return found.drop("_names", "Games").row(0, named=True)


def resolve_tournament(sessions: pl.DataFrame, tournament: str) -> Dict[str, Any]:
    """One event by its id, the first 8+ characters of its id, or its name ('Daily MP — 2026-12-14')."""
    text = (tournament or "").strip()
    if not text:
        raise ValueError("tournament is required")
    events = sessions.filter(~brill_shadows.shadow_flag()).group_by("tournament_id").agg(
        pl.col("Event").first(), pl.col("Event_Type").first(), pl.col("Scoring").first(),
        pl.col("Date").first(), pl.col("Event_Time").first(), pl.col("Boards_In_Event").first(),
        pl.col("Field_Size").first(),
    )
    found = events.filter(pl.col("tournament_id") == text)
    if found.is_empty() and len(text) >= 8:
        found = events.filter(pl.col("tournament_id").str.starts_with(text.lower()))
    if found.is_empty():
        key = _norm(text)
        found = events.filter(pl.col("Event").map_elements(_norm, return_dtype=pl.String) == key)
    if found.is_empty():
        raise LookupError(f"No Brill event {tournament!r} in the selected events (brill_tournaments lists event ids)")
    if found.height > 1:
        raise ValueError(f"{found.height} events match {tournament!r}: {found['tournament_id'].to_list()[:10]}")
    return found.row(0, named=True)


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------

def rows(frame: pl.DataFrame) -> List[Dict[str, Any]]:
    """JSON-ready rows: NaN as null."""
    floats = [name for name, dtype in frame.schema.items() if dtype in (pl.Float32, pl.Float64)]
    if floats:
        frame = frame.with_columns(pl.col(floats).fill_nan(None))
    return frame.to_dicts()


def _meta() -> Dict[str, Any]:
    metadata = dataset()["metadata"]
    return {"dataset_built_at": metadata.get("built_at"), "dataset_checked_at": metadata.get("checked_at")}


def definitions(columns: List[str]) -> Dict[str, str]:
    return {column: elo_brill.METRIC_DEFINITIONS[column] for column in columns if column in elo_brill.METRIC_DEFINITIONS}


def dataset_info() -> Dict[str, Any]:
    data = dataset()
    sessions, metadata = data["sessions"], data["metadata"]
    players = sessions.select("Player_ID", "Player_Type").unique()
    return {
        "built_at": metadata.get("built_at"),
        "checked_at": metadata.get("checked_at"),
        "first_date": metadata.get("first_date"),
        "last_date": metadata.get("last_date"),
        "events": metadata.get("tournaments"),
        "board_rows": data["boards"].height,
        "session_rows": sessions.height,
        "entrants": players.height,
        "humans": players.filter(pl.col("Player_Type") == elo_brill.HUMAN).height,
        "robots": players.filter(pl.col("Player_Type") == elo_brill.ROBOT).height,
        "event_series": event_types(sessions),
        "rankings": list(elo_brill.RANKINGS),
        "shadow_robots": [
            {"shadow_robots": brill_shadows.SHADOW_ROBOTS.get(pid, {}).get("short", pid), "name": name,
             "player_id": pid, "model": model} for pid, name, model in data.get("shadow_robots", [])],
        "date_ranges": list(elo_brill.DATE_RANGE_OPTIONS),
        "elo_scale": {"mean_raw": round(data["scale"][0], 2), "sd_raw": round(data["scale"][1], 2),
                      "shown_as": "1500 + 400 z", "set_by_players_with_events": elo_brill.SCALE_MIN_GAMES,
                      "frozen_on": elo_brill.DISPLAY_SCALE_FROZEN_ON,
                      "k": "32 / sqrt(1 + events so far / 5), at least 4"},
        "site": "https://brill.aalborgdata.dk",
        "page": "https://brill-elo.7nt.info",
    }


def _columns(frame: pl.DataFrame) -> List[Dict[str, str]]:
    return [{"name": name, "dtype": str(dtype)} for name, dtype in frame.schema.items()]


def schema() -> Dict[str, Any]:
    boards, sessions = selection(elo_brill.ALL_EVENTS, "All", True)
    table = leaderboard_table(boards, sessions, 1)
    return {
        "tables": {
            "self": {"grain": "one row per entrant per board (also registered as boards)", "columns": _columns(boards)},
            "sessions": {"grain": "one row per entrant per event, with Elo before and after", "columns": _columns(sessions)},
            "leaderboard": {"grain": "one row per entrant ranked (min_games applies)", "columns": _columns(table)},
        },
        "definitions": elo_brill.METRIC_DEFINITIONS,
        "notes": [
            "Every entrant sits South beside three Brill robots: the entrant declares when Declarer_Direction is N "
            "or S, defends when E or W, and makes the opening lead when it is E.",
            "Pct_NS is the board matchpoint percentage against the other tables (IMP events too); IMP_NS the "
            "cross-IMPs. Bid_IMP_NS scores each table's final contract double dummy against the others'.",
            "sessions: Boards < Boards_In_Event = the entrant did not finish the event; Board_Left_Pct is then the worst "
            "Pct_NS any table had on the first board without a result, and with board_left_lost that board counts in "
            "Elo_After. Boards, Pct, IMP and Score count the finished boards.",
            "sessions: Elo_Luck_Var = the variance of Elo_After from the luck of the deals; the leaderboard's Elo_HW is "
            "1.96 times its square root, on the displayed scale.",
            "Is_OffSys marks a board with a call far outside the GIB 2/1 card (OffSys_Rules, OffSys_Text say which).",
            "Player_ID: H: humans (a hash of the site's account id), R: robots (the robot name), S: replay robots "
            "(only with shadow_robots; Type 'Robot (replay)').",
        ],
        **_meta(),
    }


def leaderboard(ranking: str, event: str, scoring: str, date_range: str, date_from: Optional[str],
                date_to: Optional[str], min_games: int, player_type: str, name: Optional[str], top_n: int,
                exclude_psych: bool, all_columns: bool, shadow_robots: Optional[str] = None,
                board_left_lost: bool = True) -> Dict[str, Any]:
    if ranking not in elo_brill.RANKINGS:
        raise ValueError(f"ranking must be one of {list(elo_brill.RANKINGS)}, got {ranking!r}")
    if player_type not in elo_brill.PLAYER_TYPE_OPTIONS:
        raise ValueError(f"player_type must be one of {list(elo_brill.PLAYER_TYPE_OPTIONS)}, got {player_type!r}")
    boards, sessions, filters = view(event, scoring, date_range, date_from, date_to, exclude_psych, shadow_robots,
                                     board_left_lost)
    table = leaderboard_table(boards, sessions, min_games)
    rank_column, lead = elo_brill.RANKINGS[ranking]
    shown = elo_brill.filter_players(elo_brill.order_for_ranking(table, ranking), player_type, name or "") \
        if table.height else table
    if not all_columns and shown.width:
        keep = [rank_column, *_IDENTITY, *lead, *(_ELO_EXTRA if ranking == "Elo" else ())]
        shown = shown.select(list(dict.fromkeys(c for c in keep if c in shown.columns)))
    psych = boards.filter(pl.col("Is_OffSys") & ~brill_shadows.shadow_flag())
    left = sessions.filter((pl.col("Boards") < pl.col("Boards_In_Event")) & ~brill_shadows.shadow_flag())
    return {
        "ranking": ranking,
        "rank_column": rank_column,
        "filters": {**filters, "min_games": min_games, "player_type": player_type, "name": name or None},
        "events": sessions["tournament_id"].n_unique(),
        "players_ranked": table.filter(~brill_shadows.shadow_flag()).height if table.height else 0,
        "row_count": shown.height,
        "rows": rows(shown.head(top_n)),
        "truncated": shown.height > top_n,
        "psych_excluded": ({"boards": psych.height, "entrants": psych["Player_ID"].n_unique()}
                           if exclude_psych else None),
        "board_left_counted": ({"events": left.height, "entrants": left["Player_ID"].n_unique()}
                               if board_left_lost else None),
        "definitions": definitions([*lead, "Elo", "Elo_HW", "Events_Left", "Avg_Pct", "Avg_IMP", *(_ELO_EXTRA if ranking == "Elo" else ())]),
        **_shadow_note(filters),
        **_meta(),
    }


def _shadow_note(filters: Dict[str, Any]) -> Dict[str, Any]:
    if not filters.get("shadow_robots"):
        return {}
    return {"shadow_note": (
        f"Type '{brill_shadows.SHADOW_TYPE}' rows are replay robots: they did not enter; their current model's calls "
        "were replayed on the real boards and scored against the real tables, Elo replayed against the real "
        "entrants' ratings. Their ranks are the places they would have had; every real row is unchanged. Declare "
        "only / Defend only events are left out for them.")}


def player_answer(player_text: str, event: str, scoring: str, date_range: str, date_from: Optional[str],
           date_to: Optional[str], min_games: int, limit: int, exclude_psych: bool,
           shadow_robots: Optional[str] = None, board_left_lost: bool = True) -> Dict[str, Any]:
    boards, sessions, filters = view(event, scoring, date_range, date_from, date_to, exclude_psych, shadow_robots,
                                     board_left_lost)
    who = resolve_player(known_entrants(sessions), player_text)
    pid = who["Player_ID"]
    history = elo_brill.player_sessions(sessions, pid).rename({"_tournament_id": "tournament_id"})
    table = leaderboard_table(boards, sessions, min_games)
    row = table.filter(pl.col("Player_ID") == pid)
    answer: Dict[str, Any] = {
        "player_id": pid,
        "player_name": who["Player_Name"],
        "type": who["Type"],
        "filters": {**filters, "min_games": min_games},
        "leaderboard_row": rows(row)[0] if row.height else None,
        "players_ranked": table.height,
        "events_in_selection": history.height,
        "history": rows(history.head(limit)),
        "history_truncated": history.height > limit,
        **_shadow_note(filters),
        **_meta(),
    }
    if not row.height:
        answer["note"] = (
            "No events in the selection." if not history.height
            else f"No leaderboard row: {history.height} events in the selection, fewer than min_games={min_games}."
            if history.height < min_games
            else "No leaderboard row: every board had an off-system call, and exclude_psych leaves them out of the rating."
        )
    return answer


def event_answer(tournament: str, player_text: Optional[str], event_type: str, scoring: str,
          exclude_psych: bool, shadow_robots: Optional[str] = None, board_left_lost: bool = True) -> Dict[str, Any]:
    shadows = shadow_ids(shadow_robots)
    boards, sessions = selection(event_type, scoring, exclude_psych, shadows, board_left_lost)
    found = resolve_tournament(sessions, tournament)
    tid = found["tournament_id"]
    answer: Dict[str, Any] = {
        "tournament_id": tid,
        "event": found["Event"],
        "event_series": found["Event_Type"],
        "scoring": found["Scoring"],
        "date": found["Date"],
        "boards_in_event": found["Boards_In_Event"],
        "field_size": found["Field_Size"],
        "filters": {"event": event_type, "scoring": scoring, "exclude_psych": bool(exclude_psych),
                    "board_left_lost": bool(board_left_lost),
                    **({"shadow_robots": list(shadows)} if shadows else {})},
        "standings": rows(elo_brill.event_standings(sessions, tid)),
        "postmortem_url": f"{elo_brill.POSTMORTEM_URL}/?tournament={tid}",
        **_shadow_note({"shadow_robots": shadows}),
        **_meta(),
    }
    if player_text:
        who = resolve_player(sessions.filter(pl.col("tournament_id") == tid), player_text)
        answer["player"] = {"player_id": who["Player_ID"], "player_name": who["Player_Name"], "type": who["Type"]}
        answer["boards"] = rows(elo_brill.player_event_boards(boards, tid, who["Player_ID"]))
    return answer


def offsys_boards(player_text: Optional[str], event: str, scoring: str, date_range: str,
                  date_from: Optional[str], date_to: Optional[str], limit: int,
                  shadow_robots: Optional[str] = None) -> Dict[str, Any]:
    boards, sessions, filters = view(event, scoring, date_range, date_from, date_to, False, shadow_robots)
    filters.pop("exclude_psych")
    filters.pop("board_left_lost")
    answer: Dict[str, Any] = {"filters": filters}
    if player_text:
        who = resolve_player(known_entrants(sessions), player_text)
        flagged = elo_brill.player_offsys_boards(boards, who["Player_ID"])
        own = boards.filter(pl.col("Player_ID") == who["Player_ID"])
        answer.update(player_id=who["Player_ID"], player_name=who["Player_Name"], type=who["Type"],
                      boards_bid=int(own["Is_Bid_By_Entrant"].sum()))
    else:
        flagged = elo_brill.brill_deviations.flagged_boards(boards).with_columns(
            pl.format("{}/?tournament={}&entrant={}", pl.lit(elo_brill.POSTMORTEM_URL), pl.col("tournament_id"),
                      pl.col("Player_Name").map_elements(_quote, return_dtype=pl.String)).alias("Postmortem_URL"),
        ).drop("tournament_id")
        answer["boards_bid"] = int(boards["Is_Bid_By_Entrant"].sum())
    by_rule = (flagged.group_by("Rule").len().sort(["len", "Rule"], descending=[True, False]).to_dicts()
               if flagged.height else [])
    answer.update(
        flagged_boards=flagged.height,
        by_rule={item["Rule"]: item["len"] for item in by_rule},
        rows=rows(flagged.head(limit)),
        truncated=flagged.height > limit,
        **_meta(),
    )
    return answer


def _quote(text: str) -> str:
    import urllib.parse

    return urllib.parse.quote(text)


_SQL_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|COPY|PRAGMA|ATTACH|DETACH|EXPORT|IMPORT|INSTALL|LOAD|CALL|"
    r"SET|RESET|VACUUM|CHECKPOINT)\b|\b(read_\w+|glob|getenv)\s*\(",
    re.IGNORECASE,
)


def require_select(sql: str) -> str:
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("sql is required")
    if _SQL_FORBIDDEN.search(cleaned) or cleaned.split(None, 1)[0].upper() not in ("SELECT", "WITH"):
        raise ValueError("Only one SELECT or WITH query over self, boards, sessions and leaderboard is allowed")
    if ";" in cleaned:
        raise ValueError("One statement only")
    return cleaned


def run_sql(sql: str, event: str, scoring: str, date_range: str, date_from: Optional[str],
            date_to: Optional[str], min_games: int, exclude_psych: bool, limit: int,
            shadow_robots: Optional[str] = None, board_left_lost: bool = True) -> Dict[str, Any]:
    cleaned = require_select(sql)
    boards, sessions, filters = view(event, scoring, date_range, date_from, date_to, exclude_psych, shadow_robots,
                                     board_left_lost)
    table = leaderboard_table(boards, sessions, min_games)
    con = duckdb.connect(config={"enable_external_access": "false", "threads": 4})
    try:
        board_arrow = boards.to_arrow()
        con.register("self", board_arrow)
        con.register("boards", board_arrow)
        con.register("sessions", sessions.to_arrow())
        con.register("leaderboard", table.to_arrow())
        try:
            with sql_time_limit(con):
                result = con.sql(f"SELECT * FROM ({cleaned}) AS q LIMIT {int(limit) + 1}").pl()
        except duckdb.Error as exc:
            raise ValueError(f"SQL error: {exc}") from exc
    finally:
        con.close()
    return {
        "filters": {**filters, "min_games": min_games},
        "row_count": min(result.height, limit),
        "truncated": result.height > limit,
        "rows": rows(result.head(limit)),
        "sql": cleaned,
        **_meta(),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def _run(function, /, **kwargs):
    try:
        return function(**kwargs)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class BrillSqlBody(BaseModel):
    sql: str = Field(..., min_length=1)


@router.get("/brill/dataset-info")
def brill_dataset_info() -> dict:
    """When the Brill Elo data was built, its events, boards, entrants and event series."""
    return _run(dataset_info)


@router.get("/brill/schema")
def brill_schema() -> dict:
    """Columns of the SQL tables (self/boards, sessions, leaderboard) and the metric definitions."""
    return _run(schema)


@router.get("/brill/leaderboard")
def brill_leaderboard(
    ranking: str = Query("Elo", pattern=RANKING_PATTERN),
    event: str = Query(elo_brill.ALL_EVENTS),
    scoring: str = Query("All", pattern="^(All|MP|IMP)$"),
    date_range: str = Query("All time", pattern=DATE_RANGE_PATTERN),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_games: int = Query(DEFAULT_MIN_GAMES, ge=1, le=1000),
    player_type: str = Query("All", pattern="^(All|Humans|Robots)$"),
    name: Optional[str] = Query(None),
    top_n: int = Query(DEFAULT_TOP_N, ge=1, le=MAX_TOP_N),
    exclude_psych: bool = Query(True),
    board_left_lost: bool = Query(True, description="The board an entrant left counts in the rating as the worst result on it"),
    all_columns: bool = Query(False),
    shadow_robots: Optional[str] = Query(None, description="Replay robots to add, comma-separated: MortyAI, MortyAINovel, or all"),
) -> dict:
    """One ranking of the Brill Elo page, with its filters."""
    return _run(leaderboard, ranking=ranking, event=event, scoring=scoring, date_range=date_range,
                date_from=date_from, date_to=date_to, min_games=min_games, player_type=player_type, name=name,
                top_n=top_n, exclude_psych=exclude_psych, all_columns=all_columns, shadow_robots=shadow_robots,
                board_left_lost=board_left_lost)


@router.get("/brill/player")
def brill_player(
    player: str = Query(..., min_length=1),
    event: str = Query(elo_brill.ALL_EVENTS),
    scoring: str = Query("All", pattern="^(All|MP|IMP)$"),
    date_range: str = Query("All time", pattern=DATE_RANGE_PATTERN),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_games: int = Query(DEFAULT_MIN_GAMES, ge=1, le=1000),
    limit: int = Query(DEFAULT_HISTORY_LIMIT, ge=1, le=500),
    exclude_psych: bool = Query(True),
    board_left_lost: bool = Query(True, description="The board an entrant left counts in the rating as the worst result on it"),
    shadow_robots: Optional[str] = Query(None, description="Replay robots to add, comma-separated: MortyAI, MortyAINovel, or all"),
) -> dict:
    """One entrant's leaderboard row and event history, newest first."""
    return _run(player_answer, player_text=player, event=event, scoring=scoring, date_range=date_range,
                date_from=date_from, date_to=date_to, min_games=min_games, limit=limit, exclude_psych=exclude_psych,
                shadow_robots=shadow_robots, board_left_lost=board_left_lost)


@router.get("/brill/event")
def brill_event(
    tournament: str = Query(..., min_length=1),
    player: Optional[str] = Query(None),
    event: str = Query(elo_brill.ALL_EVENTS),
    scoring: str = Query("All", pattern="^(All|MP|IMP)$"),
    exclude_psych: bool = Query(True),
    board_left_lost: bool = Query(True, description="The board an entrant left counts in the rating as the worst result on it"),
    shadow_robots: Optional[str] = Query(None, description="Replay robots to add, comma-separated: MortyAI, MortyAINovel, or all"),
) -> dict:
    """One event's standings with Elo before and after; with player, that entrant's boards."""
    return _run(event_answer, tournament=tournament, player_text=player, event_type=event, scoring=scoring,
                exclude_psych=exclude_psych, shadow_robots=shadow_robots, board_left_lost=board_left_lost)


@router.get("/brill/offsys-boards")
def brill_offsys_boards(
    player: Optional[str] = Query(None),
    event: str = Query(elo_brill.ALL_EVENTS),
    scoring: str = Query("All", pattern="^(All|MP|IMP)$"),
    date_range: str = Query("All time", pattern=DATE_RANGE_PATTERN),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    limit: int = Query(DEFAULT_OFFSYS_LIMIT, ge=1, le=1000),
    shadow_robots: Optional[str] = Query(None, description="Replay robots to add, comma-separated: MortyAI, MortyAINovel, or all"),
) -> dict:
    """Boards with an off-system call, newest first: one entrant's, or the whole field's."""
    return _run(offsys_boards, player_text=player, event=event, scoring=scoring, date_range=date_range,
                date_from=date_from, date_to=date_to, limit=limit, shadow_robots=shadow_robots)


@router.post("/brill/sql")
def brill_sql(
    body: BrillSqlBody,
    event: str = Query(elo_brill.ALL_EVENTS),
    scoring: str = Query("All", pattern="^(All|MP|IMP)$"),
    date_range: str = Query("All time", pattern=DATE_RANGE_PATTERN),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_games: int = Query(DEFAULT_MIN_GAMES, ge=1, le=1000),
    exclude_psych: bool = Query(True),
    board_left_lost: bool = Query(True, description="The board an entrant left counts in the rating as the worst result on it"),
    limit: int = Query(DEFAULT_SQL_LIMIT, ge=1, le=MAX_SQL_LIMIT),
    shadow_robots: Optional[str] = Query(None, description="Replay robots to add, comma-separated: MortyAI, MortyAINovel, or all"),
) -> dict:
    """DuckDB SELECT over the selection: self (= boards), sessions and leaderboard."""
    return _run(run_sql, sql=body.sql, event=event, scoring=scoring, date_range=date_range, date_from=date_from,
                date_to=date_to, min_games=min_games, exclude_psych=exclude_psych, limit=limit,
                shadow_robots=shadow_robots, board_left_lost=board_left_lost)

