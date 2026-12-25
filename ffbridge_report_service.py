"""Headless FFBridge Elo report service.

Single source of truth for the FFBridge leaderboard logic, used by the
Streamlit app and first-party FFBridge REST API. MCP calls that REST API.
Reads the persisted Elo parquet set (written by build_ffbridge_elo_parquets.py
/ compute_and_persist_elo_dataset) and runs the leaderboard SQL. No Streamlit
imports here.
"""

import json
import os
import pathlib
import re
import threading
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import polars as pl

from elo_filter_common import (
    _ffbridge_index_helpers,
    stored_ffbridge_player_ids,
    filter_ffbridge_leaderboard,
    filter_normalized_substring,
    fuzzy_text_score,
    match_club_names,
)
from clone_elo import compute_clone_ratings, empty_clone_ratings, register_clone_ratings
import ffbridge_shadows
from foresight import (
    FORESIGHT_METRIC_DEFINITIONS,
    attach_foresight,
    ffbridge_foresight_stats,
)
from elo_favorites import (
    DUCKDB_THREADS,
    flatten_favorites,
    load_favorites,
    run_favorite,
    run_sql,
    sql_time_limit,
)
from elo_session_common import results_url_status
from ffbridge_quality_pipeline import (
    BOARD_FILENAME as QUALITY_BOARD_FILENAME,
    FIELD_MIN_BOARDS,
    QUALITY_METRIC_DEFINITIONS,
    SCHEMA_VERSION as QUALITY_SCHEMA_VERSION,
    build_pair_sidecar,
    build_player_sidecar,
)

# Directory for the persisted (precomputed) Elo dataset parquets. In production
# set FFBRIDGE_CACHE_DIR to a persistent mount (e.g. /data/ffbridge) so the raw
# tournament cache and elo_cache parquet survive redeploys. Locally
# (FFBRIDGE_CACHE_DIR unset) we fall back to the app dir.
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
_CACHE_DIR_ENV = os.environ.get("FFBRIDGE_CACHE_DIR", "").strip()
if _CACHE_DIR_ENV:
    ELO_CACHE_DIR = pathlib.Path(_CACHE_DIR_ENV).resolve() / "elo_cache"
    QUALITY_CACHE_DIR = pathlib.Path(_CACHE_DIR_ENV).resolve() / "quality_cache"
else:
    ELO_CACHE_DIR = _SCRIPT_DIR / "data" / "ffbridge" / "elo_cache"
    QUALITY_CACHE_DIR = _SCRIPT_DIR / "data" / "ffbridge" / "quality_cache"

QUALITY_PLAYERS_PATH = QUALITY_CACHE_DIR / "ffbridge_quality_players.parquet"
QUALITY_PAIRS_PATH = QUALITY_CACHE_DIR / "ffbridge_quality_pairs.parquet"
QUALITY_BOARDS_PATH = QUALITY_CACHE_DIR / QUALITY_BOARD_FILENAME
QUALITY_METADATA_PATH = QUALITY_CACHE_DIR / "ffbridge_quality_metadata.json"

_QUALITY_METRIC_COLUMNS = (
    "par_suit_rate",
    "par_contract_rate",
    "sacrifice_rate",
    "dd_tricks_diff_avg",
    "dd_tricks_declared",
    "lead_cost_avg",
    "lead_best_rate",
    "leads_scored",
    "sd_lead_cost_avg",
)
# Boards behind the three rates whose number the sidecar files do not hold (_with_board_counts adds them).
_QUALITY_COUNT_COLUMNS = ("par_suit_boards", "par_contract_boards", "sacrifice_boards")
_PLAYER_COLUMN_SIDES = {
    "Player_ID_N": "NS", "Player_ID_S": "NS", "Player_ID_E": "EW", "Player_ID_W": "EW",
}
_PAIR_COLUMN_SIDES = {"Pair_ID_NS": "NS", "Pair_ID_EW": "EW"}
_FIELD_OUTPUT_COLUMNS = (
    "Bid_DD_Pct", "Bid_DD_HW",
    "Declarer_vs_Field", "Declarer_vs_Field_HW",
    "Defense_vs_Field", "Defense_vs_Field_HW",
    "Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW",
)
# Raw against-the-field sidecar columns (quality caches built from 2026-12-17).
_FIELD_SIDECAR_COLUMNS = (
    "bid_dd_pct", "bid_dd_pct_hw",
    "decl_vs_field", "decl_vs_field_hw",
    "def_vs_field", "def_vs_field_hw",
    "lead_vs_field", "lead_vs_field_hw",
)
_QUALITY_OUTPUT_COLUMNS = (
    "Quality_Rank",
    "Par_Suit_Rate_Pct",
    "Par_Suit_Rank",
    "Par_Contract_Rate_Pct",
    "Par_Contract_Rank",
    "Sacrifice_Rate_Pct",
    "Sacrifice_Rank",
    "DD_Tricks_Diff_Avg",
    "DD_Tricks_Declared",
    "DD_Tricks_Diff_Rank",
    "Lead_Cost_Avg",
    "Lead_Best_Pct",
    "Leads_Scored",
    "SD_Lead_Cost_Avg",
)
# A figure from a handful of boards is luck. Sorted by one of these figures, a row takes part only when the
# figure rests on FIELD_MIN_BOARDS boards; the others follow at the end, like blanks.
_ENOUGH_BOARDS = {
    "DD_Tricks_Diff_Avg": pl.col("DD_Tricks_Diff_Rank").is_not_null(),
    "Par_Suit_Rate_Pct": pl.col("Par_Suit_Rank").is_not_null(),
    "Par_Contract_Rate_Pct": pl.col("Par_Contract_Rank").is_not_null(),
    "Sacrifice_Rate_Pct": pl.col("Sacrifice_Rank").is_not_null(),
    **{
        column: pl.col("Leads_Scored").fill_null(0) >= FIELD_MIN_BOARDS
        for column in ("Lead_Cost_Avg", "Lead_Best_Pct", "SD_Lead_Cost_Avg")
    },
}

# Default direction: higher is better, except ranks, dispersion and lead cost.
_LEADERBOARD_SORT_ASCENDING = frozenset({
    "Rank",
    "Quality_Rank",
    "Par_Suit_Rank",
    "Par_Contract_Rank",
    "Sacrifice_Rank",
    "DD_Tricks_Diff_Rank",
    "Lead_Cost_Avg",
    "SD_Lead_Cost_Avg",
    "Lead_Cost_vs_Field",
    "Pct_Stdev",
    "Clone_SD",
    "Title",
    "Scratch_Title",
})
LEADERBOARD_SORT_COLUMNS = (
    "Rank",
    "Player_Elo",
    "HC_Player_Elo",
    "Player_Elo_Raw",
    "HC_Player_Elo_Raw",
    "Pair_Elo",
    "HC_Pair_Elo",
    "Pair_Elo_Raw",
    "HC_Pair_Elo_Raw",
    "Title",
    "Scratch_Title",
    "Provisional_Games",
    "Avg_Scratch",
    "Avg_Handicap",
    "Avg_IV_Bonus",
    "Pct_Stdev",
    "Games",
    "Clone_Elo",
    "Clone_Pct",
    "Clone_SD",
    "Clone_N",
    "Clone_Partners",
    "Partner_Effect",
    "Clone_Status",
    *_QUALITY_OUTPUT_COLUMNS,
    *_FIELD_OUTPUT_COLUMNS,
)
_DEFAULT_ELO_SORTS = frozenset({
    "Rank",
    "Player_Elo",
    "HC_Player_Elo",
    "Pair_Elo",
    "HC_Pair_Elo",
})
LEADERBOARD_SORT_FAVORITES = (
    {
        "id": "Rank_Declarers_By_Tricks_DD",
        "title": "Rank declarers by Tricks-DD (club, period)",
        "help": (
            "Call ffbridge_top_players with sort_by=DD_Tricks_Diff_Avg, "
            "sort_descending=true, plus club, date_range, and min_games. "
            f"Players with fewer than {FIELD_MIN_BOARDS} contracts behind the average come last. "
            "Do not recompute Tricks-DD from board rows."
        ),
        "statements": [],
        "tool": "ffbridge_top_players",
        "arguments": {
            "sort_by": "DD_Tricks_Diff_Avg",
            "sort_descending": True,
        },
    },
    {
        "id": "Most_Consistent_Players",
        "title": "Most consistent players (lowest SD)",
        "help": (
            "Call ffbridge_top_players with sort_by=Pct_Stdev and "
            "sort_descending=false, plus club, date_range, and min_games."
        ),
        "statements": [],
        "tool": "ffbridge_top_players",
        "arguments": {
            "sort_by": "Pct_Stdev",
            "sort_descending": False,
        },
    },
    {
        "id": "Best_Par_Contract_Rate",
        "title": "Best par-contract rate",
        "help": (
            "Call ffbridge_top_players with sort_by=Par_Contract_Rate_Pct "
            "and sort_descending=true, plus club, date_range, and min_games. "
            f"Players with fewer than {FIELD_MIN_BOARDS} boards behind the rate come last."
        ),
        "statements": [],
        "tool": "ffbridge_top_players",
        "arguments": {
            "sort_by": "Par_Contract_Rate_Pct",
            "sort_descending": True,
        },
    },
    {
        "id": "Best_Opening_Leaders",
        "title": "Best opening leaders (lowest DD lead cost)",
        "help": (
            "Call ffbridge_top_players with sort_by=Lead_Cost_Avg and "
            "sort_descending=false, plus club, date_range, and min_games. "
            "Leads_Scored is the number of leads behind the average; players with "
            f"fewer than {FIELD_MIN_BOARDS} come last."
        ),
        "statements": [],
        "tool": "ffbridge_top_players",
        "arguments": {
            "sort_by": "Lead_Cost_Avg",
            "sort_descending": False,
        },
    },
)

# ACBL-style rolling windows, plus FFBridge season years (ratings reset July 1).
DATE_RANGE_OPTIONS = (
    "All time",
    "Current FFBridge year",
    "Previous FFBridge year",
    "Last 3 months",
    "Last 6 months",
    "Last 1 year",
    "Last 2 years",
    "Last 3 years",
    "Last 4 years",
    "Last 5 years",
)

# Leaderboard defaults, kept in sync with the Streamlit URL-param defaults.
DEFAULT_TOP_N = 250
DEFAULT_MIN_GAMES = 10
DEFAULT_PRIOR_SESSIONS = 50
ELO_DATASET_SCHEMA_VERSION = 11


def report_rank_window(
    top_n: int,
    population_size: int,
    *,
    player_name: Optional[str] = None,
    player_number: Optional[str] = None,
    full_population: bool = False,
) -> int:
    """Rank the full population when a later filter or sort would hide rows.

    Identity filters and non-Elo sorts run after the leaderboard SQL. A
    Top-N slice of 250 would hide a player ranked below that Elo cutoff.
    """
    if (
        full_population
        or (player_name or "").strip()
        or (player_number or "").strip()
    ):
        return max(int(top_n), int(population_size))
    return int(top_n)


def leaderboard_sort_spec(
    sort_by: Optional[str],
    sort_descending: Optional[bool],
) -> Optional[tuple[str, bool]]:
    """Return (column, descending) when the caller asked for a non-Elo order.

    None keeps the SQL order, which is published Elo. An unknown column
    raises ValueError.
    """
    column = (sort_by or "").strip()
    if not column:
        return None
    if column not in LEADERBOARD_SORT_COLUMNS:
        raise ValueError(
            f"Unknown sort_by {column!r}; valid: {list(LEADERBOARD_SORT_COLUMNS)}"
        )
    if column in _DEFAULT_ELO_SORTS and sort_descending is not False:
        return None
    if sort_descending is None:
        descending = column not in _LEADERBOARD_SORT_ASCENDING
    else:
        descending = bool(sort_descending)
    return column, descending


def order_leaderboard(
    table: pl.DataFrame,
    sort_by: Optional[str],
    sort_descending: Optional[bool],
) -> pl.DataFrame:
    """Sort a finished leaderboard. Blanks stay last in either direction, and so do figures from too few boards."""
    spec = leaderboard_sort_spec(sort_by, sort_descending)
    if spec is None or table.is_empty():
        return table
    column, descending = spec
    if column not in table.columns:
        raise ValueError(
            f"Cannot sort by {column!r}; this leaderboard has {table.columns}"
        )
    if column not in _ENOUGH_BOARDS:
        return table.sort(column, "Rank", descending=[descending, False], nulls_last=True)
    return table.sort(
        _ENOUGH_BOARDS[column], column, "Rank", descending=[True, descending, False], nulls_last=True
    )

API_BACKEND_KEYS = {
    "FFBridge Classic API": "FFBridge_Classic_API",
    "FFBridge Lancelot API": "FFBridge_Lancelot_API",
}

SERIES_NAMES = {
    3: "Rondes de France",
    4: "Trophes du Voyage",
    5: "Roy Rene",
    140: "Armour du Bridge",
    384: "Simultanet",
    386: "Simultane Octopus",
    499: "Simultane du Comite du Val de Seine",
    604: "Atout Simultane",
    868: "Festival des Simultanes",
}


def ffbridge_results_url_expr(
    *,
    session_column: str = "tournament_id",
    group_column: str = "group_id",
) -> pl.Expr:
    """Build the public FFBridge group/session ranking URL."""
    session_id = (
        pl.col(session_column).cast(pl.Utf8).fill_null("").str.strip_chars()
    )
    group_id = pl.col(group_column).cast(pl.Utf8).fill_null("").str.strip_chars()
    return (
        pl.when((session_id != "") & (group_id != ""))
        .then(
            pl.concat_str(
                [
                    pl.lit("https://www.ffbridge.fr/competitions/results/groups/"),
                    group_id,
                    pl.lit("/sessions/"),
                    session_id,
                    pl.lit("/ranking"),
                ]
            )
        )
        .otherwise(None)
        .alias("Results_URL")
    )


def ffbridge_results_link_status(frame: pl.DataFrame) -> dict[str, int | str]:
    """Summarize public-link coverage in persisted FFBridge result rows."""
    if not {"tournament_id", "group_id"}.issubset(frame.columns):
        return results_url_status(frame)
    return results_url_status(
        frame.select(ffbridge_results_url_expr())
    )


def resolve_series_id(series: Optional[int | str]) -> Optional[int]:
    """Resolve an exact ID or fuzzy tournament-series name."""
    if series in (None, "", "all"):
        return None
    try:
        series_id = int(series)
    except (TypeError, ValueError):
        ranked = sorted(
            (
                (fuzzy_text_score(name, series), series_id, name)
                for series_id, name in SERIES_NAMES.items()
            ),
            reverse=True,
        )
        if not ranked or ranked[0][0] < 0.72:
            raise ValueError(
                f"Unknown tournament series {series!r}; valid: {SERIES_NAMES}"
            )
        return ranked[0][1]
    if series_id not in SERIES_NAMES:
        raise ValueError(f"Unknown series_id {series_id}; valid: {list(SERIES_NAMES)}")
    return series_id


def default_api_key() -> str:
    """Persisted-parquet key for the default backend (mirrors the UI default)."""
    prefer_classic = os.getenv("FFBRIDGE_PREFER_CLASSIC_API", "").strip().lower() in (
        "1", "true", "yes",
    )
    if prefer_classic and os.getenv("FFBRIDGE_BEARER_TOKEN", "").strip():
        return "FFBridge_Classic_API"
    return "FFBridge_Lancelot_API"


def api_key_for_backend(api_backend: Optional[str]) -> str:
    """Convert a Streamlit backend label (or persisted key) to a cache key."""
    if not api_backend:
        return default_api_key()
    value = str(api_backend).strip()
    if value in API_BACKEND_KEYS:
        return API_BACKEND_KEYS[value]
    if value in API_BACKEND_KEYS.values():
        return value
    raise ValueError(
        f"Unknown api_backend {api_backend!r}; valid: {list(API_BACKEND_KEYS)}"
    )


# -------------------------------
# Persisted parquet-set resolution
# -------------------------------
def elo_cache_key(api_key: str, fetch_iv: bool, n_tournaments: int = 0) -> str:
    """Stable parquet identity per backend and IV mode.

    Tournament-list length (including scheduled future sessions) is intentionally
    excluded: embedding it forced a full rebuild whenever the API added future
    sessions even when no new past events existed.
    """
    del n_tournaments
    return f"elo_full_v13_{api_key}_iv_{int(fetch_iv)}"


def legacy_elo_cache_keys(api_key: str, fetch_iv: bool) -> List[str]:
    """Parquet keys from before the stable-key change (middle segment = list length)."""
    prefix = f"elo_full_v13_{api_key}_"
    suffix = f"_iv_{int(fetch_iv)}"
    keys: List[str] = []
    for meta_path in ELO_CACHE_DIR.glob(f"{prefix}*{suffix}.meta.json"):
        key = meta_path.name[: -len(".meta.json")]
        middle = key[len(prefix): -len(suffix)]
        if middle.isdigit():
            keys.append(key)
    return keys


def elo_cache_paths(key: str) -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    return (
        ELO_CACHE_DIR / f"{key}.results.parquet",
        ELO_CACHE_DIR / f"{key}.players.parquet",
        ELO_CACHE_DIR / f"{key}.meta.json",
    )


def elo_pair_cache_path(key: str) -> pathlib.Path:
    return ELO_CACHE_DIR / f"{key}.pairs.parquet"


def resolve_elo_cache_key(api_key: str, fetch_iv: bool) -> Optional[str]:
    """Best on-disk parquet set: stable key first, else newest legacy count-keyed set."""
    stable = elo_cache_key(api_key, fetch_iv)
    results_path, players_path, meta_path = elo_cache_paths(stable)
    if (
        results_path.exists()
        and players_path.exists()
        and elo_pair_cache_path(stable).exists()
        and meta_path.exists()
    ):
        return stable

    newest_key: Optional[str] = None
    newest_dt: Optional[datetime] = None
    for key in legacy_elo_cache_keys(api_key, fetch_iv):
        results_path, players_path, meta_path = elo_cache_paths(key)
        if not (
            results_path.exists()
            and players_path.exists()
            and elo_pair_cache_path(key).exists()
            and meta_path.exists()
        ):
            continue
        try:
            built_at = json.loads(meta_path.read_text(encoding="utf-8")).get("built_at")
            if not built_at:
                continue
            dt = datetime.fromisoformat(built_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if newest_dt is None or dt > newest_dt:
                newest_dt = dt
                newest_key = key
        except Exception:
            continue
    return newest_key


# Per (api_key, fetch_iv): (cache_key, results_mtime, results_df, meta). Reloads
# when a rebuild replaces the parquet (mtime change) or resolves to a new key.
_RESULTS_CACHE: Dict[Tuple[str, bool], Tuple[str, float, pl.DataFrame, Dict[str, Any]]] = {}
_RESULTS_LOCK = threading.Lock()
_QUALITY_CACHE: Dict[
    pathlib.Path,
    Tuple[
        Tuple[int, ...],
        pl.DataFrame,
        pl.DataFrame,
        Dict[str, Any],
    ],
] = {}
_QUALITY_LOCK = threading.RLock()
_FILTERED_QUALITY_CACHE_KEY: Optional[Tuple[Any, ...]] = None
_FILTERED_QUALITY_CACHE_VALUE: Optional[
    Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]
] = None


def load_results(
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Persisted result rows + meta for a backend. Fails fast when absent."""
    key_api = api_key or default_api_key()
    key = resolve_elo_cache_key(key_api, fetch_iv)
    if key is None:
        raise FileNotFoundError(
            f"No persisted FFBridge Elo parquet set for api_key={key_api!r} "
            f"fetch_iv={fetch_iv} under {ELO_CACHE_DIR}. Run "
            "build_ffbridge_elo_parquets.py (or let ffbridge-elo build it) first."
        )
    results_path, _players_path, meta_path = elo_cache_paths(key)
    cache_key = (key_api, fetch_iv)
    cached = _RESULTS_CACHE.get(cache_key)
    mtime = results_path.stat().st_mtime
    if cached is not None and cached[0] == key and cached[1] == mtime:
        return cached[2], cached[3]
    with _RESULTS_LOCK:
        mtime = results_path.stat().st_mtime
        cached = _RESULTS_CACHE.get(cache_key)
        if cached is not None and cached[0] == key and cached[1] == mtime:
            return cached[2], cached[3]
        results_df = pl.read_parquet(results_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _RESULTS_CACHE[cache_key] = (key, mtime, results_df, meta)
        print(
            f"[ffbridge_report_service] loaded '{key}' ({results_df.height} result rows)",
            flush=True,
        )
        return results_df, meta


def _validate_quality_frame(
    frame: pl.DataFrame,
    *,
    id_column: str,
    path: pathlib.Path,
) -> pl.DataFrame:
    """Validate and normalize one quality sidecar without fabricating values."""
    required = {id_column, *_QUALITY_METRIC_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"Incompatible FFBridge quality cache {path}: missing columns {missing}"
        )
    id_dtype = frame.schema[id_column]
    if id_dtype != pl.String and not id_dtype.is_integer():
        raise ValueError(
            f"Incompatible FFBridge quality cache {path}: {id_column} must be "
            f"string/integer, got {id_dtype}"
        )
    for column in _QUALITY_METRIC_COLUMNS:
        dtype = frame.schema[column]
        if not dtype.is_numeric():
            raise ValueError(
                f"Incompatible FFBridge quality cache {path}: {column} must be "
                f"numeric, got {dtype}"
            )
    if frame.get_column(id_column).null_count():
        raise ValueError(
            f"Incompatible FFBridge quality cache {path}: null {id_column}"
        )
    normalized = frame.select(
        pl.col(id_column).cast(pl.Utf8),
        *[pl.col(column).cast(pl.Float64) for column in _QUALITY_METRIC_COLUMNS],
        *[
            pl.col(column).cast(pl.Float64)
            for column in _FIELD_SIDECAR_COLUMNS
            if column in frame.columns
        ],
    )
    if normalized.get_column(id_column).n_unique() != normalized.height:
        raise ValueError(
            f"Incompatible FFBridge quality cache {path}: duplicate {id_column}"
        )
    return normalized


def _with_board_counts(
    sidecar: pl.DataFrame,
    boards: pl.LazyFrame,
    *,
    id_column: str,
    sides: Dict[str, str],
) -> pl.DataFrame:
    """Add the number of boards behind the par-suit, par-contract and sacrifice rates of each player or pair.

    ``sides`` names the id columns of the board file and the direction each of them sat in.
    """
    counts = pl.concat([
        boards.filter(~pl.col("Deal_Mismatch")).select(
            pl.col(column).cast(pl.Utf8).alias(id_column),
            ((pl.col("Pair_Declarer_Direction") == side) & pl.col("Is_Par_Suit").is_not_null()).alias("par_suit_boards"),
            pl.col(f"Par_Contract_Score_{side}").is_not_null().alias("par_contract_boards"),
            ((pl.col("Pair_Declarer_Direction") == side) & pl.col("Sacrifice_Opportunity")
             & pl.col("Is_Sacrifice").is_not_null()).alias("sacrifice_boards"),
        )
        for column, side in sides.items()
    ]).group_by(id_column).agg(pl.col(_QUALITY_COUNT_COLUMNS).sum()).collect(engine="streaming")
    return sidecar.with_columns(pl.col(id_column).cast(pl.Utf8)).join(
        counts, on=id_column, how="left", validate="1:1"
    )


def _load_quality_sidecars_unlocked(
    cache_dir: Optional[pathlib.Path] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]:
    """Load quality sidecars once, reloading when any source mtime changes.

    A wholly absent cache is an expected deployment state and returns an
    explicit unavailable status. A partial, corrupt, or incompatible cache is
    an error because silently omitting configured quality data would hide a
    broken production deployment.
    """
    quality_dir = (
        pathlib.Path(cache_dir) if cache_dir is not None else QUALITY_CACHE_DIR
    ).resolve()
    players_path = quality_dir / QUALITY_PLAYERS_PATH.name
    pairs_path = quality_dir / QUALITY_PAIRS_PATH.name
    boards_path = quality_dir / QUALITY_BOARDS_PATH.name
    metadata_path = quality_dir / QUALITY_METADATA_PATH.name
    paths = (boards_path, players_path, pairs_path, metadata_path)
    present = tuple(path.exists() for path in paths)
    if not any(present):
        return None, None, {
            "status": "unavailable",
            "reason": "quality_cache_missing",
            "cutoff": None,
        }
    if not all(present):
        missing = [str(path) for path, exists in zip(paths, present) if not exists]
        raise FileNotFoundError(
            "Incomplete FFBridge quality cache; missing " + ", ".join(missing)
        )

    signature = tuple(path.stat().st_mtime_ns for path in paths)
    cached = _QUALITY_CACHE.get(quality_dir)
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2], cached[3]

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Corrupt FFBridge quality metadata {metadata_path}: {exc}"
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Incompatible FFBridge quality metadata {metadata_path}: expected object"
        )
    cutoff = metadata.get("cutoff")
    if not isinstance(cutoff, str) or not cutoff.strip():
        raise ValueError(
            f"Incompatible FFBridge quality metadata {metadata_path}: "
            "non-empty string 'cutoff' is required"
        )
    schema_version = metadata.get("schema_version")
    if schema_version != QUALITY_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible FFBridge quality metadata {metadata_path}: "
            f"schema_version must be {QUALITY_SCHEMA_VERSION}, got {schema_version!r}"
        )

    try:
        players = _validate_quality_frame(
            pl.read_parquet(players_path),
            id_column="player_id",
            path=players_path,
        )
        pairs = _validate_quality_frame(
            pl.read_parquet(pairs_path),
            id_column="pair_id",
            path=pairs_path,
        )
        boards = pl.scan_parquet(boards_path)
        players = _with_board_counts(players, boards, id_column="player_id", sides=_PLAYER_COLUMN_SIDES)
        pairs = _with_board_counts(pairs, boards, id_column="pair_id", sides=_PAIR_COLUMN_SIDES)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ValueError(f"Corrupt FFBridge quality cache under {quality_dir}: {exc}") from exc

    status = dict(metadata)
    status.update({"status": "available", "cutoff": cutoff.strip()})
    _QUALITY_CACHE[quality_dir] = (signature, players, pairs, status)
    print(
        f"[ffbridge_report_service] loaded quality sidecars "
        f"({players.height} players, {pairs.height} pairs, cutoff={cutoff.strip()})",
        flush=True,
    )
    return players, pairs, status


def load_quality_sidecars(
    cache_dir: Optional[pathlib.Path] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]:
    """Load quality sidecars once without concurrent duplicate parquet reads."""
    with _QUALITY_LOCK:
        return _load_quality_sidecars_unlocked(cache_dir)


def load_filtered_quality_sidecars(
    results_df: pl.DataFrame,
    cache_dir: Optional[pathlib.Path] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]:
    """Build role-aware quality aggregates for exactly the selected sessions."""
    quality_dir = (
        pathlib.Path(cache_dir) if cache_dir is not None else QUALITY_CACHE_DIR
    ).resolve()
    paths = (
        quality_dir / QUALITY_BOARDS_PATH.name,
        quality_dir / QUALITY_PLAYERS_PATH.name,
        quality_dir / QUALITY_PAIRS_PATH.name,
        quality_dir / QUALITY_METADATA_PATH.name,
    )
    with _QUALITY_LOCK:
        _all_players, _all_pairs, status = load_quality_sidecars(cache_dir)
        if status["status"] != "available" or results_df.is_empty():
            return None, None, status
        if "tournament_id" not in results_df.columns:
            raise ValueError("Filtered FFBridge results lack tournament_id")

        signature = tuple(path.stat().st_mtime_ns for path in paths)
        selection_columns = ["tournament_id"]
        if "team_id" in results_df.columns:
            selection_columns.append("team_id")
        selection = (
            results_df.select(
                *[
                    pl.col(column).cast(pl.String).alias(column)
                    for column in selection_columns
                ]
            )
            .drop_nulls()
            .unique()
            .sort(selection_columns)
        )
        selection_key = tuple(selection.iter_rows())
        cache_key = (quality_dir, signature, tuple(selection_columns), selection_key)
        global _FILTERED_QUALITY_CACHE_KEY, _FILTERED_QUALITY_CACHE_VALUE
        if (
            _FILTERED_QUALITY_CACHE_KEY == cache_key
            and _FILTERED_QUALITY_CACHE_VALUE is not None
        ):
            return _FILTERED_QUALITY_CACHE_VALUE

        value = _build_filtered_quality_sidecars(
            results_df, quality_dir, status
        )
        _FILTERED_QUALITY_CACHE_KEY = cache_key
        _FILTERED_QUALITY_CACHE_VALUE = value
        return value


def _build_filtered_quality_sidecars(
    results_df: pl.DataFrame,
    quality_dir: pathlib.Path,
    status: Dict[str, Any],
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]:
    """Compute one filtered quality population while the quality lock is held."""
    session_ids = (
        results_df.get_column("tournament_id")
        .cast(pl.String)
        .drop_nulls()
        .unique()
        .to_list()
    )
    if not session_ids:
        return None, None, {**status, "filtered_board_rows": 0}
    board_scan = pl.scan_parquet(quality_dir / QUALITY_BOARDS_PATH.name).filter(
        pl.col("session_id").cast(pl.String).is_in(session_ids)
    )
    if "team_id" in results_df.columns:
        selected_teams = (
            results_df.select(
                pl.col("tournament_id").cast(pl.String).alias("session_id"),
                pl.col("team_id").cast(pl.String),
            )
            .drop_nulls()
            .unique()
        )
        board_scan = board_scan.join(
            selected_teams.lazy(),
            on=["session_id", "team_id"],
            how="inner",
        )
    board_quality = board_scan.collect()
    scoped_status = {
        **status,
        "filter_scope": "selected_sessions",
        "filtered_session_count": len(session_ids),
        "filtered_board_rows": board_quality.height,
    }
    if board_quality.is_empty():
        return None, None, scoped_status
    boards = board_quality.lazy()
    return (
        _with_board_counts(
            build_player_sidecar(board_quality), boards, id_column="player_id", sides=_PLAYER_COLUMN_SIDES
        ),
        _with_board_counts(
            build_pair_sidecar(board_quality), boards, id_column="pair_id", sides=_PAIR_COLUMN_SIDES
        ),
        scoped_status,
    )


def load_report_quality_sidecars(
    results_df: pl.DataFrame,
    *,
    has_population_filter: bool,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, Any]]:
    """Use persisted all-time quality data unless report filters require a rebuild."""
    if has_population_filter:
        return load_filtered_quality_sidecars(results_df)
    players, pairs, status = load_quality_sidecars()
    return players, pairs, {**status, "filter_scope": "all_quality_sessions"}


def load_foresight_stats(
    results_df: pl.DataFrame,
    *,
    has_population_filter: bool,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], Dict[str, str]]:
    """Foresight statistics (see foresight.py) for players and pairs.

    Board-level metrics cover the selected sessions when a report filter is
    active, otherwise every session. Returns (players, pairs, per-metric status).
    """
    if results_df.is_empty():
        return None, None, {}
    session_ids = None
    if has_population_filter:
        if "tournament_id" not in results_df.columns:
            raise ValueError("Filtered FFBridge results lack tournament_id")
        session_ids = (
            results_df.get_column("tournament_id")
            .cast(pl.String)
            .drop_nulls()
            .unique()
            .to_list()
        )
    frames = []
    status: Dict[str, str] = {}
    for rating_type in ("Players", "Pairs"):
        frame, status = ffbridge_foresight_stats(
            results=results_df,
            rating_type=rating_type,
            quality_boards_path=QUALITY_BOARDS_PATH,
            club_boards_path=resolve_club_board_results_path(),
            session_ids=session_ids,
        )
        frames.append(frame)
    return frames[0], frames[1], status


def _attach_quality_sidecar(
    leaderboard: pl.DataFrame,
    quality_df: Optional[pl.DataFrame],
    *,
    leaderboard_id: str,
    quality_id: str,
) -> pl.DataFrame:
    """Left-join metrics and rank them over the full qualifying leaderboard.

    A rank needs FIELD_MIN_BOARDS boards behind the figure; below that the figure is shown without a rank.
    """
    if quality_df is None or leaderboard.is_empty():
        return leaderboard

    joined = leaderboard.with_columns(
        pl.col(leaderboard_id).cast(pl.Utf8)
    ).join(
        quality_df,
        left_on=leaderboard_id,
        right_on=quality_id,
        how="left",
        validate="m:1",
    )
    if "dd_tricks_declared" not in joined.columns:
        joined = joined.with_columns(
            pl.lit(None, dtype=pl.UInt32).alias("dd_tricks_declared")
        )
    joined = joined.with_columns(
        pl.when(pl.col(boards) >= FIELD_MIN_BOARDS)
        .then(pl.col(figure))
        .rank(method="min", descending=True)
        .cast(pl.Int32)
        .alias(rank)
        for figure, boards, rank in (
            ("par_suit_rate", "par_suit_boards", "Par_Suit_Rank"),
            ("par_contract_rate", "par_contract_boards", "Par_Contract_Rank"),
            ("sacrifice_rate", "sacrifice_boards", "Sacrifice_Rank"),
            ("dd_tricks_diff_avg", "dd_tricks_declared", "DD_Tricks_Diff_Rank"),
        )
    )
    composite_present = (
        pl.col("Par_Suit_Rank").is_not_null()
        & pl.col("Par_Contract_Rank").is_not_null()
        & pl.col("DD_Tricks_Diff_Rank").is_not_null()
    )
    joined = joined.with_columns(
        pl.when(composite_present)
        .then(
            (
                pl.col("Rank")
                + pl.col("Par_Suit_Rank")
                + pl.col("Par_Contract_Rank")
                + pl.col("DD_Tricks_Diff_Rank")
            )
            / 4.0
        )
        .otherwise(None)
        .alias("_quality_score")
    ).with_columns(
        pl.when(pl.col("_quality_score").is_not_null())
        .then(pl.col("_quality_score").rank(method="min"))
        .otherwise(None)
        .cast(pl.Int32)
        .alias("Quality_Rank"),
        (pl.col("par_suit_rate") * 100).round(1).alias("Par_Suit_Rate_Pct"),
        ((pl.col("par_contract_rate") + 1) * 50)
        .round(1)
        .alias("Par_Contract_Rate_Pct"),
        (pl.col("sacrifice_rate") * 100).round(1).alias("Sacrifice_Rate_Pct"),
        pl.col("dd_tricks_diff_avg").round(2).alias("DD_Tricks_Diff_Avg"),
        pl.col("dd_tricks_declared").cast(pl.Int32, strict=False).alias(
            "DD_Tricks_Declared"
        ),
        pl.col("lead_cost_avg").round(2).alias("Lead_Cost_Avg"),
        (pl.col("lead_best_rate") * 100).round(1).alias("Lead_Best_Pct"),
        pl.col("leads_scored").cast(pl.Int32, strict=False).alias("Leads_Scored"),
        pl.col("sd_lead_cost_avg").round(2).alias("SD_Lead_Cost_Avg"),
    )
    # Against the field (optional: quality caches built before 2026-12-17 lack them).
    field_out = []
    for raw, col, scale, digits in (("bid_dd_pct", "Bid_DD", 100.0, 1), ("decl_vs_field", "Declarer_vs_Field", 1.0, 3),
                                    ("def_vs_field", "Defense_vs_Field", 1.0, 3),
                                    ("lead_vs_field", "Lead_Cost_vs_Field", 1.0, 3)):
        for suffix in ("", "_hw"):
            name = ("Bid_DD_Pct" if not suffix else "Bid_DD_HW") if raw == "bid_dd_pct" else f"{col}{'_HW' if suffix else ''}"
            field_out.append(((pl.col(raw + suffix) * scale).round(digits) if raw + suffix in joined.columns
                              else pl.lit(None, dtype=pl.Float64)).alias(name))
    joined = joined.with_columns(field_out)
    return joined.drop([*_QUALITY_METRIC_COLUMNS, *_QUALITY_COUNT_COLUMNS, "_quality_score"]).select(
        *leaderboard.columns,
        *_QUALITY_OUTPUT_COLUMNS,
        *_FIELD_OUTPUT_COLUMNS,
    )


def _quality_status_snapshot() -> Dict[str, Any]:
    """Read quality metadata only; do not load sidecar parquets."""
    paths = (
        QUALITY_BOARDS_PATH,
        QUALITY_PLAYERS_PATH,
        QUALITY_PAIRS_PATH,
        QUALITY_METADATA_PATH,
    )
    if not all(path.exists() for path in paths):
        return {
            "status": "unavailable",
            "reason": "quality_cache_missing",
            "cutoff": None,
        }
    try:
        metadata = json.loads(QUALITY_METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "status": "unavailable",
            "reason": "quality_metadata_unreadable",
            "cutoff": None,
        }
    return {
        "status": "available",
        "cutoff": metadata.get("cutoff"),
        "schema_version": metadata.get("schema_version"),
    }


def compact_quality_status(status: Dict[str, Any]) -> Dict[str, Any]:
    """Keep API quality metadata useful without returning thousands of failures."""
    compact = dict(status)
    unsupported = compact.pop("unsupported_sessions", None)
    if isinstance(unsupported, list):
        compact["unsupported_session_count"] = compact.get(
            "unsupported_session_count", len(unsupported)
        )
    return compact


def compact_processing_stats(stats: Any) -> Dict[str, Any]:
    """Replace bulk identifier lists in dataset metadata with their counts."""
    compact = dict(stats) if isinstance(stats, dict) else {}
    for field, count_field in (
        ("missing_ids", "missing_id_count"),
        ("processed_tournament_ids", "processed_tournament_count"),
    ):
        values = compact.pop(field, None)
        if isinstance(values, list):
            compact[count_field] = len(values)
    return compact


def dataset_health(api_key: Optional[str] = None, fetch_iv: bool = True) -> Dict[str, Any]:
    """Fast dataset snapshot for /health without loading result rows into RAM."""
    key_api = api_key or default_api_key()
    key = resolve_elo_cache_key(key_api, fetch_iv)
    if key is None:
        raise FileNotFoundError(
            f"No persisted FFBridge Elo parquet set for api_key={key_api!r} "
            f"fetch_iv={fetch_iv} under {ELO_CACHE_DIR}."
        )
    results_path, _players_path, meta_path = elo_cache_paths(key)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    result_rows = int(
        pl.scan_parquet(results_path).select(pl.len()).collect().item()
    )
    quality_status = _quality_status_snapshot()
    cached = _RESULTS_CACHE.get((key_api, fetch_iv))
    if cached is not None and cached[0] == key:
        results_df = cached[2]
        score_provenance = score_provenance_counts(results_df)
        results_links = ffbridge_results_link_status(results_df)
    else:
        score_provenance = {}
        results_links = {"status": "unknown"}
    return {
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
        "dataset_cache_key": key,
        "built_at": meta.get("built_at"),
        "result_rows": result_rows,
        "score_provenance": score_provenance,
        "results_links": results_links,
        "results_link_policy": "best_effort",
        "quality_status": quality_status["status"],
        "quality": compact_quality_status(quality_status),
        "quality_metric_definitions": QUALITY_METRIC_DEFINITIONS,
    }


def dataset_info(api_key: Optional[str] = None, fetch_iv: bool = True) -> Dict[str, Any]:
    """Summary of the persisted dataset (no result rows)."""
    results_df, meta = load_results(api_key, fetch_iv)
    _quality_players, _quality_pairs, quality_status = load_quality_sidecars()
    clubs: List[str] = []
    if "club_name" in results_df.columns:
        clubs = sorted(
            {
                str(c).strip()
                for c in results_df.get_column("club_name").unique().to_list()
                if c is not None and str(c).strip()
            }
        )
    date_min = date_max = None
    if "date" in results_df.columns and not results_df.is_empty():
        day = results_df.get_column("date").cast(pl.Utf8).str.slice(0, 10)
        date_min, date_max = day.min(), day.max()
    return {
        "api_key": api_key or default_api_key(),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
        "dataset_cache_key": elo_cache_key(
            api_key_for_backend(api_key), fetch_iv
        ),
        "built_at": meta.get("built_at"),
        "result_rows": results_df.height,
        "date_min": date_min,
        "date_max": date_max,
        "clubs": clubs,
        "processing_stats": compact_processing_stats(
            meta.get("processing_stats", {})
        ),
        "score_provenance": score_provenance_counts(results_df),
        "results_links": ffbridge_results_link_status(results_df),
        "results_link_policy": "best_effort",
        "quality": compact_quality_status(quality_status),
        "quality_status": quality_status["status"],
        "quality_cutoff": quality_status.get("cutoff"),
        "quality_metric_definitions": QUALITY_METRIC_DEFINITIONS,
        "date_range_options": list(DATE_RANGE_OPTIONS),
        "api_backends": list(API_BACKEND_KEYS),
        "tournament_series": [
            {"series_id": series_id, "name": name}
            for series_id, name in SERIES_NAMES.items()
        ],
        "recent_club_games": _recent_club_games_info(),
    }


def _recent_club_games_info() -> Dict[str, Any]:
    path = pathlib.Path(
        r"e:/bridge/data/ffbridge/recent/ffbridge_boards_recent.parquet"
    )
    return {
        "sql_view": "recent_club_games",
        "available": path.is_file(),
        "path": str(path) if path.is_file() else None,
        "note": (
            "Board scores newer than the quality parquet. Query this view "
            "for those rows. Table self remains the historical Elo set."
        ),
    }


# -------------------------------
# Date ranges
# -------------------------------
def ffbridge_season_july1(today: datetime) -> datetime:
    """Start of the FFBridge year that contains ``today`` (July 1)."""
    year = today.year if today.month >= 7 else today.year - 1
    return today.replace(year=year, month=7, day=1, hour=0, minute=0, second=0, microsecond=0)


def date_range_bounds(date_range_choice: str) -> Tuple[Optional[str], Optional[str]]:
    """Inclusive YYYY-MM-DD (from, to) for Date range; None means unbounded on that side."""
    now = datetime.now()
    today_s = now.strftime("%Y-%m-%d")
    if date_range_choice == "All time":
        return None, None
    if date_range_choice == "Current FFBridge year":
        # July 1 of the active season through today.
        return ffbridge_season_july1(now).strftime("%Y-%m-%d"), today_s
    if date_range_choice == "Previous FFBridge year":
        # Prior season: July 1 through May 31 (FFBridge season window).
        current_july1 = ffbridge_season_july1(now)
        prev_july1 = current_july1.replace(year=current_july1.year - 1)
        prev_may31 = current_july1.replace(month=5, day=31)
        return prev_july1.strftime("%Y-%m-%d"), prev_may31.strftime("%Y-%m-%d")
    days = {
        "Last 3 months": 90,
        "Last 6 months": 182,
        "Last 1 year": 365,
        "Last 2 years": 365 * 2,
        "Last 3 years": 365 * 3,
        "Last 4 years": 365 * 4,
        "Last 5 years": 365 * 5,
    }.get(date_range_choice)
    if days is None:
        return None, None
    return (now - timedelta(days=days)).strftime("%Y-%m-%d"), None


# -------------------------------
# Filtering
# -------------------------------
def filter_valid_percentages(df: pl.DataFrame) -> pl.DataFrame:
    """Drop rows with invalid percentage values (<0 or >100)."""
    if df.is_empty():
        return df

    pct_cols = [
        column
        for column in (
            "Pct_Used",
            "Club_Scratch_Pct",
            "Club_Handicap_Pct",
            "National_Scratch_Pct",
            "National_Handicap_Pct",
        )
        if column in df.columns
    ]
    if not pct_cols:
        return df

    valid_expr = pl.lit(True)
    for col_name in pct_cols:
        col = pl.col(col_name).cast(pl.Float64, strict=False)
        valid_expr = valid_expr & (col.is_null() | ((col >= 0.0) & (col <= 100.0)))

    return df.filter(valid_expr)


def filter_score_available(df: pl.DataFrame, use_handicap: bool) -> pl.DataFrame:
    """Keep rows that contain the requested category and are not unresolved."""
    status_column = (
        "handicap_score_status" if use_handicap else "scratch_score_status"
    )
    if df.is_empty():
        return df
    category = "Handicap" if use_handicap else "Scratch"
    national_column = f"National_{category}_Pct"
    club_column = f"Club_{category}_Pct"
    predicates = []
    if {national_column, club_column}.issubset(df.columns):
        predicates.append(
            pl.coalesce(pl.col(national_column), pl.col(club_column)).is_not_null()
        )
    if status_column in df.columns:
        predicates.append(
            pl.col(status_column).is_null()
            | (pl.col(status_column).cast(pl.Utf8) != "unresolved")
        )
    if not predicates:
        return df
    return df.filter(
        pl.all_horizontal(predicates)
    )


def score_provenance_counts(df: pl.DataFrame) -> Dict[str, Any]:
    """Compact score-source diagnostics for API/UI metadata."""
    if df.is_empty():
        return {
            "official_rows": 0,
            "provisional_rows": 0,
            "unresolved_rows": 0,
            "provisional_scratch_rows": 0,
            "provisional_handicap_rows": 0,
            "unresolved_scratch_rows": 0,
            "unresolved_handicap_rows": 0,
            "club_scratch_rows": 0,
            "club_handicap_rows": 0,
            "national_scratch_rows": 0,
            "national_handicap_rows": 0,
            "score_sources": {},
            "scoring_modes": {},
        }

    def _count(column: str, value: str) -> int:
        if column not in df.columns:
            return 0
        return df.filter(pl.col(column).cast(pl.Utf8) == value).height

    def _available(column: str) -> int:
        if column not in df.columns:
            return 0
        return df.filter(pl.col(column).is_not_null()).height

    scoring_modes = {}
    if "Scoring_Mode" in df.columns:
        scoring_modes = {
            str(row["Scoring_Mode"]): int(row["len"])
            for row in df.group_by("Scoring_Mode").len().to_dicts()
        }
    score_sources = {}
    if "score_source" in df.columns:
        score_sources = {
            str(row["score_source"]): int(row["len"])
            for row in df.group_by("score_source").len().to_dicts()
        }

    return {
        "official_rows": _count("score_status", "official"),
        "provisional_rows": _count("score_status", "provisional"),
        "unresolved_rows": _count("score_status", "unresolved"),
        "provisional_scratch_rows": _count(
            "scratch_score_status", "provisional"
        ),
        "provisional_handicap_rows": _count(
            "handicap_score_status", "provisional"
        ),
        "unresolved_scratch_rows": _count(
            "scratch_score_status", "unresolved"
        ),
        "unresolved_handicap_rows": _count(
            "handicap_score_status", "unresolved"
        ),
        "club_scratch_rows": _available("Club_Scratch_Pct"),
        "club_handicap_rows": _available("Club_Handicap_Pct"),
        "national_scratch_rows": _available("National_Scratch_Pct"),
        "national_handicap_rows": _available("National_Handicap_Pct"),
        "score_sources": score_sources,
        "scoring_modes": scoring_modes,
    }


def club_match(results_df: pl.DataFrame, club: Optional[str]) -> Optional[Dict[str, Any]]:
    """Which clubs a club filter takes, for the filter itself and for the answer. None: no filter.

    Looks at all clubs of the dataset, so a club without games in the chosen series or dates gives an
    empty list and not another club.
    """
    token = (club or "").strip()
    if not token or results_df.is_empty() or "club_name" not in results_df.columns:
        return None
    if token.isdigit():
        return {"match": "code", "clubs": [token]}
    names = results_df.select(pl.col("club_name").cast(pl.Utf8).drop_nulls().unique()).to_series().to_list()
    match, clubs = match_club_names(names, token)
    return {"match": match, "clubs": clubs}


def club_note(results_df: pl.DataFrame, club: Optional[str], most: int = 20) -> Optional[Dict[str, Any]]:
    """``club_match`` for an answer: how the clubs were found, how many, and the first names."""
    found = club_match(results_df, club)
    return found and {"match": found["match"], "count": len(found["clubs"]), "clubs": found["clubs"][:most]}


def filter_results(
    results_df: pl.DataFrame,
    *,
    series_id: Optional[int | str] = None,
    tournament: Optional[str] = None,
    tournament_contains: Optional[str] = None,
    club: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> pl.DataFrame:
    """Pre-ranking filters for tournament, series, club, and date."""
    if tournament and tournament_contains:
        raise ValueError(
            "Pass either tournament or tournament_contains, not both"
        )
    clubs = club_match(results_df, club)
    df = results_df
    normalized_series_id = resolve_series_id(series_id)
    if normalized_series_id is not None and "series_id" in df.columns:
        df = df.filter(
            pl.col("series_id").cast(pl.Int64, strict=False) == normalized_series_id
        )
    if tournament or tournament_contains:
        if "tournament_name" not in df.columns:
            raise ValueError("Persisted results do not contain tournament_name")
        tournament_names = pl.col("tournament_name").cast(pl.Utf8)
        if tournament:
            df = df.filter(tournament_names == tournament.strip())
        else:
            df = filter_normalized_substring(
                df,
                column="tournament_name",
                query=tournament_contains,
            )
    if club and club.strip().isdigit() and not df.is_empty():
        if "club_code" not in df.columns:
            raise ValueError("Persisted results do not contain club_code")
        df = df.filter(
            pl.col("club_code").cast(pl.Utf8).str.strip_chars().str.strip_chars_start("0")
            == (club.strip().lstrip("0") or "0")
        )
    elif clubs is not None:
        df = df.filter(pl.col("club_name").cast(pl.Utf8).is_in(clubs["clubs"]))
    if (date_from or date_to) and not df.is_empty() and "date" in df.columns:
        session_day = pl.col("date").cast(pl.Utf8).str.slice(0, 10)
        if date_from:
            df = df.filter(session_day >= date_from)
        if date_to:
            df = df.filter(session_day <= date_to)
    return df


def list_tournaments(
    *,
    club: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    contains: Optional[str] = None,
    limit: int = 500,
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> Dict[str, Any]:
    """Discover canonical tournament names after optional club/date filters."""
    results_df, meta = load_results(api_key, fetch_iv)
    results_df = filter_valid_percentages(results_df)
    clubs_taken = club_note(results_df, club)
    results_df = filter_results(
        results_df,
        club=club,
        date_from=date_from,
        date_to=date_to,
    )
    if "tournament_name" not in results_df.columns:
        raise ValueError("Persisted results do not contain tournament_name")
    if contains:
        results_df = filter_normalized_substring(
            results_df,
            column="tournament_name",
            query=contains,
        )
    grouping = ["tournament_name"]
    if "series_id" in results_df.columns:
        grouping.append("series_id")
    rows = (
        results_df.group_by(grouping)
        .agg(
            pl.len().alias("result_rows"),
            pl.col("date").cast(pl.Utf8).str.slice(0, 10).min().alias("date_min"),
            pl.col("date").cast(pl.Utf8).str.slice(0, 10).max().alias("date_max"),
            pl.col("club_name").n_unique().alias("club_count"),
        )
        .sort(["date_max", "tournament_name"], descending=[True, False])
        .head(limit)
        .to_dicts()
    )
    return {
        "tournaments": rows,
        "count": len(rows),
        "club": club,
        "club_match": clubs_taken,
        "date_from": date_from,
        "date_to": date_to,
        "contains": contains,
        "dataset_built_at": meta.get("built_at"),
    }


# -------------------------------
# Favorites leaderboard
# -------------------------------
_FFBRIDGE_FAVORITES: dict | None = None


def _ffbridge_favorites() -> dict:
    global _FFBRIDGE_FAVORITES
    if _FFBRIDGE_FAVORITES is None:
        _FFBRIDGE_FAVORITES = load_favorites("ffbridge")
    return _FFBRIDGE_FAVORITES


def ffbridge_favorites_meta(
    *,
    rating_type: str,
    score: str,
    top_n: int,
    min_games: int,
    prior_sessions: int,
) -> dict:
    use_handicap = score == "Handicap"
    kind = "handicap" if use_handicap else "scratch"
    if rating_type == "Players":
        elo_col = "HC_Player_Elo" if use_handicap else "Player_Elo"
    else:
        elo_col = "HC_Pair_Elo" if use_handicap else "Pair_Elo"
    pct_expr = (
        "COALESCE(National_Handicap_Pct, Club_Handicap_Pct)"
        if use_handicap
        else "COALESCE(National_Scratch_Pct, Club_Scratch_Pct)"
    )
    return {
        "Top_N": int(top_n),
        "Min_Games": int(min_games),
        "Prior_Sessions": int(prior_sessions),
        "Rating_Type": rating_type,
        "Elo_Kind": kind,
        "Elo_Col_Name": elo_col,
        "Title_Col_Name": "Scratch_Title" if use_handicap else "Title",
        "Pct_Col": "handicap_percentage" if use_handicap else "scratch_percentage",
        "Pair_Elo_Col": "handicap_pair_elo" if use_handicap else "scratch_pair_elo",
        "Pct_Expr": pct_expr,
    }


def _drop_prior_anchor(result: pl.DataFrame) -> tuple[pl.DataFrame, Optional[float]]:
    if result.is_empty() or "_prior_anchor" not in result.columns:
        return result, None
    val = result["_prior_anchor"][0]
    prior_anchor = float(val) if val is not None else None
    return result.drop("_prior_anchor"), prior_anchor


def _attach_foresight_columns(
    leaderboard: pl.DataFrame,
    foresight_df: Optional[pl.DataFrame],
    *,
    id_column: str,
    elo_column: str,
) -> pl.DataFrame:
    """Add the foresight z-scores, banding peers by the full leaderboard's Elo."""
    if foresight_df is None or leaderboard.is_empty():
        return leaderboard
    return attach_foresight(
        leaderboard, foresight_df, id_column=id_column, elo_column=elo_column
    )


def run_top_players_favorite(
    results_df: pl.DataFrame,
    top_n: int,
    min_games: int = 5,
    use_handicap: bool = False,
    prior_sessions: int = 0,
    quality_df: Optional[pl.DataFrame] = None,
    foresight_df: Optional[pl.DataFrame] = None,
) -> Tuple[pl.DataFrame, str, Optional[float]]:
    """Run the Top_Players favorite against session-level ``self``.

    ``foresight_df`` (load_foresight_stats) adds the foresight z-score columns.
    """
    if results_df.is_empty():
        return results_df, "", None
    meta = ffbridge_favorites_meta(
        rating_type="Players",
        score="Handicap" if use_handicap else "Scratch",
        top_n=max(int(top_n), int(results_df.height)),
        min_games=min_games,
        prior_sessions=prior_sessions,
    )
    con = duckdb.connect(
        config={"enable_external_access": "false", "threads": DUCKDB_THREADS}
    )
    try:
        con.register("self", results_df)
        register_clone_ratings(
            con,
            compute_clone_ratings(
                results_df,
                score="Handicap" if use_handicap else "Scratch",
            ),
        )
        result, sql = run_favorite(con, _ffbridge_favorites(), "Top_Players", meta)
    finally:
        con.close()
    result, prior_anchor = _drop_prior_anchor(result)
    result = _attach_quality_sidecar(
        result,
        quality_df,
        leaderboard_id="Player_ID",
        quality_id="player_id",
    )
    result = _attach_foresight_columns(
        result, foresight_df, id_column="Player_ID", elo_column=meta["Elo_Col_Name"]
    )
    return result.head(top_n), sql, prior_anchor


def run_top_pairs_favorite(
    results_df: pl.DataFrame,
    top_n: int,
    min_games: int = 5,
    use_handicap: bool = False,
    prior_sessions: int = 0,
    quality_df: Optional[pl.DataFrame] = None,
    foresight_df: Optional[pl.DataFrame] = None,
) -> Tuple[pl.DataFrame, str, Optional[float]]:
    """Run the Top_Pairs favorite against session-level ``self``.

    ``foresight_df`` (load_foresight_stats) adds the foresight z-score columns.
    """
    if results_df.is_empty():
        return results_df, "", None
    meta = ffbridge_favorites_meta(
        rating_type="Pairs",
        score="Handicap" if use_handicap else "Scratch",
        top_n=max(int(top_n), int(results_df.height)),
        min_games=min_games,
        prior_sessions=prior_sessions,
    )
    con = duckdb.connect(
        config={"enable_external_access": "false", "threads": DUCKDB_THREADS}
    )
    try:
        con.register("self", results_df)
        result, sql = run_favorite(con, _ffbridge_favorites(), "Top_Pairs", meta)
    finally:
        con.close()
    result, prior_anchor = _drop_prior_anchor(result)
    result = _attach_quality_sidecar(
        result,
        quality_df,
        leaderboard_id="Pair_ID",
        quality_id="pair_id",
    )
    result = _attach_foresight_columns(
        result, foresight_df, id_column="Pair_ID", elo_column=meta["Elo_Col_Name"]
    )
    return result.head(top_n), sql, prior_anchor


# -------------------------------
# One-call report (used by the MCP server)
# -------------------------------
def _serialized_latest_report(function):
    """Single-flight identical reports and protect DuckDB's default connection."""
    lock = threading.Lock()
    missing = object()
    cached_key: Any = missing
    cached_value: Any = None

    @wraps(function)
    def wrapped(*args, **kwargs):
        nonlocal cached_key, cached_value
        api_key = kwargs.get("api_key") or default_api_key()
        fetch_iv = kwargs.get("fetch_iv", True)
        dataset_key = resolve_elo_cache_key(api_key, fetch_iv)
        source_paths: List[pathlib.Path] = []
        if dataset_key is not None:
            results_path, _players_path, meta_path = elo_cache_paths(dataset_key)
            source_paths.extend((results_path, meta_path))
        source_paths.extend(
            (
                QUALITY_BOARDS_PATH,
                QUALITY_PLAYERS_PATH,
                QUALITY_PAIRS_PATH,
                QUALITY_METADATA_PATH,
                _shadow_ratings_path(),
            )
        )
        source_signature = tuple(
            (str(path), path.stat().st_mtime_ns)
            for path in source_paths
            if path.exists()
        )
        call_key = (
            args,
            tuple(sorted(kwargs.items())),
            source_signature,
        )
        with lock:
            if cached_key == call_key:
                return cached_value
            value = function(*args, **kwargs)
            cached_key = call_key
            cached_value = value
            return value

    return wrapped


def _shadow_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("DATA_ROOT") or (pathlib.Path(__file__).resolve().parent / "data"))


def _shadow_ratings_path() -> pathlib.Path:
    """The replay robots' ratings.json, part of the leaderboard's cache key so a replay-only update shows at once."""
    return ffbridge_shadows.acbl_shadows.data_dir(_shadow_root()) / "ratings.json"


def _shadow_ratings() -> Optional[dict]:
    return ffbridge_shadows.load_ratings(_shadow_root())


@_serialized_latest_report
def run_leaderboard_report(
    *,
    rating: str = "Players",
    score: str = "Scratch",
    top_n: int = DEFAULT_TOP_N,
    min_games: int = DEFAULT_MIN_GAMES,
    prior_sessions: int = DEFAULT_PRIOR_SESSIONS,
    series_id: Optional[int | str] = None,
    tournament: Optional[str] = None,
    tournament_contains: Optional[str] = None,
    club: Optional[str] = None,
    player_name: Optional[str] = None,
    player_number: Optional[str] = None,
    date_range: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_descending: Optional[bool] = None,
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
    foresight: bool = False,
    replays: str = "",
) -> Dict[str, Any]:
    """Full pipeline: load parquet -> filter -> aggregate -> leaderboard SQL.

    ``replays`` (comma-separated short names, e.g. MortyAI) places replay robots on the scratch Players list
    (ffbridge_shadows); real rows are unchanged.

    ``foresight`` adds the foresight z-score columns (foresight.py).

    Mirrors the Streamlit app's report path (percentage filter, sidebar
    filters, ARG_MAX aggregation, Bayesian shrinkage). Explicit
    ``date_from``/``date_to`` override a named ``date_range``.
    """
    if rating not in ("Players", "Pairs"):
        raise ValueError(f"rating must be 'Players' or 'Pairs', got {rating!r}")
    if score not in ("Scratch", "Handicap"):
        raise ValueError(f"score must be 'Scratch' or 'Handicap', got {score!r}")
    use_handicap = score == "Handicap"

    if date_range and not (date_from or date_to):
        if date_range not in DATE_RANGE_OPTIONS:
            raise ValueError(
                f"Unknown date_range {date_range!r}; valid: {list(DATE_RANGE_OPTIONS)}"
            )
        date_from, date_to = date_range_bounds(date_range)

    normalized_series_id = resolve_series_id(series_id)
    results_df, meta = load_results(api_key, fetch_iv)
    results_df = filter_valid_percentages(results_df)
    clubs_taken = club_note(results_df, club)
    results_df = filter_results(
        results_df,
        series_id=normalized_series_id,
        tournament=tournament,
        tournament_contains=tournament_contains,
        club=club,
        date_from=date_from,
        date_to=date_to,
    )
    provenance = score_provenance_counts(results_df)
    results_df = filter_score_available(results_df, use_handicap)
    has_population_filter = any(
        value is not None and str(value).strip()
        for value in (
            normalized_series_id,
            tournament,
            tournament_contains,
            club,
            date_from,
            date_to,
        )
    )
    quality_players, quality_pairs, quality_status = load_report_quality_sidecars(
        results_df, has_population_filter=has_population_filter
    )
    foresight_players, foresight_pairs, foresight_status = (
        load_foresight_stats(results_df, has_population_filter=has_population_filter)
        if foresight
        else (None, None, {})
    )

    name_token = (player_name or "").strip()
    number_token = (player_number or "").strip()
    sort_spec = leaderboard_sort_spec(sort_by, sort_descending)
    rank_window = report_rank_window(
        top_n,
        results_df.height,
        player_name=name_token,
        player_number=number_token,
        full_population=sort_spec is not None,
    )
    if rating == "Players":
        table, sql, prior_anchor = run_top_players_favorite(
            results_df, rank_window, min_games,
            use_handicap=use_handicap, prior_sessions=prior_sessions,
            quality_df=quality_players, foresight_df=foresight_players,
        )
    else:
        table, sql, prior_anchor = run_top_pairs_favorite(
            results_df, rank_window, min_games,
            use_handicap=use_handicap, prior_sessions=prior_sessions,
            quality_df=quality_pairs, foresight_df=foresight_pairs,
        )
    del sql

    table = filter_ffbridge_leaderboard(
        table,
        rating_type=rating,
        player_name=name_token,
        player_number=number_token,
    )
    table = order_leaderboard(table, sort_by, sort_descending)
    if table.height > top_n:
        table = table.head(top_n)
    replay_ids = ffbridge_shadows.parse_ids(replays)
    shadow_ratings = _shadow_ratings() if replay_ids else None
    replay_note = ffbridge_shadows.note_for(
        replay_ids, rating_type=rating, use_handicap=use_handicap,
        identity_search=bool(name_token or number_token), ratings=shadow_ratings,
    )
    replay_infos: list = []
    if replay_ids and replay_note is None and sort_spec is None:
        table, replay_infos = ffbridge_shadows.shadow_rows(
            table, shadow_ratings, replay_ids, top_n, "Player_Elo", prior_anchor, prior_sessions,
        )
    elif replay_ids and replay_note is None:
        replay_note = "Replay robots are placed on the Elo ranking only, not on other sorts."

    return {
        "rows": table.to_dicts() if not table.is_empty() else [],
        "replay_robots": {
            "requested": [ffbridge_shadows.SHADOW_ROBOTS[i]["short"] for i in replay_ids],
            "applied": bool(replay_infos),
            "robots": replay_infos,
            "note": replay_note,
            "caveats": ffbridge_shadows.CAVEATS if replay_ids else [],
        },
        "rating": rating,
        "score": score,
        "top_n": top_n,
        "sort_by": None if sort_spec is None else sort_spec[0],
        "sort_descending": None if sort_spec is None else sort_spec[1],
        "min_games": min_games,
        "prior_sessions": prior_sessions,
        "prior_anchor": prior_anchor,
        "series_id": normalized_series_id,
        "series_name": (
            None if normalized_series_id is None else SERIES_NAMES[normalized_series_id]
        ),
        "tournament": (tournament or "").strip() or None,
        "tournament_contains": (tournament_contains or "").strip() or None,
        "club": club,
        "club_match": clubs_taken,
        "player_name": name_token or None,
        "player_number": number_token or None,
        "date_from": date_from,
        "date_to": date_to,
        "filtered_result_rows": results_df.height,
        "dataset_built_at": meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
        "score_provenance": provenance,
        "results_links": ffbridge_results_link_status(results_df),
        "quality": compact_quality_status(quality_status),
        "quality_status": quality_status["status"],
        "quality_cutoff": quality_status.get("cutoff"),
        "quality_metric_definitions": QUALITY_METRIC_DEFINITIONS,
        "foresight": {
            "applied": bool(foresight),
            "status": foresight_status,
            "metric_definitions": FORESIGHT_METRIC_DEFINITIONS if foresight else {},
        },
    }


DEFAULT_ELO_SQL_LIMIT = 200
MAX_ELO_SQL_LIMIT = 5000


def list_favorites(favorite_id: str | None = None) -> Dict[str, Any]:
    payload = _ffbridge_favorites()
    items = flatten_favorites(payload)
    wanted = (favorite_id or "").strip()
    if wanted:
        items = [item for item in items if item["id"] == wanted]
        if not items:
            items = [
                item
                for item in LEADERBOARD_SORT_FAVORITES
                if item["id"] == wanted or item["title"] == wanted
            ]
        if not items:
            raise KeyError(f"Unknown favorite id {wanted!r}")
    else:
        items = [*items, *LEADERBOARD_SORT_FAVORITES]
    return {"organization": "ffbridge", "count": len(items), "favorites": items}


def run_elo_sql(
    sql: str,
    *,
    rating: str = "Players",
    score: str = "Scratch",
    top_n: int = DEFAULT_TOP_N,
    min_games: int = DEFAULT_MIN_GAMES,
    prior_sessions: int = DEFAULT_PRIOR_SESSIONS,
    series_id: Optional[int | str] = None,
    tournament: Optional[str] = None,
    tournament_contains: Optional[str] = None,
    club: Optional[str] = None,
    date_range: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
    limit: int = DEFAULT_ELO_SQL_LIMIT,
) -> Dict[str, Any]:
    """Run SELECT/WITH against filtered session rows registered as ``self``."""
    if rating not in ("Players", "Pairs"):
        raise ValueError(f"rating must be 'Players' or 'Pairs', got {rating!r}")
    if score not in ("Scratch", "Handicap"):
        raise ValueError(f"score must be 'Scratch' or 'Handicap', got {score!r}")
    cleaned = _require_select_sql(sql)
    if date_range and not (date_from or date_to):
        if date_range not in DATE_RANGE_OPTIONS:
            raise ValueError(
                f"Unknown date_range {date_range!r}; valid: {list(DATE_RANGE_OPTIONS)}"
            )
        date_from, date_to = date_range_bounds(date_range)
    use_handicap = score == "Handicap"
    normalized_series_id = resolve_series_id(series_id)
    results_df, dataset_meta = load_results(api_key, fetch_iv)
    results_df = filter_valid_percentages(results_df)
    clubs_taken = club_note(results_df, club)
    results_df = filter_results(
        results_df,
        series_id=normalized_series_id,
        tournament=tournament,
        tournament_contains=tournament_contains,
        club=club,
        date_from=date_from,
        date_to=date_to,
    )
    results_df = filter_score_available(results_df, use_handicap)
    fav_meta = ffbridge_favorites_meta(
        rating_type=rating,
        score=score,
        top_n=top_n,
        min_games=min_games,
        prior_sessions=prior_sessions,
    )
    row_limit = min(max(int(limit), 1), MAX_ELO_SQL_LIMIT)
    con = duckdb.connect(
        config={"enable_external_access": "false", "threads": DUCKDB_THREADS}
    )
    try:
        con.register("self", results_df)
        if results_df.is_empty():
            register_clone_ratings(con, empty_clone_ratings())
        else:
            register_clone_ratings(
                con,
                compute_clone_ratings(results_df, score=score),
            )
        with sql_time_limit(con):
            table, generated_sql = run_sql(con, cleaned, fav_meta, max_rows=row_limit)
    except duckdb.Error as exc:
        raise ValueError(str(exc)) from exc
    finally:
        con.close()
    truncated = table.height > row_limit
    if truncated:
        table = table.head(row_limit)
    if "_prior_anchor" in table.columns:
        table, _anchor = _drop_prior_anchor(table)
    return {
        "rows": table.to_dicts() if not table.is_empty() else [],
        "generated_sql": generated_sql,
        "row_count": table.height,
        "truncated": truncated,
        "rating": rating,
        "score": score,
        "filtered_result_rows": results_df.height,
        "club_match": clubs_taken,
        "dataset_built_at": dataset_meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
    }


_PLAYER_HISTORY_COLUMNS = (
    "date", "tournament_id", "tournament_name", "club_name", "pair_id", "pair_name",
    "player1_id", "player1_name", "player2_id", "player2_name",
    "Club_Scratch_Pct", "Club_Handicap_Pct",
    "National_Scratch_Pct", "National_Handicap_Pct",
    "Club_Scratch_Rank", "Club_Handicap_Rank",
    "National_Scratch_Rank", "National_Handicap_Rank",
    "Theoretical_Rank",
    "Pct_Used", "Score_Source", "Scoring_Mode", "iv_bonus",
    "score_source", "score_status", "scratch_score_status",
    "handicap_score_status", "score_source_url",
    "player1_scratch_elo_after", "player2_scratch_elo_after",
    "player1_handicap_elo_after", "player2_handicap_elo_after",
    "Results_URL",
)
_SQL_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|COPY|PRAGMA|ATTACH|DETACH|"
    r"EXPORT|IMPORT|INSTALL|LOAD|CALL|SET|RESET|VACUUM|CHECKPOINT)\b",
    re.IGNORECASE,
)
DEFAULT_HISTORY_SQL_LIMIT = 50
MAX_HISTORY_SQL_LIMIT = 200
CLUB_BOARD_RESULTS_TABLE = "club_board_results"
CLUB_BOARD_RESULTS_FILENAME = "ffbridge_club_board_results_augmented.parquet"
_SQL_VALUES_LITERALS = re.compile(r"\bVALUES\s*\(", re.IGNORECASE)
_SQL_TABLE_NAME = re.compile(
    rf"\b{re.escape(CLUB_BOARD_RESULTS_TABLE)}\b", re.IGNORECASE
)


def resolve_club_board_results_path() -> Optional[pathlib.Path]:
    env_path = (os.environ.get("FFBRIDGE_STATS_CLUB_BOARD_RESULTS") or "").strip()
    candidates = [pathlib.Path(env_path)] if env_path else []
    for root in (
        os.environ.get("BRIDGESTATS_EXTRA_DATA_DIR"),
        os.environ.get("BRIDGESTATS_FFBRIDGE_DATA_DIR"),
        "/data/ffbridge",
        "/app/extra-data",
        "/app/data",
    ):
        if root:
            candidates.append(pathlib.Path(root) / CLUB_BOARD_RESULTS_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _require_select_sql(sql: str) -> str:
    cleaned = (sql or "").strip().rstrip(";")
    if not cleaned:
        raise ValueError("sql is required")
    if _SQL_FORBIDDEN.search(cleaned):
        raise ValueError("Only SELECT/WITH queries against table self are allowed")
    if _SQL_VALUES_LITERALS.search(cleaned):
        raise ValueError(
            "Do not embed previous rows with VALUES. Rewrite the previous "
            f"SELECT and JOIN {CLUB_BOARD_RESULTS_TABLE}."
        )
    head = cleaned.split(None, 1)[0].upper()
    if head not in {"SELECT", "WITH"}:
        raise ValueError("Only SELECT/WITH queries against table self are allowed")
    return cleaned


def _stats_api_base_url() -> str:
    return (
        os.environ.get("FFBRIDGE_STATS_API_BASE_URL")
        or os.environ.get("BRIDGESTATS_FFBRIDGE_API_BASE_URL")
        or "http://bridgestats-ffbridge:8525"
    ).rstrip("/")


def _run_history_sql_via_stats(
    sql: str,
    sessions: pl.DataFrame,
    *,
    player_id: str,
    score: str,
    limit: int,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    import requests

    url = f"{_stats_api_base_url()}/ffbridge-stats/sql"
    try:
        response = requests.post(
            url,
            json={
                "sql": sql,
                "source": CLUB_BOARD_RESULTS_TABLE,
                "limit": limit,
                "tables": {"self": sessions.to_dicts()},
            },
            timeout=120,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ValueError(
            f"{CLUB_BOARD_RESULTS_TABLE} is not mounted on Elo and the stats "
            f"API at {url} failed: {exc}"
        ) from exc
    payload = response.json()
    if not isinstance(payload, dict) or "rows" not in payload:
        raise ValueError(f"{CLUB_BOARD_RESULTS_TABLE} stats API returned no rows")
    rows = payload["rows"]
    if not isinstance(rows, list):
        raise ValueError(f"{CLUB_BOARD_RESULTS_TABLE} stats API returned invalid rows")
    return {
        "player_id": player_id,
        "score": score,
        "sql": sql,
        "rows": rows,
        "row_count": len(rows),
        "truncated": bool(payload.get("truncated")),
        "total_sessions": sessions.height,
        "dataset_built_at": meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
        "joined_via": "ffbridge-stats",
    }


# Keep in sync with bridgestats-ffbridge bridgestatslib. A rebuilt club file
# stores a compass letter in Declarer and overtrick text in Result.
_DECLARER_PLAYER_SQL = (
    "CASE WHEN CAST(Declarer AS VARCHAR) IN ('N', 'E', 'S', 'W', 'O', '-', '') "
    "OR Declarer IS NULL THEN CASE REPLACE(CAST(Declarer_Direction AS VARCHAR), 'O', 'W') "
    "WHEN 'N' THEN CAST(Player_ID_N AS VARCHAR) "
    "WHEN 'E' THEN CAST(Player_ID_E AS VARCHAR) "
    "WHEN 'S' THEN CAST(Player_ID_S AS VARCHAR) "
    "WHEN 'W' THEN CAST(Player_ID_W AS VARCHAR) "
    "ELSE CAST(Declarer AS VARCHAR) END "
    "ELSE CAST(Declarer AS VARCHAR) END"
)
_RESULT_OVERTRICK_SQL = (
    "CASE WHEN Result IS NULL OR TRIM(CAST(Result AS VARCHAR)) "
    "IN ('', '=', '0', '+0', '-0', '-') THEN 0 "
    "ELSE TRY_CAST(REPLACE(TRIM(CAST(Result AS VARCHAR)), '+', '') AS INTEGER) END"
)


def _club_board_results_view_sql(escaped: str, schema_names: set, sql: str) -> str:
    replacements = []
    if {
        "Declarer",
        "Declarer_Direction",
        "Player_ID_N",
        "Player_ID_E",
        "Player_ID_S",
        "Player_ID_W",
    }.issubset(schema_names):
        replacements.append(f"{_DECLARER_PLAYER_SQL} AS Declarer")
    if "Result" in schema_names:
        replacements.append(f"{_RESULT_OVERTRICK_SQL} AS Result")
    additions = []
    if re.search(r"\bContract\b", sql, re.IGNORECASE) and "Contract" not in schema_names:
        missing = [
            name
            for name in ("BidLvl", "BidSuit", "Dbl", "Declarer_Direction")
            if name not in schema_names
        ]
        if missing:
            raise ValueError(
                "Contract is not stored and cannot be fabricated; "
                f"missing {', '.join(missing)}"
            )
        additions.append(
            "CASE WHEN BidLvl IS NULL OR BidLvl = 0 THEN 'PASS' "
            "ELSE CAST(BidLvl AS VARCHAR) "
            "|| COALESCE(CAST(BidSuit AS VARCHAR), '') "
            "|| COALESCE(CAST(Dbl AS VARCHAR), '') "
            "|| COALESCE(CAST(Declarer_Direction AS VARCHAR), '') "
            "END AS Contract"
        )
    select = "src.*"
    if replacements:
        select += " REPLACE (" + ", ".join(replacements) + ")"
    if additions:
        select += ", " + ", ".join(additions)
    if replacements or additions:
        return f"SELECT {select} FROM read_parquet('{escaped}') AS src"
    return f"SELECT * FROM read_parquet('{escaped}')"


def _register_club_board_results(connection: duckdb.DuckDBPyConnection, sql: str) -> List[str]:
    """Create the club views when sql names them; the parquet files they read."""
    if not _SQL_TABLE_NAME.search(sql):
        return []
    path = resolve_club_board_results_path()
    if path is None:
        raise FileNotFoundError(CLUB_BOARD_RESULTS_TABLE)
    escaped = str(path).replace("'", "''")
    schema_names = set(pl.read_parquet_schema(str(path)).keys())
    view_sql = _club_board_results_view_sql(escaped, schema_names, sql)
    connection.execute(f"CREATE VIEW {CLUB_BOARD_RESULTS_TABLE} AS {view_sql}")
    recent_games = pathlib.Path(
        r"e:/bridge/data/ffbridge/recent/ffbridge_boards_recent.parquet"
    )
    if recent_games.is_file():
        recent_sql = str(recent_games).replace("'", "''")
        connection.execute(
            "CREATE OR REPLACE VIEW recent_club_games AS "
            f"SELECT * FROM read_parquet('{recent_sql}')"
        )
        return [str(path), str(recent_games)]
    return [str(path)]


def _normalize_history_date(value: Optional[str], *, field: str) -> Optional[str]:
    if value is None or not str(value).strip():
        return None
    token = str(value).strip()[:10]
    try:
        datetime.strptime(token, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field} must be YYYY-MM-DD") from exc
    return token


PLAYER_ID_PATTERN = r"^(?i:(?:lancelot|person|classic|migration|license|ffb):)?\d+$"
PLAYER_ID_ERROR = (
    "player_id must be digits, optionally prefixed with lancelot:, classic:, or license:"
)


def _player_history_frame(
    player_id: Optional[str] = None,
    *,
    score: str = "Scratch",
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> tuple[pl.DataFrame, Dict[str, Any], str, str]:
    """Projected per-session history. Omit player_id for the full field."""
    pid = str(player_id or "").strip()
    if pid and not re.fullmatch(PLAYER_ID_PATTERN, pid):
        raise ValueError(PLAYER_ID_ERROR)
    normalized_score = score.strip().lower()
    if normalized_score not in {"scratch", "handicap"}:
        raise ValueError("score must be either Scratch or Handicap")
    results_df, meta = load_results(api_key, fetch_iv)
    results_df = filter_valid_percentages(results_df)
    if pid:
        stored_ids = stored_ffbridge_player_ids([pid]) or [pid]
        player_expr = (
            pl.col("player1_id").cast(pl.Utf8).is_in(stored_ids)
            | pl.col("player2_id").cast(pl.Utf8).is_in(stored_ids)
        )
        all_sessions = results_df.filter(player_expr)
    else:
        all_sessions = results_df
    category = "Handicap" if normalized_score == "handicap" else "Scratch"
    national_column = f"National_{category}_Pct"
    club_column = f"Club_{category}_Pct"
    all_sessions = all_sessions.with_columns(
        pl.coalesce(pl.col(national_column), pl.col(club_column)).alias("Pct_Used"),
        (
            pl.when(pl.col(national_column).is_not_null())
            .then(pl.lit(national_column))
            .when(pl.col(club_column).is_not_null())
            .then(pl.lit(club_column))
            .otherwise(None)
            .alias("Score_Source")
        ),
    )
    if "group_id" in all_sessions.columns:
        all_sessions = all_sessions.with_columns(ffbridge_results_url_expr())
    else:
        all_sessions = all_sessions.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("Results_URL")
        )
    sessions = all_sessions.select(
        [column for column in _PLAYER_HISTORY_COLUMNS if column in all_sessions.columns]
    )
    return sessions, meta, category, pid


def _apply_history_filters(
    sessions: pl.DataFrame,
    *,
    category: str,
    max_national_rank: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> pl.DataFrame:
    filtered = sessions
    date_from = _normalize_history_date(date_from, field="date_from")
    date_to = _normalize_history_date(date_to, field="date_to")
    if date_from or date_to:
        if "date" not in filtered.columns:
            raise ValueError("history rows have no date column")
        date_key = pl.col("date").cast(pl.Utf8).str.slice(0, 10)
        if date_from:
            filtered = filtered.filter(date_key >= date_from)
        if date_to:
            filtered = filtered.filter(date_key <= date_to)
    if max_national_rank is not None:
        if max_national_rank < 1:
            raise ValueError("max_national_rank must be >= 1")
        rank_column = f"National_{category}_Rank"
        if rank_column not in filtered.columns:
            raise ValueError(f"{rank_column} is not in the history projection")
        filtered = filtered.filter(
            pl.col(rank_column).is_not_null() & (pl.col(rank_column) <= max_national_rank)
        )
    return filtered


DEFAULT_PLAYER_LOOKUP_LIMIT = 10
MAX_PLAYER_LOOKUP_LIMIT = 50


def _index_lookup_helpers():
    helpers = _ffbridge_index_helpers()
    if helpers is None:
        raise FileNotFoundError("Lancelot persons index is unavailable")
    from mlBridge.mlBridgeFFIndexLib import lookup_person, lookup_persons_by_name

    return helpers[1], lookup_person, lookup_persons_by_name


def run_player_lookup(name: str, limit: int = DEFAULT_PLAYER_LOOKUP_LIMIT) -> Dict[str, Any]:
    """Resolve an FFBridge name or number from the local persons index."""
    query = str(name or "").strip()
    if not query:
        raise ValueError("name is required")
    limit = max(1, min(int(limit), MAX_PLAYER_LOOKUP_LIMIT))
    load_persons, lookup_person, lookup_persons_by_name = _index_lookup_helpers()
    persons = load_persons()
    if query.isdigit() or ":" in query:
        person = lookup_person(persons, query)
        rows = [person] if person is not None else []
    else:
        rows = lookup_persons_by_name(persons, query, limit=limit)
    payload_rows = [
        {
            "player_id": str(row["lancelot_person_id"]),
            "classic_person_id": (
                str(row["classic_person_id"])
                if row.get("classic_person_id") is not None
                else None
            ),
            "license_number": (
                str(row["license_number"])
                if row.get("license_number") is not None
                else None
            ),
            "player_name": row.get("display_name"),
            "first_session_date": row.get("first_session_date"),
            "last_session_date": row.get("last_session_date"),
        }
        for row in rows
    ]
    unique = len(payload_rows) == 1
    return {
        "query": query,
        "rows": payload_rows,
        "row_count": len(payload_rows),
        "unique": unique,
        "player_id": payload_rows[0]["player_id"] if unique else None,
    }


def run_player_history(
    player_id: str,
    *,
    limit: int = 100,
    score: str = "Scratch",
    max_national_rank: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> Dict[str, Any]:
    """Return one player's persisted per-session history."""
    sessions, meta, category, pid = _player_history_frame(
        player_id, score=score, api_key=api_key, fetch_iv=fetch_iv
    )
    date_from = _normalize_history_date(date_from, field="date_from")
    date_to = _normalize_history_date(date_to, field="date_to")
    filtered = _apply_history_filters(
        sessions,
        category=category,
        max_national_rank=max_national_rank,
        date_from=date_from,
        date_to=date_to,
    )
    page = filtered.sort("date", descending=True).head(limit)
    return {
        "player_id": pid,
        "score": category,
        "sessions": page.to_dicts(),
        "total_sessions": sessions.height,
        "matched_sessions": filtered.height,
        "max_national_rank": max_national_rank,
        "date_from": date_from,
        "date_to": date_to,
        "results_links": results_url_status(page),
        "dataset_built_at": meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
    }


def player_history_schema(
    player_id: Optional[str] = None,
    *,
    score: str = "Scratch",
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> Dict[str, Any]:
    """Column names and dtypes for one player's history projection (`self`)."""
    sessions, meta, category, pid = _player_history_frame(
        player_id, score=score, api_key=api_key, fetch_iv=fetch_iv
    )
    return {
        "player_id": pid,
        "score": category,
        "table": "self",
        "join_tables": [CLUB_BOARD_RESULTS_TABLE],
        "columns": [
            {"name": name, "dtype": str(dtype)}
            for name, dtype in zip(sessions.columns, sessions.dtypes)
        ],
        "total_sessions": sessions.height,
        "dataset_built_at": meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
    }


def run_player_history_sql(
    player_id: Optional[str],
    sql: str,
    *,
    score: str = "Scratch",
    limit: int = DEFAULT_HISTORY_SQL_LIMIT,
    api_key: Optional[str] = None,
    fetch_iv: bool = True,
) -> Dict[str, Any]:
    """DuckDB SELECT against history registered as table `self`.

    Omit player_id for every pair session. JOIN club_board_results on
    session_id = tournament_id when that parquet is configured. Do not
    paste previous result rows into VALUES.
    """
    if limit < 1 or limit > MAX_HISTORY_SQL_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_HISTORY_SQL_LIMIT}")
    cleaned = _require_select_sql(sql)
    sessions, meta, category, pid = _player_history_frame(
        player_id, score=score, api_key=api_key, fetch_iv=fetch_iv
    )
    if _SQL_TABLE_NAME.search(cleaned) and resolve_club_board_results_path() is None:
        if not pid:
            raise ValueError(
                "Field-wide history SQL cannot JOIN club_board_results "
                "unless that parquet is mounted on Elo"
            )
        return _run_history_sql_via_stats(
            cleaned,
            sessions,
            player_id=pid,
            score=category,
            limit=limit,
            meta=meta,
        )
    connection = duckdb.connect(config={"threads": DUCKDB_THREADS})
    try:
        connection.register("self", sessions)
        files = _register_club_board_results(connection, cleaned)
        # The caller's SQL reads these tables only (as acbl_api_server._get_db_connection): table functions
        # are not statements, so _SQL_FORBIDDEN does not see them. The club views still read their files.
        if files:
            quoted = ", ".join("'" + name.replace("'", "''") + "'" for name in files)
            connection.execute(f"SET allowed_paths=[{quoted}]")
        connection.execute("SET enable_external_access=false")
        connection.execute("SET lock_configuration=true")
        try:
            with sql_time_limit(connection):
                result = connection.sql(cleaned).limit(limit + 1).pl()
        except duckdb.Error as exc:
            raise ValueError(str(exc)) from exc
    finally:
        connection.close()
    truncated = result.height > limit
    if truncated:
        result = result.head(limit)
    return {
        "player_id": pid,
        "score": category,
        "sql": cleaned,
        "rows": result.to_dicts(),
        "row_count": result.height,
        "truncated": truncated,
        "total_sessions": sessions.height,
        "dataset_built_at": meta.get("built_at"),
        "dataset_schema_version": ELO_DATASET_SCHEMA_VERSION,
    }
