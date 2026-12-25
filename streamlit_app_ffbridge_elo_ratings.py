# streamlit_app_ffbridge_elo.py
#
# streamlit==1.59.2 (see requirements.txt). Older 1.53.x segfaulted on Linux
# remounts; confirm AgGrid still paints (historical blank-frame risk >=1.56).
#
"""
FFBridge Elo Ratings - Unified Streamlit Application

This app fetches duplicate bridge tournament results from FFBridge and calculates
Elo ratings based on percentage scores.

Supports both:
- Classic API (api.ffbridge.fr) - requires authentication
- Lancelot API (api-lancelot.ffbridge.fr) - public access
"""

import json
import math
import os

# Prevent Intel Fortran runtime (libifcoremd.dll / MKL) from installing its own
# Ctrl+C handler that crashes with "forrtl: error (200)".
# Must be set before any numpy/scipy/MKL imports.
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import pathlib
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple, List, Dict, Any

# On Windows, install a process-level console control handler via ctypes
# for immediate clean exit on Ctrl+C. Works from any thread (unlike signal.signal).
if sys.platform == "win32":
    try:
        import ctypes
        _kernel32 = ctypes.windll.kernel32
        _CTRL_C_EVENT = 0
        _CTRL_BREAK_EVENT = 1
        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
        def _console_ctrl_handler(event):
            if event in (_CTRL_C_EVENT, _CTRL_BREAK_EVENT):
                os._exit(0)
            return False
        _kernel32.SetConsoleCtrlHandler(_console_ctrl_handler, True)
    except (AttributeError, OSError) as exc:
        sys.stderr.write(f"[ffbridge] console ctrl handler setup skipped: {exc}\n")

import pandas as pd
import polars as pl
import requests
import streamlit as st
from streamlit_scroll import scroll_to_here
import duckdb

from streamlitlib.streamlitlib import (
    ShowDataFrameTable,
    _ranking_row_click_jscode,
    clear_row_click_hourglass,
    create_pdf,
    widen_scrollbars,
)
from st_aggrid import (
    GridOptionsBuilder,
    AgGrid,
    ColumnsAutoSizeMode,
    AgGridTheme,
    DataReturnMode,
    JsCode,
)

# Import common Elo utilities (shared with ACBL app)
from foresight import FORESIGHT_CHECKBOX_HELP, foresight_caption
from elo_faq import FAQ_LINK, faq_requested, render_faq_page, render_rank_note
from elo_common import (
    DEFAULT_ELO,
    K_FACTOR,
    ffbridge_k_factor,
    AGGRID_ROW_HEIGHT,
    AGGRID_HEADER_HEIGHT,
    AGGRID_FOOTER_HEIGHT,
    AGGRID_MAX_DISPLAY_ROWS,
    ASSISTANT_LOGO_URL,
    calculate_expected_score,
    calculate_elo_from_percentage,
    field_strength_scale_from_mean,
    scale_to_chess_range,
    get_elo_title,
    CHESS_DISPLAY_MEAN,
    CHESS_DISPLAY_SD,
    apply_aggrid_sort_model,
    apply_app_theme,
    apply_sort_model_to_grid_options,
    calculate_aggrid_height,
    coerce_int,
    coerce_numeric_columns,
    current_leaderboard_sort,
    default_leaderboard_sort_model,
    LEADERBOARD_SORT_MODEL_KEY,
    NUMERIC_NULLS_LAST_COMPARATOR_JS,
    init_url_params_to_state,
    split_player_query,
    leaderboard_aggrid_viewport_height,
    LEADERBOARD_PAGE_SIZE,
    LEADERBOARD_ROW_HEIGHT,
    remember_leaderboard_sort,
    render_app_footer,
    footer_streamlit_app_diagnostics_line,
    get_cache_diagnostic_line,
    replace_file,
    sync_state_to_url_params,
)

# Import FFBridge-specific utilities
from elo_ffbridge_common import dedupe_session_pair_results, normalize_series_id
from elo_filter_common import filter_ffbridge_leaderboard

# Import API adapters
import elo_ffbridge_classic as classic_api
import elo_ffbridge_lancelot as lancelot_api
import ffbridge_display_scale
import ffbridge_shadows
from replay_ui import REPLAY_RANK_COMPARATOR_JS, REPLAY_RANK_FORMATTER_JS, REPLAY_ROW_STYLE_JS

# Headless report core exposed through the Elo API and MortyBridgeMCP: persisted-parquet cache
# resolution, date ranges, percentage filter, and the leaderboard SQL live in
# ffbridge_report_service (single source of truth for ranking logic).
from ffbridge_report_service import (
    DATE_RANGE_OPTIONS as _DATE_RANGE_OPTIONS,
    ELO_CACHE_DIR as _FFBRIDGE_ELO_CACHE_DIR,
    date_range_bounds as _date_range_bounds,
    elo_cache_key as _elo_cache_key,
    elo_cache_paths as _elo_cache_paths,
    elo_pair_cache_path as _elo_pair_cache_path,
    filter_score_available as _filter_score_available,
    filter_valid_percentages as _filter_valid_percentages_ffbridge,
    filter_results as _filter_ffbridge_results,
    ffbridge_results_url_expr as _ffbridge_results_url_expr,
    legacy_elo_cache_keys as _legacy_elo_cache_keys,
    load_filtered_quality_sidecars as _load_filtered_quality_sidecars,
    load_foresight_stats as _load_foresight_stats,
    load_quality_sidecars as _load_quality_sidecars,
    player_metrics_from_results as _player_metrics_from_results,
    resolve_elo_cache_key as _resolve_elo_cache_key,
    run_top_players_favorite,
    run_top_pairs_favorite,
)


# Available API backends
API_BACKENDS = {
    "FFBridge Classic API": classic_api,
    "FFBridge Lancelot API": lancelot_api,
}

# Persisted Elo parquet dir (_FFBRIDGE_ELO_CACHE_DIR) is resolved in
# ffbridge_report_service (FFBRIDGE_CACHE_DIR env, else app dir).

# Console-logging throttle for long tournament replays. Log a heartbeat every N
# tournaments plus a final summary instead of per-tournament spam.
_PROCESSING_LOG_EVERY = max(1, int(os.environ.get("FFBRIDGE_LOG_EVERY", "50")))
_FFBRIDGE_DEBUG = os.environ.get("FFBRIDGE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
_FFBRIDGE_LOAD_DEBUG = (
    os.environ.get("FFBRIDGE_LOAD_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
    or _FFBRIDGE_DEBUG
    or os.environ.get("STREAMLIT_ENV", "").strip().lower() == "production"
)


def _load_debug_cgroup_summary() -> str:
    """Short cgroup memory snippet for load-phase console logs."""
    try:
        used = int(pathlib.Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8"))
        limit_raw = pathlib.Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if limit_raw.isdigit():
            limit = int(limit_raw)
            if limit > 0:
                return f"mem {used / 1024 ** 3:.2f}/{limit / 1024 ** 3:.2f} GB ({100 * used / limit:.0f}%)"
        return f"mem {used / 1024 ** 3:.2f} GB"
    except Exception:
        return "mem n/a"


def _load_debug_log(message: str, *, reset: bool = False) -> None:
    """Timestamped load-phase log line (enabled in production via STREAMLIT_ENV)."""
    if not _FFBRIDGE_LOAD_DEBUG:
        return
    ss = st.session_state
    now = time.perf_counter()
    if reset or "_load_debug_t0" not in ss:
        ss["_load_debug_t0"] = now
        ss["_load_debug_phase_t0"] = now
    phase_s = now - ss["_load_debug_phase_t0"]
    total_s = now - ss["_load_debug_t0"]
    print(
        f"[ffbridge][load] {message} "
        f"(+{phase_s:.1f}s, total {total_s:.1f}s, {_load_debug_cgroup_summary()})",
        flush=True,
    )
    ss["_load_debug_phase_t0"] = now


def _load_debug_log_standalone(message: str, t0: float) -> None:
    """Load log outside Streamlit session state (cache_resource / parquet read)."""
    if not _FFBRIDGE_LOAD_DEBUG:
        return
    elapsed = time.perf_counter() - t0
    print(
        f"[ffbridge][load] {message} "
        f"(+{elapsed:.1f}s, {_load_debug_cgroup_summary()})",
        flush=True,
    )


# -------------------------------
# Helper Functions
# -------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def _bridgeinter_fetch_text(url: str) -> str:
    """
    Fetch a BridgeInterNet page and return a whitespace-normalized text version.
    Cached because this is used only for small, occasional reconciliations.
    """
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    html = resp.text
    # Strip scripts/styles then tags; keep numbers/%/names.
    html = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.IGNORECASE)
    html = re.sub(r"<style[\s\S]*?</style>", " ", html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _bridgeinter_octopus_url(date_yyyy_mm_dd: str, classement_type: str) -> Optional[str]:
    """
    Build BridgeInterNet Octopus URL for a given date.
    Thursday sessions use octopus_j + code joYYMMDD.
    Monday sessions use octopus_l + code loYYMMDD.
    """
    try:
        d = datetime.strptime(date_yyyy_mm_dd, "%Y-%m-%d").date()
    except Exception:
        return None

    yymmdd = d.strftime("%y%m%d")
    # Monday=0, Thursday=3
    if d.weekday() == 3:
        base_path = "octopus_j/resseance_j.php"
        session_code = f"jo{yymmdd}"
    elif d.weekday() == 0:
        base_path = "octopus_l/resseance_l.php"
        session_code = f"lo{yymmdd}"
    else:
        return None

    classement_type = str(classement_type).lower().strip()
    if classement_type not in {"s", "h"}:
        return None

    return f"http://www.bridgeinter.net/{base_path}?v_codeseance={session_code}&v_type_classement={classement_type}"


def _bridgeinter_find_pair_pct(page_text: str, surname1: str, surname2: str) -> Optional[float]:
    """
    Heuristic: find the percentage whose nearby context contains both surnames.
    BridgeInterNet format: "RANK LINE EO/NS SURNAME1 First1 SURNAME2 First2 XX.XX% ..."
    Names appear BEFORE the percentage, so we search primarily in the preceding text.
    """
    t = (page_text or "").upper()
    s1 = (surname1 or "").strip().upper()
    s2 = (surname2 or "").strip().upper()
    if not t or not s1 or not s2:
        return None

    best_match = None
    best_distance = float('inf')
    
    for m in re.finditer(r"(\d{1,2}\.\d{2})%", t):
        # Look primarily BEFORE the percentage (names come before %)
        # Use smaller window: 100 chars before, 20 after
        start = max(0, m.start() - 100)
        end = min(len(t), m.end() + 20)
        ctx = t[start:end]
        
        if s1 in ctx and s2 in ctx:
            # Find how close the surnames are to the percentage
            s1_pos = ctx.rfind(s1)  # Last occurrence before %
            s2_pos = ctx.rfind(s2)
            if s1_pos >= 0 and s2_pos >= 0:
                # Distance from surnames to the percentage
                pct_pos_in_ctx = m.start() - start
                distance = max(pct_pos_in_ctx - s1_pos, pct_pos_in_ctx - s2_pos)
                if distance < best_distance:
                    best_distance = distance
                    try:
                        best_match = float(m.group(1))
                    except (TypeError, ValueError):
                        pass

    return best_match


def _pair_surnames(pair_name: str) -> Tuple[str, str]:
    """
    Extract rough surnames from "First LAST - First LAST".
    Falls back gracefully if format is unexpected.
    """
    if not pair_name:
        return "", ""

    left, right = "", ""
    if " - " in pair_name:
        left, right = pair_name.split(" - ", 1)
    elif "-" in pair_name:
        left, right = pair_name.split("-", 1)
    else:
        parts = pair_name.split()
        if len(parts) >= 2:
            return parts[-1], parts[-1]
        return "", ""

    l = left.strip().split()
    r = right.strip().split()
    return (l[-1] if l else ""), (r[-1] if r else "")


def _ffbridge_webpage_url(tournament_id: str, team_id: str, club_id: str) -> str:
    """Build the public FFBridge "Espace Licenci├⌐" results page URL for a row.

    Pattern:
        https://licencie.ffbridge.fr/#/resultats/simultane/{tournament_id}/details/{team_id}?orgId={club_id}

    Requires all three IDs; returns "" if any is missing.
    """
    tid = str(tournament_id or "").strip()
    teamid = str(team_id or "").strip()
    cid = str(club_id or "").strip()
    if not (tid and teamid and cid):
        return ""
    return f"https://licencie.ffbridge.fr/#/resultats/simultane/{tid}/details/{teamid}?orgId={cid}"


def _ffbridge_api_url(tournament_id: str) -> str:
    """Build the FFBridge Classic API URL for a tournament (dev reference; needs JWT)."""
    tid = str(tournament_id or "").strip()
    if not tid:
        return ""
    return f"https://api.ffbridge.fr/api/v1/simultaneous-tournaments/{tid}"


def _maybe_override_octopus_pct_rows(detail_df: pl.DataFrame, pair_name: str, use_handicap: bool = True) -> pl.DataFrame:
    """
    For Octopus sessions, try to override Scratch_% / Handicap_% with BridgeInterNet values.
    Adds three URL columns:
      - 'Organization_URL'     : BridgeInterNet results page when reconciliation succeeds (Octopus only).
      - 'ffbridge_Result'      : Public FFBridge "Espace Licenci├⌐" results page (requires being signed in).
      - 'ffbridge_API_Endpoint': Raw FFBridge JSON API URL (devs only; returns 401 without JWT).

    Args:
        detail_df: DataFrame with tournament results. Should include hidden helper
                   columns '_team_id' and '_club_id' so the Webpage URL can be built.
        pair_name: Pair name or player name. If "Partner" column exists, uses that for each row.
        use_handicap: Whether to use handicap percentage for Pct_Used (else scratch)
    """
    if detail_df.is_empty():
        return detail_df

    # Get default surnames from passed pair_name
    default_s1, default_s2 = _pair_surnames(pair_name)
    
    rows = []
    for r in detail_df.to_dicts():
        bi_url = ""  # BridgeInterNet URL (only when reconciliation succeeds)
        date_str = str(r.get("Date", "") or "")[:10]
        tournament_label = str(r.get("Tournament", "") or "")
        event_id = str(r.get("Event_ID", "") or "")
        team_id = str(r.get("_team_id", "") or "")
        club_id = str(r.get("_club_id", "") or "")
        
        # Use Partner column if available (contains full pair name), otherwise use default
        partner_col = r.get("Partner", "")
        if partner_col:
            s1, s2 = _pair_surnames(str(partner_col))
            print(f"[BI Reconcile] Partner='{partner_col}' -> s1='{s1}', s2='{s2}'", flush=True)
        else:
            s1, s2 = default_s1, default_s2
            print(f"[BI Reconcile] No Partner col, using default s1='{s1}', s2='{s2}'", flush=True)

        scratch = r.get("Scratch_%")
        handicap = r.get("Handicap_%")

        # Attempt BridgeInterNet reconciliation for Octopus days (Monday/Thursday)
        # Check both by name and by date (Mon=0, Thu=3 are Octopus days)
        is_octopus_name = "octopus" in tournament_label.lower()
        is_octopus_day = False
        try:
            from datetime import datetime as dt
            d = dt.strptime(date_str, "%Y-%m-%d").date()
            is_octopus_day = d.weekday() in (0, 3)  # Monday or Thursday
        except (TypeError, ValueError):
            pass
        
        if (is_octopus_name or is_octopus_day) and s1 and s2:
            url_s = _bridgeinter_octopus_url(date_str, "s")
            url_h = _bridgeinter_octopus_url(date_str, "h")
            print(f"[BI Reconcile] date={date_str}, s1={s1}, s2={s2}, url_s={url_s}", flush=True)
            if url_s and url_h:
                try:
                    txt_s = _bridgeinter_fetch_text(url_s)
                    txt_h = _bridgeinter_fetch_text(url_h)
                    s_pct = _bridgeinter_find_pair_pct(txt_s, s1, s2)
                    h_pct = _bridgeinter_find_pair_pct(txt_h, s1, s2)
                    print(f"[BI Reconcile] Found: scratch={s_pct}, handicap={h_pct}", flush=True)
                    if s_pct is not None and h_pct is not None:
                        scratch = round(float(s_pct), 2)
                        handicap = round(float(h_pct), 2)
                        bi_url = url_s  # Link to scratch results page
                except Exception as e:
                    # Fail fast-ish: just don't override if BridgeInterNet fetch/parsing fails.
                    print(f"[BI Reconcile] Error: {e}", flush=True)

        webpage_url = _ffbridge_webpage_url(event_id, team_id, club_id)
        api_url = _ffbridge_api_url(event_id)

        r["Scratch_%"] = scratch
        r["Handicap_%"] = handicap
        # Update Pct_Used to match the updated values
        # Use handicap if requested AND available, otherwise use scratch
        if use_handicap and handicap is not None:
            r["Pct_Used"] = handicap
        else:
            r["Pct_Used"] = scratch
        # User-facing URL columns: cell renderer turns http(s) values into anchors.
        r["Organization_URL"] = bi_url if bi_url else None
        r["ffbridge_Result"] = webpage_url if webpage_url else None
        r["ffbridge_API_Endpoint"] = api_url if api_url else None
        rows.append(r)

    # The URL columns are None for most (non-Octopus) rows and only get a string
    # on reconciled Octopus days, which can appear after the default 100-row
    # schema-inference window -> Polars would lock the column to Null and then
    # fail to append the late URL string. Force them to Utf8 and scan all rows.
    return pl.DataFrame(
        rows,
        schema_overrides={
            "Organization_URL": pl.Utf8,
            "ffbridge_Result": pl.Utf8,
            "ffbridge_API_Endpoint": pl.Utf8,
        },
        infer_schema_length=None,
    )


_URL_CELL_RENDERER = JsCode("""
class UrlCellRenderer {
    init(params) {
        this.eGui = document.createElement('span');
        var v = (params.value === null || params.value === undefined)
            ? '' : String(params.value).trim();
        if (v === '') {
            return;
        }
        if (!/^https?:\\/\\//i.test(v)) {
            this.eGui.textContent = v;
            return;
        }
        var a = document.createElement('a');
        a.href = v;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.title = v;
        a.style.color = '#0066cc';
        a.style.textDecoration = 'underline';
        a.textContent = v;
        this.eGui.appendChild(a);
    }
    getGui() {
        return this.eGui;
    }
    refresh(params) {
        return false;
    }
}
""")


def _url_columns(display_df: pd.DataFrame) -> List[str]:
    """Return column names whose non-null values look like http(s) URLs."""
    url_cols: List[str] = []
    for col in display_df.columns:
        try:
            series = display_df[col].dropna()
        except Exception:
            continue
        if series.empty:
            continue
        # Only inspect string-like columns to avoid scanning huge numeric arrays.
        if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
            continue
        sample = series.astype(str).str.strip()
        if sample.str.match(r"^https?://", case=False).any():
            url_cols.append(col)
    return url_cols


def _move_url_columns_to_end(display_df: pd.DataFrame) -> pd.DataFrame:
    """Keep all user-facing link columns together at the right edge."""
    known_url_columns = {
        "Organization_URL",
        "ffbridge_Result",
        "ffbridge_API_Endpoint",
        "Results_URL",
        "Score_Source_URL",
    }
    detected_url_columns = set(_url_columns(display_df))
    url_columns = [
        column
        for column in display_df.columns
        if column in known_url_columns or column in detected_url_columns
    ]
    if not url_columns:
        return display_df
    non_url_columns = [
        column for column in display_df.columns if column not in url_columns
    ]
    return display_df.loc[:, [*non_url_columns, *url_columns]]


def _aggrid_key_part(value: str) -> str:
    return re.sub(r"[^\w\-]", "_", (value or "").strip())[:48]


def _grid_player_ids(raw_id) -> list[str]:
    """Ids to match against player1_id and player2_id for a clicked grid row.

    AgGrid may return a numeric id, including a trailing ``.0``. The Elo rows
    store the classic id as text. Map through the persons index when it is
    available so a Lancelot id still finds those rows.
    """
    text = "" if raw_id is None else str(raw_id).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text or text.lower() in {"none", "nan", "<na>"}:
        return []
    from elo_filter_common import stored_ffbridge_player_ids

    stored = stored_ffbridge_player_ids([text])
    ids: list[str] = []
    for token in [*stored, text]:
        token = str(token)
        if token and token not in ids:
            ids.append(token)
    return ids


def _leaderboard_aggrid_key(
    entity: str,
    rating_type: str,
    simultaneous_type: str,
    club_filter: str,
    top_n: int,
    min_games: int,
    name_filter: str,
    player_number_filter: str,
    prior_sessions: int,
    date_range_choice: str = "All time",
    score_type: str = "Scratch",
) -> str:
    # Scratch and Handicap use different columns (Player_Elo vs HC_Player_Elo).
    # One shared grid keeps the other mode's sort and drops the row click, so
    # the session list never opens.
    return (
        f"ff_{entity}_table_{rating_type}_{score_type}_{simultaneous_type}_"
        f"club_{_aggrid_key_part(club_filter)}_top{top_n}_min{min_games}_"
        f"name_{_aggrid_key_part(name_filter)}_"
        f"number_{_aggrid_key_part(player_number_filter)}_prior{prior_sessions}_"
        f"dr_{_aggrid_key_part(date_range_choice)}"
    )


def build_selectable_aggrid(
    df: pl.DataFrame,
    key: str,
    *,
    render_links: bool = True,
    persist_sort: bool = False,
) -> Dict[str, Any]:
    """Build an AgGrid with single-click row selection (streamlit-aggrid)."""
    display_df = df.to_pandas(use_pyarrow_extension_array=False)
    coerce_numeric_columns(display_df)
    display_df = _move_url_columns_to_end(display_df)

    page_size = LEADERBOARD_PAGE_SIZE
    gb = GridOptionsBuilder.from_dataframe(display_df)
    gb.configure_selection(selection_mode='single', use_checkbox=False, suppressRowClickSelection=False)
    gb.configure_pagination(enabled=True, paginationAutoPageSize=False, paginationPageSize=page_size)
    gb.configure_default_column(cellStyle={'color': 'black', 'font-size': '12px'}, suppressMenu=True)

    numeric_comparator = JsCode(NUMERIC_NULLS_LAST_COMPARATOR_JS)
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            gb.configure_column(
                col,
                type=['numericColumn', 'numberColumnFilter'],
                comparator=numeric_comparator,
            )
    if 'Games' in display_df.columns:
        gb.configure_column('Games', width=100)
    if render_links:
        for col in _url_columns(display_df):
            gb.configure_column(col, cellRenderer=_URL_CELL_RENDERER, minWidth=240, width=360)
    has_replay = "Player_ID" in display_df.columns and display_df["Player_ID"].astype(str).str.startswith("S:").any()
    if has_replay and "Rank" in display_df.columns:
        gb.configure_column("Rank", type=['numericColumn', 'numberColumnFilter'],
                            comparator=JsCode(REPLAY_RANK_COMPARATOR_JS), valueFormatter=JsCode(REPLAY_RANK_FORMATTER_JS))
    if has_replay and "Player_Name" in display_df.columns:
        gb.configure_column("Player_Name", tooltipValueGetter=JsCode(
            "function(p){ return (p.data && typeof p.data.Player_ID === 'string' && "
            "p.data.Player_ID.startsWith('S:')) ? " + json.dumps(REPLAY_TOOLTIP) + " : null; }"))
    grid_options = gb.build()
    if has_replay:
        grid_options['getRowStyle'] = JsCode(REPLAY_ROW_STYLE_JS)
        grid_options['tooltipShowDelay'] = 300
    # Row click starts the session-summary rerun. Show the wait cursor until
    # that rerun paints the summary grids.
    grid_options['onRowClicked'] = _ranking_row_click_jscode()
    grid_options['rowHeight'] = LEADERBOARD_ROW_HEIGHT
    grid_options['headerHeight'] = 50
    grid_options['domLayout'] = 'normal'
    height = leaderboard_aggrid_viewport_height(len(display_df), page_size, pagination=True)
    default_sort = default_leaderboard_sort_model(display_df.columns)
    update_on = ["selectionChanged"]
    if persist_sort:
        sort_model = current_leaderboard_sort(st.session_state, key, default_sort)
        apply_sort_model_to_grid_options(grid_options, sort_model)
        update_on.append("sortChanged")
    elif default_sort:
        apply_sort_model_to_grid_options(grid_options, default_sort)

    response = AgGrid(
        display_df,
        gridOptions=grid_options,
        columns_auto_size_mode=ColumnsAutoSizeMode.NO_AUTOSIZE,
        theme=AgGridTheme.BALHAM,
        height=height,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        key=key,
        allow_unsafe_jscode=True,
        update_on=update_on,
    )
    if persist_sort:
        remember_leaderboard_sort(
            st.session_state, key, response, default_sort,
        )
    return response


def _resolved_score_expr(use_handicap: bool) -> pl.Expr:
    category = "Handicap" if use_handicap else "Scratch"
    return pl.coalesce(
        pl.col(f"National_{category}_Pct"),
        pl.col(f"Club_{category}_Pct"),
    )


def _resolved_score_source_expr(use_handicap: bool) -> pl.Expr:
    category = "Handicap" if use_handicap else "Scratch"
    national = f"National_{category}_Pct"
    club = f"Club_{category}_Pct"
    return (
        pl.when(pl.col(national).is_not_null())
        .then(pl.lit(national))
        .when(pl.col(club).is_not_null())
        .then(pl.lit(club))
        .otherwise(None)
    )


def _render_detail_aggrid_ff(
    detail_df: pl.DataFrame,
    key: str,
    selectable: bool = False,
    hidden_columns: tuple[str, ...] = (),
):
    """Render a detail DataFrame as a selectable AgGrid. Returns grid response if selectable."""
    display_df = detail_df.to_pandas(use_pyarrow_extension_array=False)
    coerce_numeric_columns(display_df)
    display_df = _move_url_columns_to_end(display_df)
    gb = GridOptionsBuilder.from_dataframe(display_df)
    if selectable:
        gb.configure_selection(selection_mode='single', use_checkbox=False, suppressRowClickSelection=False)
    gb.configure_default_column(cellStyle={'color': 'black', 'font-size': '12px'}, suppressMenu=True)
    numeric_comparator = JsCode(NUMERIC_NULLS_LAST_COMPARATOR_JS)
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            gb.configure_column(
                col,
                type=['numericColumn', 'numberColumnFilter'],
                comparator=numeric_comparator,
            )
    for col in _url_columns(display_df):
        gb.configure_column(col, cellRenderer=_URL_CELL_RENDERER, minWidth=240, width=360)
    for col in hidden_columns:
        if col in display_df.columns:
            gb.configure_column(col, hide=True)
    grid_options = gb.build()
    grid_options['rowHeight'] = 28
    grid_options['domLayout'] = 'normal'
    header_height = 50
    row_height = grid_options['rowHeight']
    max_visible = 25
    n_rows = len(display_df)
    visible = max(1, min(n_rows, max_visible))
    if n_rows <= max_visible:
        grid_options['alwaysShowVerticalScroll'] = False
        height = header_height + visible * row_height + 20
    else:
        grid_options['alwaysShowVerticalScroll'] = True
        height = header_height + max_visible * row_height + 20
    response = AgGrid(
        display_df,
        gridOptions=grid_options,
        height=height,
        theme=AgGridTheme.BALHAM,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        key=key,
        allow_unsafe_jscode=True,
        update_on=["selectionChanged"] if selectable else [],
    )
    return response if selectable else None


def _render_ffbridge_session_summary(
    detail_df: pl.DataFrame,
    key: str,
    hidden_columns: tuple[str, ...] = (),
) -> dict | None:
    """Render one AgGrid row per session and return the selected full row."""
    response = _render_detail_aggrid_ff(
        detail_df,
        key=key,
        selectable=True,
        hidden_columns=hidden_columns,
    )
    if response is None:
        return None
    selected_rows = response.get("selected_rows", None)
    if selected_rows is None or len(selected_rows) == 0:
        return None
    selected_row = (
        selected_rows.iloc[0]
        if hasattr(selected_rows, "iloc")
        else selected_rows[0]
    )
    return selected_row.to_dict() if hasattr(selected_row, "to_dict") else selected_row


def _show_tournament_opponents(results_df: pl.DataFrame, tournament_id: str, exclude_pair_id: str = None) -> None:
    """3rd df: Show all pairs who played in a given tournament (the 'opponents')."""
    if results_df.is_empty():
        return
    tourney_results = results_df.filter(pl.col('tournament_id') == tournament_id)
    if exclude_pair_id:
        tourney_results = tourney_results.filter(pl.col('pair_id') != exclude_pair_id)
    if tourney_results.is_empty():
        st.info("No other pairs found in this tournament.")
        return

    cols = [pl.col('pair_name').alias('Pair')]
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        if column in tourney_results.columns:
            cols.append(
                pl.col(column).cast(pl.Float64, strict=False).round(2).alias(column)
            )
    for column in (
        'Club_Scratch_Rank',
        'Club_Handicap_Rank',
        'National_Scratch_Rank',
        'National_Handicap_Rank',
    ):
        if column in tourney_results.columns:
            cols.append(pl.col(column).cast(pl.Int64, strict=False).alias(column))
    if 'Theoretical_Rank' in tourney_results.columns:
        cols.append(pl.col('Theoretical_Rank').cast(pl.Int64, strict=False))
    if 'pair_elo' in tourney_results.columns:
        cols.append(pl.col('pair_elo').cast(pl.Float64, strict=False).round(0).cast(pl.Int32, strict=False).alias('Pair_Elo'))

    opp_df = tourney_results.select(cols)
    if {'National_Handicap_Rank', 'National_Scratch_Rank'}.issubset(opp_df.columns):
        opp_df = (
            opp_df.with_columns(
                pl.coalesce(
                    'National_Handicap_Rank',
                    'National_Scratch_Rank',
                ).alias('_Sort_Rank')
            )
            .sort('_Sort_Rank', nulls_last=True)
            .drop('_Sort_Rank')
        )

    t_name = tourney_results.select('tournament_name').row(0)[0] if 'tournament_name' in tourney_results.columns else tournament_id
    t_date = tourney_results.select(pl.col('date').str.slice(0, 10)).row(0)[0] if 'date' in tourney_results.columns else ''
    st.markdown(f"#### Tournament Opponents — {t_name} ({t_date})")
    st.caption(f"{len(opp_df)} pairs in this tournament")
    _render_detail_aggrid_ff(opp_df, key=f"ff_topp_{tournament_id}")


def _show_partner_aggregation(detail_df: pl.DataFrame, key_suffix: str) -> None:
    """4th df for Players: Aggregate tournament results by Partner across all tournaments."""
    if detail_df.is_empty() or 'Partner' not in detail_df.columns:
        return
    st.markdown("#### Partner Summary — All Tournaments")
    agg_cols = [
        pl.len().alias('Tournaments'),
    ]
    if 'Pct_Used' in detail_df.columns:
        agg_cols.append(pl.col('Pct_Used').mean().cast(pl.Float64).round(2).alias('Avg_Pct'))
    if 'National_Rank' in detail_df.columns:
        agg_cols.append(
            pl.col('National_Rank')
            .cast(pl.Float64, strict=False)
            .mean()
            .round(1)
            .alias('Avg_National_Rank')
        )
    if 'Elo_After' in detail_df.columns:
        agg_cols.append(pl.col('Elo_After').last().round(0).cast(pl.Int32, strict=False).alias('Last_Elo'))

    partner_agg = (
        detail_df
        .group_by('Partner')
        .agg(agg_cols)
        .sort('Tournaments', descending=True)
    )
    st.caption(f"{len(partner_agg)} unique partners")
    _render_detail_aggrid_ff(partner_agg, key=f"ff_partner_{key_suffix}")


def _show_club_aggregation(detail_df: pl.DataFrame, results_df: pl.DataFrame, pair_id: str, key_suffix: str) -> None:
    """4th df for Pairs: Aggregate tournament results by Club across all tournaments."""
    if results_df.is_empty():
        return
    # Get pair's results with club info
    pair_data = results_df.filter(pl.col('pair_id') == pair_id)
    if pair_data.is_empty() or 'club_name' not in pair_data.columns:
        return
    st.markdown("#### Club Summary — All Tournaments")
    agg_cols = [
        pl.len().alias('Tournaments'),
    ]
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        if column in pair_data.columns:
            agg_cols.append(
                pl.col(column)
                .cast(pl.Float64, strict=False)
                .mean()
                .round(2)
                .alias(f'Avg_{column}')
            )
    if 'national_rank' in pair_data.columns:
        agg_cols.append(
            pl.col('national_rank')
            .cast(pl.Float64, strict=False)
            .mean()
            .round(1)
            .alias('Avg_National_Rank')
        )

    club_agg = (
        pair_data
        .group_by('club_name')
        .agg(agg_cols)
        .sort('Tournaments', descending=True)
        .rename({'club_name': 'Club'})
    )
    st.caption(f"{len(club_agg)} clubs")
    _render_detail_aggrid_ff(club_agg, key=f"ff_club_{key_suffix}")


def _build_opponent_data(results_df: pl.DataFrame, entity_tournaments: pl.DataFrame, exclude_id: str, exclude_mode: str = 'pair') -> pl.DataFrame:
    """Build a DataFrame of all opponents faced across tournaments.
    
    entity_tournaments: the tournaments the selected player/pair played in (with tournament_id).
    exclude_id: the ID value to exclude from the opponents list.
    exclude_mode: 'pair' excludes by pair_id, 'player' excludes rows where player appears as player1 or player2.
    """
    if entity_tournaments.is_empty() or results_df.is_empty():
        return pl.DataFrame()

    # Get all tournament IDs this entity played in
    tourney_ids = entity_tournaments.select('tournament_id').unique().to_series().to_list()

    # Get all results from those tournaments, excluding the entity's own rows
    tourney_filter = pl.col('tournament_id').is_in(tourney_ids)
    if exclude_mode == 'player':
        # Exclude any row where the player appears as either player1 or player2
        exclude_filter = (pl.col('player1_id') != exclude_id) & (pl.col('player2_id') != exclude_id)
    else:
        # Exclude by pair_id
        exclude_filter = pl.col('pair_id') != exclude_id
    all_opp = results_df.filter(tourney_filter & exclude_filter)
    if all_opp.is_empty():
        return pl.DataFrame()

    cols = [
        pl.col('tournament_id').alias('Event_ID'),
        pl.col('date').str.slice(0, 10).alias('Date'),
        pl.col('pair_name').alias('Opponent'),
    ]
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        if column in all_opp.columns:
            cols.append(
                pl.col(column).cast(pl.Float64, strict=False).round(2).alias(column)
            )
    for column in (
        'Club_Scratch_Rank',
        'Club_Handicap_Rank',
        'National_Scratch_Rank',
        'National_Handicap_Rank',
    ):
        if column in all_opp.columns:
            cols.append(pl.col(column).cast(pl.Int64, strict=False).alias(column))
    if 'Theoretical_Rank' in all_opp.columns:
        cols.append(pl.col('Theoretical_Rank').cast(pl.Int64, strict=False))
    if 'pair_elo' in all_opp.columns:
        cols.append(pl.col('pair_elo').cast(pl.Float64, strict=False).round(0).cast(pl.Int32, strict=False).alias('Pair_Elo'))

    result = all_opp.select(cols).with_columns(
        pl.coalesce(
            'National_Handicap_Rank',
            'National_Scratch_Rank',
        ).alias('_Sort_Rank')
    )
    return (
        result.sort(
            ['Date', 'Event_ID', '_Sort_Rank'],
            descending=[True, False, False],
            nulls_last=True,
        )
        .drop('_Sort_Rank')
    )


def _show_opponent_history(results_df: pl.DataFrame, entity_tournaments: pl.DataFrame, exclude_id: str, exclude_mode: str = 'pair', key_suffix: str = '') -> None:
    """Show all opponents faced across all tournaments (Opponent History Details)."""
    opp_detail = _build_opponent_data(results_df, entity_tournaments, exclude_id, exclude_mode)
    if opp_detail.is_empty():
        return
    n_events = opp_detail.select('Event_ID').n_unique()
    st.markdown("#### Opponent History Details — All Tournaments")
    st.caption(f"{len(opp_detail)} opponent results across {n_events} tournaments")
    _render_detail_aggrid_ff(opp_detail, key=f"ff_opp_hist_{key_suffix}")


def _show_opponent_summary(results_df: pl.DataFrame, entity_tournaments: pl.DataFrame, exclude_id: str, exclude_mode: str = 'pair', key_suffix: str = '') -> None:
    """Show aggregation of opponents across all tournaments (Opponent Summary).

    Includes both the selected entity's averages and the opponent's averages
    for each metric, so the user can compare side by side.
    """
    opp_detail = _build_opponent_data(results_df, entity_tournaments, exclude_id, exclude_mode)
    if opp_detail.is_empty():
        return

    # Build entity's per-tournament stats for joining
    entity_cols = [pl.col('tournament_id').alias('Event_ID')]
    has_rank = 'rank' in entity_tournaments.columns
    has_elo = 'pair_elo' in entity_tournaments.columns
    if has_rank:
        entity_cols.append(pl.col('rank').cast(pl.Float64, strict=False).alias('My_Rank'))
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        if column in entity_tournaments.columns:
            entity_cols.append(
                pl.col(column).cast(pl.Float64, strict=False).alias(f'My_{column}')
            )
    if has_elo:
        entity_cols.append(pl.col('pair_elo').cast(pl.Float64, strict=False).alias('My_Pair_Elo'))

    entity_per_tourney = entity_tournaments.select(entity_cols)
    # A player may appear multiple times per tournament (different partners);
    # take the first result per tournament for a simple join
    entity_per_tourney = entity_per_tourney.group_by('Event_ID').first()

    # Join entity's stats onto each opponent row by Event_ID
    opp_joined = opp_detail.join(entity_per_tourney, on='Event_ID', how='left')

    st.markdown("#### Opponent Summary — All Tournaments")

    agg_cols = [pl.len().alias('Events')]

    # Opponent averages
    if 'Rank' in opp_joined.columns:
        agg_cols.append(pl.col('Rank').mean().round(1).alias('Opp_Avg_Rank'))
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        if column in opp_joined.columns:
            agg_cols.append(
                pl.col(column).mean().round(2).alias(f'Opp_Avg_{column}')
            )
    if 'Pair_Elo' in opp_joined.columns:
        agg_cols.append(pl.col('Pair_Elo').mean().round(0).cast(pl.Int32, strict=False).alias('Opp_Avg_Pair_Elo'))

    # Entity's averages (in the same tournaments as this opponent)
    if 'My_Rank' in opp_joined.columns:
        agg_cols.append(pl.col('My_Rank').mean().round(1).alias('My_Avg_Rank'))
    for column in (
        'Club_Scratch_Pct',
        'Club_Handicap_Pct',
        'National_Scratch_Pct',
        'National_Handicap_Pct',
    ):
        own_column = f'My_{column}'
        if own_column in opp_joined.columns:
            agg_cols.append(
                pl.col(own_column).mean().round(2).alias(f'My_Avg_{column}')
            )
    if 'My_Pair_Elo' in opp_joined.columns:
        agg_cols.append(pl.col('My_Pair_Elo').mean().round(0).cast(pl.Int32, strict=False).alias('My_Avg_Pair_Elo'))

    opp_agg = (
        opp_joined
        .group_by('Opponent')
        .agg(agg_cols)
        .sort('Events', descending=True)
    )
    st.caption(f"{len(opp_agg)} unique opponents")
    _render_detail_aggrid_ff(opp_agg, key=f"ff_opp_summ_{key_suffix}")


# -------------------------------
# Data Processing (common for both APIs)
# -------------------------------
# Activity floor for computing the standardization population. Players below it
# (one-off / very-low-game accounts clustered near the seed) would compress the
# stdev and distort titles, so they are excluded from the mean/sd estimate
# (but still standardized and shown).
_STANDARDIZE_MIN_GAMES = 5


def _standardize_elo_frames(
    results_df: pl.DataFrame,
    players_df: pl.DataFrame,
    use_handicap: bool,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Affine-map all Elo columns onto the common chess scale (mean/sd anchored).

    Uses the frozen mean/sd of ffbridge_display_scale (separately for scratch and handicap; before 2026-12-17 the
    player population's own mean/sd at each build), then applies ``CHESS_DISPLAY_MEAN + z * CHESS_DISPLAY_SD`` (clamped 0-3500)
    to every stored Elo column. Pair and selected columns reuse the matching
    scratch/handicap transform so the whole frame stays on one coherent scale.
    """
    if players_df.is_empty():
        return results_df, players_df

    def _stats(col: str) -> Tuple[float, float]:
        # Frozen since 2026-12-17 (ffbridge_display_scale), no longer the population of this build.
        return ffbridge_display_scale.display_scale('scratch' if col == 'scratch_elo' else 'handicap')

    def _aff(col: str, mean: float, sd: float) -> pl.Expr:
        if sd and sd > 0:
            return (
                (pl.lit(CHESS_DISPLAY_MEAN) + (pl.col(col) - mean) / sd * CHESS_DISPLAY_SD)
                .clip(0.0, 3500.0)
                .round(1)
                .alias(col)
            )
        return pl.lit(CHESS_DISPLAY_MEAN).alias(col)

    s_mean, s_sd = _stats('scratch_elo')
    h_mean, h_sd = _stats('handicap_elo')

    players_df = players_df.with_columns([
        _aff('scratch_elo', s_mean, s_sd),
        _aff('handicap_elo', h_mean, h_sd),
    ]).with_columns([
        (pl.col('handicap_elo') if use_handicap else pl.col('scratch_elo')).alias('elo_rating'),
    ])

    if not results_df.is_empty():
        scratch_cols = [
            'player1_scratch_elo_before', 'player1_scratch_elo_after',
            'player2_scratch_elo_before', 'player2_scratch_elo_after',
            'scratch_pair_elo',
        ]
        handicap_cols = [
            'player1_handicap_elo_before', 'player1_handicap_elo_after',
            'player2_handicap_elo_before', 'player2_handicap_elo_after',
            'handicap_pair_elo',
        ]
        results_df = results_df.with_columns(
            [_aff(c, s_mean, s_sd) for c in scratch_cols if c in results_df.columns]
            + [_aff(c, h_mean, h_sd) for c in handicap_cols if c in results_df.columns]
        )
        # Rebuild the use_handicap-selected display columns from the standardized values.
        sel = {
            'player1_elo_before': ('player1_handicap_elo_before', 'player1_scratch_elo_before'),
            'player1_elo_after': ('player1_handicap_elo_after', 'player1_scratch_elo_after'),
            'player2_elo_before': ('player2_handicap_elo_before', 'player2_scratch_elo_before'),
            'player2_elo_after': ('player2_handicap_elo_after', 'player2_scratch_elo_after'),
            'pair_elo': ('handicap_pair_elo', 'scratch_pair_elo'),
        }
        results_df = results_df.with_columns([
            pl.col(h if use_handicap else s).alias(dst)
            for dst, (h, s) in sel.items()
            if (h if use_handicap else s) in results_df.columns
        ])

    return results_df, players_df


def process_tournaments_to_elo(
    tournaments: List[Dict[str, Any]],
    api_module,
    initial_players: Optional[Dict[str, Dict]] = None,
    use_handicap: bool = False,
    fetch_iv: bool = False,
    sort_ascending: bool = True,
    show_progress: bool = True,
) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, float], Dict[str, int]]:
    """
    Process tournament list and calculate Elo ratings.
    Works with both Classic and Lancelot API data.
    Computes BOTH scratch and handicap Elo in one pass for efficient caching.
    
    Args:
        fetch_iv: If True, fetch current IV values for each player (slower)
        use_handicap: Determines which Elo is returned as current_ratings (both are stored in DataFrame)
        sort_ascending: If True, sort tournaments by date ascending (oldest first), else descending (newest first)
    
    Returns:
        Tuple of (results_df, players_df, current_ratings, cache_stats)
        cache_stats contains: {"cached": int, "fetched": int, "missing": int}
    """
    all_results = []
    # Track ratings for BOTH scratch and handicap
    scratch_ratings: Dict[str, float] = {}
    handicap_ratings: Dict[str, float] = {}
    player_names: Dict[str, str] = {}
    player_games: Dict[str, int] = {}
    player_pct_n: Dict[str, int] = {}
    player_pct_mean: Dict[str, float] = {}
    player_pct_m2: Dict[str, float] = {}
    
    if initial_players:
        for pid, pinfo in initial_players.items():
            initial_elo = pinfo.get('elo', DEFAULT_ELO)
            # Don't scale during calculation - scale only for display
            scratch_ratings[pid] = initial_elo
            handicap_ratings[pid] = initial_elo
            player_names[pid] = pinfo.get('name', pid)
            player_games[pid] = pinfo.get('games_played', 0)
    
    # Sort tournaments chronologically
    sorted_tournaments = sorted(tournaments, key=lambda x: x.get('date', ''), reverse=not sort_ascending)
    
    # Filter out future tournaments
    today = datetime.now().strftime('%Y-%m-%d')
    sorted_tournaments = [t for t in sorted_tournaments if t.get('date', '')[:10] <= today]
    
    # Progress tracking. UI widgets only when show_progress (avoids Streamlit
    # widget calls inside cached/offline contexts).
    progress_bar = st.progress(0) if show_progress else None
    status_text = st.empty() if show_progress else None
    cache_stats = {"cached": 0, "fetched": 0, "missing_ids": []}

    total_t = len(sorted_tournaments)
    _t_start = datetime.now()
    print(f"[Processing] start: {total_t} tournaments (fetch_iv={fetch_iv})", flush=True)
    for i, tournament in enumerate(sorted_tournaments):
        t_id = str(tournament.get('id', ''))
        t_series = normalize_series_id(tournament.get('series_id'))
        t_name = tournament.get('name') or tournament.get('label') or tournament.get('moment_label') or f"Tournament {t_id}"
        t_date = tournament.get('date', '')

        if show_progress:
            missing_count = len(cache_stats['missing_ids'])
            cache_info = f"[Cached: {cache_stats['cached']}, Fetched: {cache_stats['fetched']}, Missing results: {missing_count}]"
            status_text.markdown(f"<span style='color: white;'>Processing {i+1}/{total_t}: {t_name[:35]} (ID:{t_id})... {cache_info}</span>", unsafe_allow_html=True)
            progress_bar.progress((i + 1) / total_t)

        # Throttled console heartbeat during long replays.
        if _FFBRIDGE_DEBUG or i == 0 or (i + 1) % _PROCESSING_LOG_EVERY == 0 or (i + 1) == total_t:
            print(f"[Processing] {i+1}/{total_t}: cached={cache_stats['cached']} "
                  f"fetched={cache_stats['fetched']} missing={len(cache_stats['missing_ids'])}", flush=True)

        # Fetch results using the appropriate API module
        results, was_cached = api_module.fetch_tournament_results(t_id, tournament_date=t_date, series_id=t_series, fetch_iv=fetch_iv)

        if was_cached:
            cache_stats["cached"] += 1
        else:
            cache_stats["fetched"] += 1
            # Live network fetches are rare and worth surfacing individually.
            print(f"[Processing] {i+1}/{total_t}: ID={t_id} fetched from API (count={len(results) if results else 0})", flush=True)

        if not results:
            cache_stats["missing_ids"].append(t_id)
            if _FFBRIDGE_DEBUG:
                print(f"[Processing] {i+1}/{total_t}: ID={t_id} - no results, skipping", flush=True)
            continue
        results = dedupe_session_pair_results(results)
        
        # Calculate field average rating for both scratch and handicap
        scratch_field_ratings = []
        handicap_field_ratings = []
        for result in results:
            p1_id = result.get('player1_id')
            p2_id = result.get('player2_id')
            if p1_id and p2_id:
                scratch_field_ratings.append((scratch_ratings.get(p1_id, DEFAULT_ELO) + scratch_ratings.get(p2_id, DEFAULT_ELO)) / 2)
                handicap_field_ratings.append((handicap_ratings.get(p1_id, DEFAULT_ELO) + handicap_ratings.get(p2_id, DEFAULT_ELO)) / 2)
        
        scratch_field_avg = sum(scratch_field_ratings) / len(scratch_field_ratings) if scratch_field_ratings else DEFAULT_ELO
        handicap_field_avg = sum(handicap_field_ratings) / len(handicap_field_ratings) if handicap_field_ratings else DEFAULT_ELO

        # Field-strength K-dampening: damp Elo gains when this session's field is
        # weak relative to the global population mean (closed-weak-club channel).
        # Conservative anchors live in elo_common; IV_Bonus already handles part
        # of this so we avoid over-correcting.
        scratch_field_strength = field_strength_scale_from_mean(scratch_field_avg)
        handicap_field_strength = field_strength_scale_from_mean(handicap_field_avg)
        
        # Update ratings for each result
        for result in results:
            p1_id = result.get('player1_id')
            p2_id = result.get('player2_id')
            p1_name = result.get('player1_name', '')
            p2_name = result.get('player2_name', '')
            
            # Resolve each Elo track independently. National values are preferred,
            # with organizer/club values used only when that same category exists.
            canonical_scores = {}
            for score_column in (
                'Club_Scratch_Pct',
                'Club_Handicap_Pct',
                'National_Scratch_Pct',
                'National_Handicap_Pct',
            ):
                score_value = result.get(score_column)
                try:
                    canonical_scores[score_column] = (
                        float(score_value) if score_value is not None else None
                    )
                except (ValueError, TypeError):
                    canonical_scores[score_column] = None

            scratch_pct = canonical_scores['National_Scratch_Pct']
            scratch_source = 'National_Scratch_Pct'
            if scratch_pct is None:
                scratch_pct = canonical_scores['Club_Scratch_Pct']
                scratch_source = (
                    'Club_Scratch_Pct' if scratch_pct is not None else None
                )
            handicap_pct = canonical_scores['National_Handicap_Pct']
            handicap_source = 'National_Handicap_Pct'
            if handicap_pct is None:
                handicap_pct = canonical_scores['Club_Handicap_Pct']
                handicap_source = (
                    'Club_Handicap_Pct' if handicap_pct is not None else None
                )
            scratch_score_status = str(
                result.get('scratch_score_status')
                or ('official' if scratch_pct is not None else 'unresolved')
            )
            handicap_score_status = str(
                result.get('handicap_score_status')
                or ('official' if handicap_pct is not None else 'unresolved')
            )
            
            pe_bonus_raw = result.get('pe_bonus', 0)
            try:
                pe_bonus = float(pe_bonus_raw or 0)
            except (ValueError, TypeError):
                pe_bonus = 0.0
            
            scratch_eligible = (
                scratch_pct is not None
                and scratch_score_status != 'unresolved'
            )
            handicap_eligible = (
                handicap_pct is not None
                and handicap_score_status != 'unresolved'
            )
            
            iv_bonus_raw = result.get('iv_bonus')
            try:
                iv_bonus = float(iv_bonus_raw) if iv_bonus_raw is not None else None
            except (ValueError, TypeError):
                iv_bonus = None
            
            # Get individual IV values (if available from API)
            player1_iv = result.get('player1_iv')
            player2_iv = result.get('player2_iv')
            pair_iv = result.get('pair_iv')
            
            if use_handicap:
                percentage = handicap_pct if handicap_eligible else None
                score_source = handicap_source
            else:
                percentage = scratch_pct if scratch_eligible else None
                score_source = scratch_source
            
            rank_club = result.get('National_Scratch_Rank') or 0
            rank_handicap = result.get('National_Handicap_Rank') or 0
            rank = rank_handicap if use_handicap and rank_handicap is not None else rank_club
            national_rank_raw = result.get('rank')
            try:
                national_rank = (
                    int(national_rank_raw)
                    if national_rank_raw not in (None, "")
                    else None
                )
            except (TypeError, ValueError):
                national_rank = None
            
            team_id = result.get('team_id') or ''
            pe = result.get('pe') or 0
            # Classic supplies organization.id as club_id; Lancelot supplies
            # the same route identifier as simultaneousId/club_code.
            club_id = result.get('club_id') or result.get('club_code') or ''
            club_name = result.get('club_name', '')
            club_code = result.get('club_code', '')
            
            # Create stable pair identification
            if p1_id and p2_id:
                p1_str, p2_str = str(p1_id), str(p2_id)
                if p1_str < p2_str:
                    pair_id = f"{p1_str}_{p2_str}"
                    stable_p1_name, stable_p2_name = p1_name, p2_name
                else:
                    pair_id = f"{p2_str}_{p1_str}"
                    stable_p1_name, stable_p2_name = p2_name, p1_name
                pair_name = f"{stable_p1_name} - {stable_p2_name}"
            else:
                pair_id = result.get('pair_id') or f"{p1_id}-{p2_id}"
                pair_name = f"{p1_name} - {p2_name}"
            
            # Use tournament_id or session_id depending on API
            event_id = str(t_id)
            
            result_record = {
                'tournament_id': event_id,
                'tournament_name': str(t_name),
                'date': str(t_date),
                'series_id': int(t_series) if t_series is not None else 0,
                'team_id': str(team_id),
                'pair_id': str(pair_id),
                'player1_id': str(p1_id),
                'player2_id': str(p2_id),
                'player1_name': str(p1_name),
                'player2_name': str(p2_name),
                'pair_name': str(pair_name),
                'Pct_Used': float(percentage) if percentage is not None else None,
                'Score_Source': score_source,
                'Club_Scratch_Pct': canonical_scores['Club_Scratch_Pct'],
                'Club_Handicap_Pct': canonical_scores['Club_Handicap_Pct'],
                'National_Scratch_Pct': canonical_scores['National_Scratch_Pct'],
                'National_Handicap_Pct': canonical_scores['National_Handicap_Pct'],
                'Club_Scratch_Rank': result.get('Club_Scratch_Rank'),
                'Club_Handicap_Rank': result.get('Club_Handicap_Rank'),
                'National_Scratch_Rank': result.get('National_Scratch_Rank'),
                'National_Handicap_Rank': result.get('National_Handicap_Rank'),
                'Theoretical_Rank': result.get('Theoretical_Rank'),
                'Scoring_Mode': str(result.get('scoring_mode') or 'unknown'),
                'iv_bonus': float(iv_bonus) if iv_bonus is not None else None,
                'score_source': str(result.get('score_source') or 'unresolved'),
                'score_status': str(result.get('score_status') or 'official'),
                'scratch_score_status': scratch_score_status,
                'handicap_score_status': handicap_score_status,
                'score_source_url': result.get('score_source_url'),
                'rank': int(rank) if rank is not None else 0,
                'rank_without_handicap': int(rank_club) if rank_club is not None else 0,
                'theoretical_rank': result.get('Theoretical_Rank'),
                'national_rank': national_rank,
                'pe': float(pe) if pe is not None else 0.0,
                'pe_bonus': str(pe_bonus) if pe_bonus is not None else '',
                'scratch_field_avg': float(scratch_field_avg),
                'handicap_field_avg': float(handicap_field_avg),
                'scratch_field_strength': float(scratch_field_strength),
                'handicap_field_strength': float(handicap_field_strength),
                'group_id': (
                    str(result.get('group_id'))
                    if result.get('group_id') not in (None, '')
                    else None
                ),
                'club_id': str(club_id),
                'club_name': str(club_name),
                'club_code': str(club_code),
                'player1_current_iv': float(player1_iv) if player1_iv is not None else None,
                'player2_current_iv': float(player2_iv) if player2_iv is not None else None,
                'pair_iv': float(pair_iv) if pair_iv is not None else None,  # Current pair IV (sum of current player IVs)
            }
            identity_fields = (
                'player1_lancelot_id',
                'player2_lancelot_id',
                'player1_classic_person_id',
                'player2_classic_person_id',
                'player1_license_number',
                'player2_license_number',
            )
            if any(result.get(field) not in (None, '') for field in identity_fields):
                for identity_field in identity_fields:
                    value = result.get(identity_field)
                    result_record[identity_field] = (
                        str(value) if value not in (None, '') else None
                    )
            
            # Update player 1 ratings (BOTH scratch and handicap)
            if p1_id:
                # Scratch Elo - calculate in original range, don't scale during calculation
                scratch_r1_before = scratch_ratings.get(p1_id, DEFAULT_ELO)
                scratch_r1_after = (
                    calculate_elo_from_percentage(
                        scratch_r1_before,
                        scratch_pct,
                        scratch_field_avg,
                        k_factor=ffbridge_k_factor(player_games.get(p1_id, 0)),
                        field_strength_scale=scratch_field_strength,
                    )
                    if scratch_eligible
                    else scratch_r1_before
                )
                scratch_ratings[p1_id] = scratch_r1_after
                
                # Handicap Elo (use scratch if handicap not available)
                handicap_r1_before = handicap_ratings.get(p1_id, DEFAULT_ELO)
                handicap_r1_after = (
                    calculate_elo_from_percentage(
                        handicap_r1_before,
                        handicap_pct,
                        handicap_field_avg,
                        k_factor=ffbridge_k_factor(player_games.get(p1_id, 0)),
                        field_strength_scale=handicap_field_strength,
                    )
                    if handicap_eligible
                    else handicap_r1_before
                )
                handicap_ratings[p1_id] = handicap_r1_after
                
                # Scale Elo values for display (calculations done in original range)
                result_record['player1_scratch_elo_before'] = scale_to_chess_range(scratch_r1_before)
                result_record['player1_scratch_elo_after'] = scale_to_chess_range(scratch_r1_after)
                result_record['player1_handicap_elo_before'] = scale_to_chess_range(handicap_r1_before)
                result_record['player1_handicap_elo_after'] = scale_to_chess_range(handicap_r1_after)
                # For backward compatibility, use selected type
                result_record['player1_elo_before'] = scale_to_chess_range(handicap_r1_before if use_handicap else scratch_r1_before)
                result_record['player1_elo_after'] = scale_to_chess_range(handicap_r1_after if use_handicap else scratch_r1_after)
                
                player_names[p1_id] = p1_name
                if percentage is not None:
                    player_games[p1_id] = player_games.get(p1_id, 0) + 1

                    n = player_pct_n.get(p1_id, 0) + 1
                    mean = player_pct_mean.get(p1_id, 0.0)
                    m2 = player_pct_m2.get(p1_id, 0.0)
                    x = float(percentage)
                    delta = x - mean
                    mean += delta / n
                    delta2 = x - mean
                    m2 += delta * delta2
                    player_pct_n[p1_id] = n
                    player_pct_mean[p1_id] = mean
                    player_pct_m2[p1_id] = m2
            
            # Update player 2 ratings (BOTH scratch and handicap)
            if p2_id:
                # Scratch Elo - calculate in original range, don't scale during calculation
                scratch_r2_before = scratch_ratings.get(p2_id, DEFAULT_ELO)
                scratch_r2_after = (
                    calculate_elo_from_percentage(
                        scratch_r2_before,
                        scratch_pct,
                        scratch_field_avg,
                        k_factor=ffbridge_k_factor(player_games.get(p2_id, 0)),
                        field_strength_scale=scratch_field_strength,
                    )
                    if scratch_eligible
                    else scratch_r2_before
                )
                scratch_ratings[p2_id] = scratch_r2_after
                
                # Handicap Elo (use scratch if handicap not available)
                handicap_r2_before = handicap_ratings.get(p2_id, DEFAULT_ELO)
                handicap_r2_after = (
                    calculate_elo_from_percentage(
                        handicap_r2_before,
                        handicap_pct,
                        handicap_field_avg,
                        k_factor=ffbridge_k_factor(player_games.get(p2_id, 0)),
                        field_strength_scale=handicap_field_strength,
                    )
                    if handicap_eligible
                    else handicap_r2_before
                )
                handicap_ratings[p2_id] = handicap_r2_after
                
                # Scale Elo values for display (calculations done in original range)
                result_record['player2_scratch_elo_before'] = scale_to_chess_range(scratch_r2_before)
                result_record['player2_scratch_elo_after'] = scale_to_chess_range(scratch_r2_after)
                result_record['player2_handicap_elo_before'] = scale_to_chess_range(handicap_r2_before)
                result_record['player2_handicap_elo_after'] = scale_to_chess_range(handicap_r2_after)
                # For backward compatibility, use selected type (scaled for display)
                result_record['player2_elo_before'] = scale_to_chess_range(handicap_r2_before if use_handicap else scratch_r2_before)
                result_record['player2_elo_after'] = scale_to_chess_range(handicap_r2_after if use_handicap else scratch_r2_after)
                
                player_names[p2_id] = p2_name
                if percentage is not None:
                    player_games[p2_id] = player_games.get(p2_id, 0) + 1

                    n = player_pct_n.get(p2_id, 0) + 1
                    mean = player_pct_mean.get(p2_id, 0.0)
                    m2 = player_pct_m2.get(p2_id, 0.0)
                    x = float(percentage)
                    delta = x - mean
                    mean += delta / n
                    delta2 = x - mean
                    m2 += delta * delta2
                    player_pct_n[p2_id] = n
                    player_pct_mean[p2_id] = mean
                    player_pct_m2[p2_id] = m2
            
            # Calculate pair Elo (both types)
            if p1_id and p2_id:
                # Calculate pair Elo from unscaled player ratings, then scale for display
                scratch_pair_elo_raw = (scratch_ratings[p1_id] + scratch_ratings[p2_id]) / 2
                handicap_pair_elo_raw = (handicap_ratings[p1_id] + handicap_ratings[p2_id]) / 2
                result_record['scratch_pair_elo'] = scale_to_chess_range(scratch_pair_elo_raw)
                result_record['handicap_pair_elo'] = scale_to_chess_range(handicap_pair_elo_raw)
                result_record['pair_elo'] = result_record['handicap_pair_elo'] if use_handicap else result_record['scratch_pair_elo']
            
            all_results.append(result_record)

    _elapsed = (datetime.now() - _t_start).total_seconds()
    missing_set = {str(x) for x in cache_stats["missing_ids"]}
    cache_stats["processed_tournament_ids"] = [
        str(t.get("id"))
        for t in sorted_tournaments
        if t.get("id") is not None and str(t.get("id")) not in missing_set
    ]
    cache_stats.update({
        "official_rows": sum(
            row.get("score_status") == "official" for row in all_results
        ),
        "provisional_rows": sum(
            row.get("score_status") == "provisional" for row in all_results
        ),
        "unresolved_rows": sum(
            row.get("score_status") == "unresolved" for row in all_results
        ),
        "provisional_scratch_rows": sum(
            row.get("scratch_score_status") == "provisional"
            for row in all_results
        ),
        "provisional_handicap_rows": sum(
            row.get("handicap_score_status") == "provisional"
            for row in all_results
        ),
        "unresolved_scratch_rows": sum(
            row.get("scratch_score_status") == "unresolved"
            for row in all_results
        ),
        "unresolved_handicap_rows": sum(
            row.get("handicap_score_status") == "unresolved"
            for row in all_results
        ),
    })
    print(f"[Processing] done: {total_t} tournaments in {_elapsed:.1f}s "
          f"(cached={cache_stats['cached']} fetched={cache_stats['fetched']} "
          f"missing={len(cache_stats['missing_ids'])}, rows={len(all_results)})", flush=True)

    if progress_bar is not None:
        progress_bar.progress(1.0)
    if status_text is not None:
        status_text.markdown(
            "<span style='color: white;'>Tournaments loaded — building tables "
            f"({len(all_results):,} rows)…</span>",
            unsafe_allow_html=True,
        )

    # Convert to DataFrames with explicit schema to handle None values
    if all_results:
        results_schema = {
            'tournament_id': pl.Utf8,
            'tournament_name': pl.Utf8,
            'date': pl.Utf8,
            'series_id': pl.Int64,
            'team_id': pl.Utf8,
            'pair_id': pl.Utf8,
            'player1_id': pl.Utf8,
            'player2_id': pl.Utf8,
            'player1_name': pl.Utf8,
            'player2_name': pl.Utf8,
            'pair_name': pl.Utf8,
            'Pct_Used': pl.Float64,
            'Score_Source': pl.Utf8,
            'Club_Scratch_Pct': pl.Float64,
            'Club_Handicap_Pct': pl.Float64,
            'National_Scratch_Pct': pl.Float64,
            'National_Handicap_Pct': pl.Float64,
            'Club_Scratch_Rank': pl.Int64,
            'Club_Handicap_Rank': pl.Int64,
            'National_Scratch_Rank': pl.Int64,
            'National_Handicap_Rank': pl.Int64,
            'Theoretical_Rank': pl.Int64,
            'Scoring_Mode': pl.Utf8,
            'iv_bonus': pl.Float64,
            'score_source': pl.Utf8,
            'score_status': pl.Utf8,
            'scratch_score_status': pl.Utf8,
            'handicap_score_status': pl.Utf8,
            'score_source_url': pl.Utf8,
            'rank': pl.Int64,
            'rank_without_handicap': pl.Int64,
            'theoretical_rank': pl.Int64,
            'national_rank': pl.Int64,
            'pe': pl.Float64,
            'pe_bonus': pl.Utf8,
            'scratch_field_avg': pl.Float64,
            'handicap_field_avg': pl.Float64,
            'scratch_field_strength': pl.Float64,
            'handicap_field_strength': pl.Float64,
            'group_id': pl.Utf8,
            'club_id': pl.Utf8,
            'club_name': pl.Utf8,
            'club_code': pl.Utf8,
            'player1_current_iv': pl.Float64,
            'player2_current_iv': pl.Float64,
            'pair_iv': pl.Float64,
            'player1_scratch_elo_before': pl.Float64,
            'player1_scratch_elo_after': pl.Float64,
            'player1_handicap_elo_before': pl.Float64,
            'player1_handicap_elo_after': pl.Float64,
            'player1_elo_before': pl.Float64,
            'player1_elo_after': pl.Float64,
            'player2_scratch_elo_before': pl.Float64,
            'player2_scratch_elo_after': pl.Float64,
            'player2_handicap_elo_before': pl.Float64,
            'player2_handicap_elo_after': pl.Float64,
            'player2_elo_before': pl.Float64,
            'player2_elo_after': pl.Float64,
            'scratch_pair_elo': pl.Float64,
            'handicap_pair_elo': pl.Float64,
            'pair_elo': pl.Float64,
        }
        if 'player1_lancelot_id' in all_results[0]:
            results_schema.update({
                'player1_lancelot_id': pl.Utf8,
                'player2_lancelot_id': pl.Utf8,
                'player1_classic_person_id': pl.Utf8,
                'player2_classic_person_id': pl.Utf8,
                'player1_license_number': pl.Utf8,
                'player2_license_number': pl.Utf8,
            })
        results_df = pl.DataFrame(all_results, schema=results_schema)
    else:
        results_df = pl.DataFrame()

    if status_text is not None:
        status_text.markdown(
            "<span style='color: white;'>Building player summary "
            f"({len(scratch_ratings):,} players)…</span>",
            unsafe_allow_html=True,
        )

    # Create player ratings summary with BOTH scratch and handicap Elo
    # Scale ratings for display (calculations done in original range)
    player_summary = []
    for pid in set(scratch_ratings.keys()) | set(handicap_ratings.keys()):
        scratch_elo_raw = scratch_ratings.get(pid, DEFAULT_ELO)
        handicap_elo_raw = handicap_ratings.get(pid, DEFAULT_ELO)
        # Scale for display
        scratch_elo = scale_to_chess_range(scratch_elo_raw)
        handicap_elo = scale_to_chess_range(handicap_elo_raw)
        # Use the selected type for the main 'elo_rating' column
        rating = handicap_elo if use_handicap else scratch_elo
        
        n = player_pct_n.get(pid, 0)
        avg_pct = float(player_pct_mean.get(pid, 0.0)) if n > 0 else None
        stdev_pct = float((player_pct_m2.get(pid, 0.0) / (n - 1)) ** 0.5) if n > 1 else None
        player_summary.append({
            'player_id': str(pid),
            'player_name': str(player_names.get(pid, pid)),
            'scratch_elo': float(round(scratch_elo, 1)),
            'handicap_elo': float(round(handicap_elo, 1)),
            'elo_rating': float(round(rating, 1)),
            'games_played': int(player_games.get(pid, 0)),
            'avg_percentage': avg_pct,
            'stdev_percentage': stdev_pct,
        })
    
    if player_summary:
        players_df = pl.DataFrame(player_summary, schema={
            'player_id': pl.Utf8,
            'player_name': pl.Utf8,
            'scratch_elo': pl.Float64,
            'handicap_elo': pl.Float64,
            'elo_rating': pl.Float64,
            'games_played': pl.Int64,
            'avg_percentage': pl.Float64,
            'stdev_percentage': pl.Float64,
        })
    else:
        players_df = pl.DataFrame()

    if status_text is not None:
        status_text.markdown(
            "<span style='color: white;'>Standardizing Elo ratings…</span>",
            unsafe_allow_html=True,
        )

    # --- Unified z-score -> chess scale (aligns FFBridge with ACBL + chess) ---
    # Standardize every stored Elo column to mean CHESS_DISPLAY_MEAN, sd
    # CHESS_DISPLAY_SD using the frozen mean/sd of ffbridge_display_scale (the
    # player population's own mean/sd before 2026-12-17). z-score is
    # scale-invariant, so the prior x2 chess scaling cancels out and the result
    # is identical to standardizing the raw ratings. Scratch and handicap are
    # standardized against their own populations; pair / selected columns reuse
    # the player-level transform so an average pair lands near the anchor and
    # the chess-title ladder (>=2400 IM, >=2500 GM, >=2600 SGM) labels the same
    # percentile in FFBridge as in ACBL.
    results_df, players_df = _standardize_elo_frames(results_df, players_df, use_handicap)

    # Return selected type ratings dict for backward compatibility
    current_ratings = handicap_ratings if use_handicap else scratch_ratings
    return results_df, players_df, current_ratings, cache_stats


def _apply_club_name_mapping(
    results_df: pl.DataFrame, api_module, all_tournaments: List[Dict[str, Any]]
) -> pl.DataFrame:
    """Backfill club names for APIs (e.g. Lancelot) that only return club codes."""
    if results_df.is_empty() or 'club_code' not in results_df.columns:
        return results_df
    non_empty_names = results_df.filter(pl.col('club_name') != '').height
    if non_empty_names >= results_df.height * 0.1:  # already mostly populated
        return results_df
    unique_codes = [str(c) for c in results_df.select('club_code').unique().to_series().to_list() if c]
    if not hasattr(api_module, 'build_club_name_mapping'):
        return results_df
    club_mapping = api_module.build_club_name_mapping(unique_codes, all_tournaments, results_df)
    if not club_mapping:
        return results_df
    return results_df.with_columns(
        pl.col('club_code')
        .cast(pl.Utf8)
        .str.strip_chars_start('0')
        .replace_strict(club_mapping, default=None, return_dtype=pl.Utf8)
        .fill_null(pl.col('club_name'))
        .alias('club_name')
    )


def _elo_cache_meta_paths(api_key: str, fetch_iv: bool) -> List[pathlib.Path]:
    """All meta.json paths for a backend (stable + legacy count-keyed sets)."""
    iv = int(fetch_iv)
    seen: set[pathlib.Path] = set()
    paths: List[pathlib.Path] = []
    for pattern in (
        f"elo_full_v13_{api_key}_iv_{iv}.meta.json",
        f"elo_full_v13_{api_key}_*_iv_{iv}.meta.json",
    ):
        for meta_path in _FFBRIDGE_ELO_CACHE_DIR.glob(pattern):
            if meta_path not in seen:
                seen.add(meta_path)
                paths.append(meta_path)
    return paths


def _prune_old_elo_cache(api_key: str, fetch_iv: bool, keep_key: str) -> None:
    """Delete superseded parquet sets for this backend (legacy count-keyed files).

    After a rebuild we keep only ``keep_key`` (the stable key). Best-effort:
    pruning failures never block the deploy.
    """
    try:
        for key in _legacy_elo_cache_keys(api_key, fetch_iv):
            if key == keep_key:
                continue
            for path in (*_elo_cache_paths(key), _elo_pair_cache_path(key)):
                path.unlink(missing_ok=True)
            print(f"[ffbridge] pruned stale Elo cache '{key}'", flush=True)
    except Exception as exc:
        print(f"[ffbridge] elo cache prune skipped ({exc})", flush=True)


def _read_persisted_elo_dataset(api_key: str, fetch_iv: bool) -> Optional[Dict[str, Any]]:
    """Return the persisted dataset for this backend if present and readable."""
    key = _resolve_elo_cache_key(api_key, fetch_iv)
    if key is None:
        return None
    results_path, players_path, meta_path = _elo_cache_paths(key)
    pairs_path = _elo_pair_cache_path(key)
    if not (
        results_path.exists()
        and players_path.exists()
        and pairs_path.exists()
        and meta_path.exists()
    ):
        return None
    try:
        t0 = time.perf_counter()
        _load_debug_log_standalone(f"reading results parquet {results_path.name}", t0)
        results_df = pl.read_parquet(results_path)
        required_score_columns = {
            "Club_Scratch_Pct",
            "Club_Handicap_Pct",
            "National_Scratch_Pct",
            "National_Handicap_Pct",
            "Club_Scratch_Rank",
            "Club_Handicap_Rank",
            "National_Scratch_Rank",
            "National_Handicap_Rank",
            "Theoretical_Rank",
            "Pct_Used",
            "Score_Source",
            "Scoring_Mode",
        }
        missing_score_columns = required_score_columns.difference(results_df.columns)
        if missing_score_columns:
            raise ValueError(
                "Persisted FFBridge Elo results use an obsolete score schema; "
                f"missing {sorted(missing_score_columns)}"
            )
        _load_debug_log_standalone(
            f"results parquet loaded ({results_df.height} rows, {results_df.width} cols)",
            t0,
        )
        players_df = pl.read_parquet(players_path)
        pairs_df = pl.read_parquet(pairs_path)
        _load_debug_log_standalone(
            f"players parquet loaded ({players_df.height} rows)",
            t0,
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[ffbridge] loaded persisted Elo dataset '{key}' "
              f"({results_df.height} result rows) from parquet", flush=True)
        return {
            "results_df": results_df,
            "players_df": players_df,
            "pairs_df": pairs_df,
            "scratch_ratings": meta.get("scratch_ratings", {}),
            "handicap_ratings": meta.get("handicap_ratings", {}),
            "processing_stats": meta.get(
                "processing_stats", {"cached": 0, "fetched": 0, "missing_ids": []}
            ),
            "built_at": meta.get("built_at"),
        }
    except Exception as exc:  # corrupt/partial cache -> caller rebuilds
        print(f"[ffbridge] persisted Elo dataset load failed ({exc}); rebuilding", flush=True)
        return None


def _newest_persisted_age_hours(api_key: str, fetch_iv: bool) -> Optional[float]:
    """Age in hours of the newest persisted parquet set for this backend, or None."""
    newest: Optional[datetime] = None
    for meta_path in _elo_cache_meta_paths(api_key, fetch_iv):
        results_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".results.parquet"))
        players_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".players.parquet"))
        pairs_path = meta_path.with_name(
            meta_path.name.replace(".meta.json", ".pairs.parquet")
        )
        if not (results_path.exists() and players_path.exists() and pairs_path.exists()):
            continue
        try:
            built_at = json.loads(meta_path.read_text(encoding="utf-8")).get("built_at")
            if not built_at:
                continue
            dt = datetime.fromisoformat(built_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if newest is None or dt > newest:
                newest = dt
        except Exception:
            continue
    if newest is None:
        return None
    return (datetime.now(timezone.utc) - newest).total_seconds() / 3600.0


def _past_tournament_ids(all_tournaments: List[Dict[str, Any]]) -> set[str]:
    """Session IDs that should have been processed (date on or before today).

    Must match the future-tournament filter in ``process_tournaments_to_elo``.
    The Lancelot list includes hundreds of scheduled future sessions that are
    intentionally skipped during Elo replay — they must not count as "missing".
    """
    today = datetime.now().strftime("%Y-%m-%d")
    return {
        str(t.get("id"))
        for t in all_tournaments
        if t.get("id") is not None and str(t.get("date", ""))[:10] <= today
    }


def _recent_past_ids(
    all_tournaments: List[Dict[str, Any]],
    candidate_ids: set[str],
    recent_days: int = lancelot_api.RECENT_RESULTS_DAYS,
) -> set[str]:
    """Candidate session IDs whose tournament date is within ``recent_days``."""
    today = datetime.now().date()
    recent: set[str] = set()
    for tournament in all_tournaments:
        tournament_id = tournament.get("id")
        if tournament_id is None:
            continue
        tournament_id = str(tournament_id)
        if tournament_id not in candidate_ids:
            continue
        date_text = str(tournament.get("date", ""))[:10]
        try:
            session_day = datetime.fromisoformat(date_text).date()
        except ValueError:
            continue
        age_days = (today - session_day).days
        if 0 <= age_days <= recent_days:
            recent.add(tournament_id)
    return recent


def _elo_ids_still_needed(
    eligible_ids: set[str],
    processed_ids: set[str],
    missing_ids: set[str],
    all_tournaments: List[Dict[str, Any]],
) -> set[str]:
    """Past sessions that still need Elo rows.

    Sessions that returned no results are retried for
    ``RECENT_RESULTS_DAYS`` so a list entry published before Lancelot
    imports rankings is not treated as permanently processed.
    Older empty sessions stay skipped.
    """
    retry_ids = _recent_past_ids(all_tournaments, missing_ids)
    done_ids = (processed_ids | missing_ids) - retry_ids
    return eligible_ids - done_ids


def _fetch_tournament_list_resilient(
    api_module,
    force_refresh: bool,
) -> Tuple[List[Dict[str, Any]], str]:
    """Load the tournament list, falling back between disk cache and live API."""
    tournaments = api_module.fetch_tournament_list(
        series_id="all", limit=None, force_refresh=force_refresh,
    )
    if tournaments:
        return tournaments, "api" if force_refresh else "disk"

    fallback_refresh = not force_refresh
    print(
        f"[ffbridge] tournament list empty (force_refresh={force_refresh}); "
        f"retrying with force_refresh={fallback_refresh}",
        flush=True,
    )
    tournaments = api_module.fetch_tournament_list(
        series_id="all", limit=None, force_refresh=fallback_refresh,
    )
    if tournaments:
        return tournaments, "api" if fallback_refresh else "disk"
    return [], "none"


def _results_cache_has_group_link_schema(results_path: pathlib.Path) -> bool:
    """Whether the cache supports links; individual results may be un-linkable."""
    return "group_id" in pl.read_parquet_schema(results_path)


def _elo_files_unusable(api_key: str, fetch_iv: bool) -> str:
    """Why the persisted parquet set cannot be shown at all; empty when it can, however old it is."""
    key = _resolve_elo_cache_key(api_key, fetch_iv)
    if key is None:
        return "missing or unreadable parquet"
    results_path, players_path, meta_path = _elo_cache_paths(key)
    if not (
        results_path.exists()
        and players_path.exists()
        and _elo_pair_cache_path(key).exists()
        and meta_path.exists()
    ):
        return "missing or unreadable parquet"
    if "Lancelot" in api_key:
        try:
            if not _results_cache_has_group_link_schema(results_path):
                return "results cache predates FFBridge group links"
        except Exception:
            return "unreadable parquet schema"
    if _newest_persisted_age_hours(api_key, fetch_iv) is None:
        return "incomplete parquet metadata"
    return ""


def _has_recent_pending_scores(results_path: pathlib.Path) -> bool:
    """Whether scores are still open in sessions that a rebuild would fetch again.

    Older results are final for this program (RECENT_RESULTS_DAYS), so a rebuild finds the same gaps there.
    """
    first_day = datetime.now().date() - timedelta(days=lancelot_api.RECENT_RESULTS_DAYS)
    return (
        pl.scan_parquet(results_path)
        .filter(
            pl.col("date").cast(pl.Utf8).str.slice(0, 10) >= first_day.isoformat(),
            (pl.col("score_status") == "provisional")
            | (pl.col("scratch_score_status") == "unresolved")
            | (pl.col("handicap_score_status") == "unresolved"),
        )
        .select(pl.len())
        .collect()
        .item()
        > 0
    )


def _needs_elo_rebuild(
    api_key: str,
    fetch_iv: bool,
    n_tournaments: int,
    all_tournaments: List[Dict[str, Any]],
    max_age_hours: float,
) -> Tuple[bool, str]:
    """Return (True, reason) when the persisted parquet must be recomputed."""
    del n_tournaments
    unusable = _elo_files_unusable(api_key, fetch_iv)
    if unusable:
        return True, unusable
    results_path, _players_path, meta_path = _elo_cache_paths(_resolve_elo_cache_key(api_key, fetch_iv))
    age = _newest_persisted_age_hours(api_key, fetch_iv)
    if age >= max_age_hours:
        return True, f"cache stale ({age:.1f}h >= {max_age_hours:g}h)"

    eligible_ids = _past_tournament_ids(all_tournaments)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return True, "incomplete parquet metadata"
    stats = meta.get("processing_stats") or {}
    if (
        age >= lancelot_api.PENDING_RESULTS_CACHE_HOURS
        and _has_recent_pending_scores(results_path)
    ):
        return True, (
            f"pending scores due for refresh ({age:.1f}h >= "
            f"{lancelot_api.PENDING_RESULTS_CACHE_HOURS}h)"
        )
    built_ids = {str(x) for x in meta.get("processed_tournament_ids", [])}
    skipped_ids = {
        str(x)
        for x in stats.get("missing_ids", [])
        if x is not None
    }
    if not built_ids:
        # Backward compat: read only tournament_id column (not the full 700k+ row frame).
        try:
            built_ids = set(
                pl.read_parquet(results_path, columns=["tournament_id"])
                .select(pl.col("tournament_id").cast(pl.Utf8))
                .unique()
                .to_series()
                .to_list()
            )
        except Exception:
            return True, "unreadable parquet"
    missing = _elo_ids_still_needed(
        eligible_ids, built_ids, skipped_ids, all_tournaments,
    )
    if missing:
        return True, f"{len(missing)} new past tournament(s) not in parquet"
    return False, ""


def compute_and_persist_elo_dataset(
    api_module,
    all_tournaments: List[Dict[str, Any]],
    api_key: str,
    fetch_iv: bool,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Compute the full FFBridge Elo dataset and persist it to parquet.

    Not cached — used both by the Streamlit boot loader (on a cold cache) and by
    the offline builder script. Both scratch and handicap Elo columns are stored
    so the ``use_handicap`` toggle is derived downstream.
    """
    key = _elo_cache_key(api_key, fetch_iv)

    results_path, players_path, meta_path = _elo_cache_paths(key)
    pairs_path = _elo_pair_cache_path(key)

    results_df, players_df, _ratings, stats = process_tournaments_to_elo(
        all_tournaments, api_module, initial_players=None,
        use_handicap=False, fetch_iv=fetch_iv, sort_ascending=True, show_progress=show_progress,
    )
    finalize_status = st.empty() if show_progress else None
    if finalize_status is not None:
        finalize_status.markdown(
            "<span style='color: white;'>Mapping club names…</span>",
            unsafe_allow_html=True,
        )
    results_df = _apply_club_name_mapping(results_df, api_module, all_tournaments)
    if results_df.is_empty():
        pairs_df = pl.DataFrame()
    else:
        pairs_df = (
            results_df.group_by("pair_id")
            .agg(
                pl.col("pair_name").sort_by("date").last(),
                pl.col("player1_id").sort_by("date").last(),
                pl.col("player2_id").sort_by("date").last(),
                pl.col("scratch_pair_elo").sort_by("date").last(),
                pl.col("handicap_pair_elo").sort_by("date").last(),
                pl.len().alias("sessions_played"),
                pl.col("date").max().alias("last_played"),
            )
            .sort("scratch_pair_elo", descending=True)
        )

    scratch_ratings_dict: Dict[str, float] = {}
    handicap_ratings_dict: Dict[str, float] = {}
    if not players_df.is_empty():
        for row in players_df.iter_rows(named=True):
            scratch_ratings_dict[row['player_id']] = row['scratch_elo']
            handicap_ratings_dict[row['player_id']] = row['handicap_elo']

    built_at = datetime.now(timezone.utc).isoformat()
    # Persist for the next cold start (best-effort; ephemeral FS is fine).
    try:
        if finalize_status is not None:
            finalize_status.markdown(
                "<span style='color: white;'>Writing parquet cache…</span>",
                unsafe_allow_html=True,
            )
        _FFBRIDGE_ELO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        meta_text = json.dumps({
            "scratch_ratings": scratch_ratings_dict,
            "handicap_ratings": handicap_ratings_dict,
            "processing_stats": stats,
            "processed_tournament_ids": stats.get("processed_tournament_ids", []),
            "built_at": built_at,
        })
        # The page and the API read these files while the builder writes them. The details come last: a
        # new built_at tells the page to load the others again.
        replace_file(results_path, results_df.write_parquet)
        replace_file(players_path, players_df.write_parquet)
        replace_file(pairs_path, pairs_df.write_parquet)
        replace_file(meta_path, lambda path: path.write_text(meta_text, encoding="utf-8"))
        print(f"[ffbridge] persisted Elo dataset '{key}' to parquet", flush=True)
        _prune_old_elo_cache(api_key, fetch_iv, key)
    except Exception as exc:
        print(f"[ffbridge] parquet persist failed ({exc}); continuing without persistence", flush=True)
    finally:
        if finalize_status is not None:
            finalize_status.empty()

    return {
        "results_df": results_df,
        "players_df": players_df,
        "pairs_df": pairs_df,
        "scratch_ratings": scratch_ratings_dict,
        "handicap_ratings": handicap_ratings_dict,
        "processing_stats": stats,
        "built_at": built_at,
    }


# After this time the builder may start again if the files are still old, for example without network.
_ELO_BUILDER_RETRY_SECONDS = 30 * 60


@st.cache_resource(show_spinner=False)
def _elo_builder() -> Dict[str, Any]:
    """The builder process that all visitors of this server share, and when it was started."""
    return {"lock": threading.Lock(), "process": None, "started": None}


def _build_elo_beside_the_page(api_name: str, max_age_hours: float) -> bool:
    """Run build_ffbridge_elo_parquets.py --if-stale as its own process, one at a time. True while it runs.

    Building in the page made the visitor wait about three minutes.
    Until the new files are there the page shows the ratings it has.
    """
    builder = _elo_builder()
    with builder["lock"]:
        if builder["process"] is not None and builder["process"].poll() is None:
            return True
        if builder["started"] is not None and time.monotonic() - builder["started"] < _ELO_BUILDER_RETRY_SECONDS:
            return False
        script = pathlib.Path(__file__).resolve().with_name("build_ffbridge_elo_parquets.py")
        builder["process"] = subprocess.Popen(
            [sys.executable, str(script), "--api", api_name, "--if-stale", "--max-age-hours", f"{max_age_hours:g}"],
            cwd=script.parent,
        )
        builder["started"] = time.monotonic()
        return True


def _persisted_built_at(api_key: str, fetch_iv: bool) -> Optional[str]:
    """``built_at`` of the parquet set on disk, or None when there is none."""
    key = _resolve_elo_cache_key(api_key, fetch_iv)
    if key is None:
        return None
    _, _, meta_path = _elo_cache_paths(key)
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8")).get("built_at")


@st.cache_resource(show_spinner="Building FFBridge Elo ratings (first load may take ~1 minute)…")
def load_ffbridge_elo_dataset(
    _api_module,
    _all_tournaments: List[Dict[str, Any]],
    api_key: str,
    fetch_iv: bool,
) -> Dict[str, Any]:
    """Load the full FFBridge Elo dataset once per process, shared across sessions.

    ``@st.cache_resource`` keeps a single copy in the process (not per browser
    session, unlike ``st.session_state``) — this removes the per-session /
    concurrent-session memory multiplication that was OOM-killing the container.

    On a cold cache it prefers a parquet persisted by an earlier run or the
    offline builder (``build_ffbridge_elo_parquets.py``); only if none exists
    does it rebuild the history in RAM and persist it.

    Underscore-prefixed args (``_api_module``, ``_all_tournaments``) are excluded
    from Streamlit's cache key; identity is ``(api_key, fetch_iv)``.
    """
    t0 = time.perf_counter()
    _load_debug_log_standalone(
        f"load_ffbridge_elo_dataset cache lookup api_key={api_key} fetch_iv={fetch_iv}",
        t0,
    )
    persisted = _read_persisted_elo_dataset(api_key, fetch_iv)
    if persisted is not None:
        _load_debug_log_standalone("load_ffbridge_elo_dataset returning persisted parquet", t0)
        return persisted
    _load_debug_log_standalone("load_ffbridge_elo_dataset no parquet; inline compute", t0)
    return compute_and_persist_elo_dataset(
        _api_module, _all_tournaments, api_key, fetch_iv, show_progress=False
    )


@st.cache_data(show_spinner=False)
def _cached_filtered_quality_sidecars(
    results_df: pl.DataFrame,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], dict]:
    return _load_filtered_quality_sidecars(results_df)


@st.cache_data(show_spinner="Computing foresight statistics…")
def _cached_foresight_stats(
    results_df: pl.DataFrame,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame], dict]:
    """Developer Settings: foresight statistics for the filtered sessions."""
    return _load_foresight_stats(results_df, has_population_filter=True)


@st.cache_data(show_spinner=False)
def _cached_top_players_both(
    results_df: pl.DataFrame,
    top_n: int,
    min_games: int,
    prior_sessions: int,
    quality_df: Optional[pl.DataFrame],
    foresight_df: Optional[pl.DataFrame] = None,
) -> Tuple[pl.DataFrame, pl.DataFrame, str, str, Optional[float], Optional[float]]:
    if results_df.is_empty():
        empty = pl.DataFrame()
        return empty, empty, "", "", None, None
    hc, sql_h, anchor_h = run_top_players_favorite(
        results_df, top_n, min_games, use_handicap=True, prior_sessions=prior_sessions,
        quality_df=quality_df, foresight_df=foresight_df,
    )
    sc, sql_s, anchor_s = run_top_players_favorite(
        results_df, top_n, min_games, use_handicap=False, prior_sessions=prior_sessions,
        quality_df=quality_df, foresight_df=foresight_df,
    )
    return hc, sc, sql_h, sql_s, anchor_h, anchor_s


@st.cache_data(show_spinner=False)
def _cached_top_pairs_both(
    results_df: pl.DataFrame,
    top_n: int,
    min_games: int,
    prior_sessions: int,
    quality_df: Optional[pl.DataFrame],
    foresight_df: Optional[pl.DataFrame] = None,
) -> Tuple[pl.DataFrame, pl.DataFrame, str, str, Optional[float], Optional[float]]:
    if results_df.is_empty():
        empty = pl.DataFrame()
        return empty, empty, "", "", None, None
    hc, sql_h, anchor_h = run_top_pairs_favorite(
        results_df, top_n, min_games, use_handicap=True,
        prior_sessions=prior_sessions, quality_df=quality_df,
        foresight_df=foresight_df,
    )
    sc, sql_s, anchor_s = run_top_pairs_favorite(
        results_df, top_n, min_games, use_handicap=False,
        prior_sessions=prior_sessions, quality_df=quality_df,
        foresight_df=foresight_df,
    )
    return hc, sc, sql_h, sql_s, anchor_h, anchor_s


@st.cache_data(show_spinner=False)
def _cached_player_metrics(
    results_df: pl.DataFrame, min_games: int, use_handicap: bool,
) -> Tuple[int, float, float]:
    return _player_metrics_from_results(results_df, min_games, use_handicap)


def _pair_metric_triple(results_df: pl.DataFrame, min_games: int, use_handicap: bool) -> Tuple[int, float, float]:
    if results_df.is_empty():
        return 0, 0.0, 0.0
    elo_col = "handicap_pair_elo" if use_handicap else "scratch_pair_elo"
    pair_stats = (
        results_df.group_by("pair_id")
        .agg(
            pl.len().alias("games"),
            pl.col(elo_col).mean().alias("elo"),
        )
        .filter(pl.col("games") >= min_games)
    )
    if pair_stats.is_empty():
        return 0, 0.0, 0.0
    return (
        pair_stats.height,
        pair_stats.select(pl.col("games").mean()).item(),
        pair_stats.select(pl.col("elo").max()).item(),
    )


@st.cache_data(show_spinner=False)
def _cached_pair_metric_triple(
    results_df: pl.DataFrame, min_games: int, use_handicap: bool,
) -> Tuple[int, float, float]:
    """Cached pair leaderboard metrics (expensive on full result history)."""
    return _pair_metric_triple(results_df, min_games, use_handicap)


# -------------------------------
# Session State Initialization
# -------------------------------
def initialize_session_state():
    """Initialize session state variables on first run."""
    if 'first_time' not in st.session_state:
        st.session_state.first_time = True
        st.session_state.app_datetime = datetime.fromtimestamp(
            pathlib.Path(__file__).stat().st_mtime, 
            tz=timezone.utc
        ).strftime('%Y-%m-%d %H:%M:%S %Z')
    else:
        st.session_state.first_time = False
    if 'show_sql_query' not in st.session_state:
        st.session_state.show_sql_query = False


def _show_sql_query_block(sql_text: str) -> None:
    """Render SQL in a collapsed expander when "Show SQL query" is checked."""
    if not st.session_state.show_sql_query:
        return
    with st.expander("SQL Query", expanded=False):
        st.code(sql_text, language="sql")


# Default API helper kept for Classic cleanup later. The sidebar no longer
# offers an API selector; the UI is Lancelot-only.
# Classic requires a bearer token; set FFBRIDGE_PREFER_CLASSIC_API=1 once
# Classic is healthy again to default to it when FFBRIDGE_BEARER_TOKEN is present.
def _default_ffbridge_api() -> str:
    prefer_classic = os.getenv("FFBRIDGE_PREFER_CLASSIC_API", "").strip().lower() in (
        "1", "true", "yes",
    )
    if prefer_classic and os.getenv("FFBRIDGE_BEARER_TOKEN", "").strip():
        return "FFBridge Classic API"
    return "FFBridge Lancelot API"


_FFBRIDGE_DEFAULT_API = _default_ffbridge_api()
_ALL_CLUBS_LABEL = "All Clubs"
# Process-level club dropdown cache (shared across Streamlit sessions in one container).
_FFBRIDGE_CLUB_OPTIONS: list[str] | None = None

def _ffbridge_club_select_options() -> list[str]:
    """Club dropdown options; always includes All Clubs (never an empty list)."""
    # Prefer session state; fall back to process cache so a warm container can
    # paint the dropdown before this session's dataset load finishes.
    raw = st.session_state.get("elo_available_clubs") or _FFBRIDGE_CLUB_OPTIONS
    if not raw:
        return [_ALL_CLUBS_LABEL]
    names = [_ALL_CLUBS_LABEL]
    seen = {_ALL_CLUBS_LABEL}
    for club in raw:
        label = str(club).strip()
        if not label or label == _ALL_CLUBS_LABEL or label in seen:
            continue
        names.append(label)
        seen.add(label)
    return names


def _ffbridge_dataset_summary_line(
    *,
    selected_api_name: str,
    list_source: str,
    n_tournaments: int,
    processing_stats: dict,
    result_rows: int,
    builder_note: str = "",
) -> str:
    """One-line Elo dataset load summary for the main-page caption."""
    missing_ids = processing_stats.get("missing_ids", [])
    missing_str = str(missing_ids) if missing_ids else "none"
    parts = [
        f"API {selected_api_name}",
        f"tournament list {list_source}",
        f"cached {processing_stats.get('cached', 0)}",
        f"fetched {processing_stats.get('fetched', 0)}",
        f"missing results {missing_str}",
        f"provisional rows {processing_stats.get('provisional_rows', 0)}",
        f"{n_tournaments} tournaments",
        f"{result_rows:,} result rows",
    ]
    if builder_note:
        parts.append(builder_note)
    return " • ".join(parts)


def _ffbridge_footer_diagnostics_lines(st_module) -> list[str]:
    """Streamlit container + cache stats for the page footer."""
    lines = [footer_streamlit_app_diagnostics_line(st_module)]

    cache_line = get_cache_diagnostic_line("FFBRIDGE_CACHE_DIR")
    if cache_line.startswith("Cache (FFBRIDGE_CACHE_DIR):"):
        cache_line = "Cache — " + cache_line.split(":", 1)[1].strip()
    lines.append(cache_line)
    return lines


# URL query param -> sidebar widget session state.
# Keys are short, URL-friendly names; session_key matches the widget's `key=...`.
FFBRIDGE_URL_PARAMS = {
    "tournament": {
        "session_key": "elo_tournament_selectbox",
        "parser": str,
        "default": "All Tournaments",
    },
    "club": {
        "session_key": "elo_club_selectbox",
        "parser": str,
        "default": _ALL_CLUBS_LABEL,
    },
    "name": {
        "session_key": "elo_name_filter",
        "parser": str,
        "default": "",
    },
    "player_number": {
        "session_key": "elo_player_number_filter",
        "parser": str,
        "default": "",
    },
    "date_range": {
        "session_key": "ffbridge_date_range",
        "parser": str,
        "valid_values": _DATE_RANGE_OPTIONS,
        "default": "All time",
    },
    "rating": {
        "session_key": "elo_rating_type",
        "parser": str,
        "valid_values": ("Players", "Pairs"),
        "default": "Players",
    },
    "score": {
        "session_key": "elo_score_type",
        "parser": str,
        "valid_values": ("Scratch", "Handicap"),
        "default": "Scratch",
    },
    "top_n": {
        "session_key": "elo_top_n",
        "parser": coerce_int(50, 5000, 50),
        "default": 250,
    },
    "min_games": {
        "session_key": "elo_min_games",
        "parser": coerce_int(1, 100),
        "default": 10,
    },
    "prior_sessions": {
        "session_key": "elo_prior_sessions",
        "parser": coerce_int(0, 1000),
        "default": 50,
    },
    # Replay robots placed on the scratch Players leaderboard: comma-separated short names (MortyAI); none by default.
    "replays": {
        "session_key": "ffbridge_replays",
        "parser": str,
        "default": "",
    },
}

# What a replay robot is, for the sidebar list and the tinted rows.
REPLAY_TOOLTIP = (
    "Robots that didn't play these sessions. Morty AI, our robot, bid one partnership's hands on every board of a "
    "sample of real simultaneous sessions (robots bid the other hands, since FFBridge records no auctions), its "
    "contracts were scored with average card play against every real table, and it is rated against the real "
    "players' ratings, which never change. Scratch only. Its rank, in parentheses, shows where it would have placed."
)


def _shadow_ratings() -> dict | None:
    root = pathlib.Path(os.environ.get("DATA_ROOT") or (pathlib.Path(__file__).resolve().parent / "data"))
    return ffbridge_shadows.load_ratings(root)


def _replay_robot_list() -> None:
    """The checkable list of replay robots (none ticked by default); ffbridge_replays (URL "replays") holds the
    ticked short names."""
    if "_ffbridge_replays_seeded" not in st.session_state:
        wanted = ffbridge_shadows.parse_ids(st.session_state.get("ffbridge_replays", ""))
        for pid, meta in ffbridge_shadows.SHADOW_ROBOTS.items():
            st.session_state[f"ffbridge_replay_{meta['short']}"] = pid in wanted
        st.session_state._ffbridge_replays_seeded = True
    st.markdown("**Replay robots**", help=REPLAY_TOOLTIP)
    picked = []
    for pid, meta in ffbridge_shadows.SHADOW_ROBOTS.items():
        if st.checkbox(meta["name"], key=f"ffbridge_replay_{meta['short']}",
                       help=f"{REPLAY_TOOLTIP}\n\nShown on the scratch Players leaderboard."):
            picked.append(meta["short"])
    st.session_state.ffbridge_replays = ",".join(picked)


def _replay_robot_line(info: dict, top_n: int) -> str:
    place = (f"below the top {top_n} (about the {info['percentile']:g}th percentile of rated players)"
             if info["below_list"] else f"as if ranked {info['as_if_rank']}")
    return (f"**{info['name']}**: Elo **{info['score']}** ({info['score_lo']} to {info['score_hi']}, 95%), "
            f"{info['title']}, {place}. Rated on {info['sessions']:,} simultaneous sessions ({info['boards']:,} boards, "
            f"{info['first']} to {info['last']}), a sample; it scored {info['robot_pct']:.1f}%.")


def _place_replay_robots(top_players: pl.DataFrame, *, top_n: int, use_handicap: bool, identity_search: bool,
                         prior_anchor: float | None, prior_sessions: int) -> tuple[pl.DataFrame, list[dict]]:
    ids = ffbridge_shadows.parse_ids(st.session_state.get("ffbridge_replays", ""))
    if not ids:
        return top_players, []
    ratings = _shadow_ratings()
    note = ffbridge_shadows.note_for(ids, rating_type="Players", use_handicap=use_handicap,
                                     identity_search=identity_search, ratings=ratings)
    if note:
        st.caption(f"🤖 {note}")
        return top_players, []
    out, infos = ffbridge_shadows.shadow_rows(top_players, ratings, ids, top_n, "Player_Elo", prior_anchor, prior_sessions)
    for info in infos:
        st.info("🤖 Replay robot (tinted row). " + _replay_robot_line(info, top_n))
    with st.expander("What a replay robot is"):
        st.markdown(REPLAY_TOOLTIP)
        for c in ffbridge_shadows.CAVEATS:
            st.markdown(f"- {c}")
    return out, infos



@st.fragment
def _ffbridge_leaderboard_panel(metric_m2, metric_m3, metric_m4) -> None:
    # Fragment remounts on Scratch/Handicap (and other session-state) changes so
    # AgGrid re-renders without re-running the full dataset load path.
    _load_debug_log("leaderboard panel started")
    ctx = st.session_state.get("_ff_lb_ctx")
    if not ctx:
        _load_debug_log("leaderboard panel: no _ff_lb_ctx; skipping")
        return
    score_type = st.session_state.get("elo_score_type", "Scratch")
    use_handicap = score_type == "Handicap"
    session_count_note = " (handicapped only)" if use_handicap else ""
    results_df = _filter_score_available(ctx["results_df"], use_handicap)
    quality_players, quality_pairs, quality_status = (
        _cached_filtered_quality_sidecars(results_df)
    )
    _load_debug_log(
        f"leaderboard panel: quality sidecars ready (handicap={use_handicap})"
    )
    rating_type = ctx["rating_type"]
    simultaneous_type = ctx["simultaneous_type"]
    club_filter = ctx["club_filter"]
    name_filter = ctx["name_filter"]
    player_number_filter = ctx["player_number_filter"]
    date_range_choice = ctx.get("date_range_choice", "All time")
    top_n = ctx["top_n"]
    min_games = ctx["min_games"]
    prior_sessions = ctx["prior_sessions"]
    if results_df.is_empty():
        st.info("No results found for the selected filters.")
        return
    provisional_rows = (
        results_df.filter(pl.col("score_status") == "provisional").height
        if "score_status" in results_df.columns
        else 0
    )
    st.caption(
        "Avg_Scratch is the arithmetic mean of Scratch_% values used in this "
        "filtered rating sample."
    )
    if provisional_rows:
        st.warning(
            f"{provisional_rows} result row(s) use provisional club scores. "
            "They will be replaced and Elo replayed after national publication."
        )
    if date_range_choice != "All time":
        dr_from = ctx.get("date_from")
        dr_to = ctx.get("date_to")
        if dr_from and dr_to:
            st.caption(f"Date range: {date_range_choice} ({dr_from} to {dr_to})")
        elif dr_from:
            st.caption(f"Date range: {date_range_choice} (from {dr_from})")
        else:
            st.caption(f"Date range: {date_range_choice}")
    if rating_type == "Players":
        active_count, avg_games, highest_elo = ctx["player_metrics_hc"] if use_handicap else ctx["player_metrics_sc"]
    else:
        active_count, avg_games, highest_elo = ctx["pair_metrics_hc"] if use_handicap else ctx["pair_metrics_sc"]
    metric_m2.markdown(
        f'<div class="metric-card"><small>{"Active Players" if rating_type == "Players" else "Active Pairs"}</small><br>'
        f'<span style="font-size:1.4rem; color:#ffc107; font-weight:700;">{active_count}</span></div>',
        unsafe_allow_html=True,
    )
    metric_m3.markdown(
        f'<div class="metric-card"><small>{"Avg Games" if rating_type == "Players" else "Avg Games/Pair"}</small><br>'
        f'<span style="font-size:1.4rem; color:#ffc107; font-weight:700;">{avg_games:.1f}</span></div>',
        unsafe_allow_html=True,
    )
    highest_elo_display = 0 if highest_elo is None or not math.isfinite(highest_elo) else round(highest_elo)
    metric_m4.markdown(
        f'<div class="metric-card"><small>{"Highest Elo" if rating_type == "Players" else "Highest Pair Elo"}</small><br>'
        f'<span style="font-size:1.4rem; color:#ffc107; font-weight:700;">{highest_elo_display}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.session_state.full_results_df = results_df
    # Developer Settings: foresight z-score columns (foresight.py).
    foresight_players = foresight_pairs = None
    if st.session_state.get("ffbridge_show_foresight", False) and not results_df.is_empty():
        foresight_players, foresight_pairs, foresight_status = _cached_foresight_stats(results_df)
        st.caption(foresight_caption(foresight_status))
    # Display tables
    if rating_type == "Players":
        if not results_df.is_empty():
            _load_debug_log("leaderboard panel: running top players SQL (hc+sc)")
            hc_players, sc_players, sql_h, sql_s, anchor_h, anchor_s = _cached_top_players_both(
                results_df, top_n, min_games, int(prior_sessions),
                quality_players, foresight_players,
            )
            _load_debug_log(
                f"leaderboard panel: top players ready "
                f"(hc={hc_players.height}, sc={sc_players.height} rows)"
            )
            top_players = hc_players if use_handicap else sc_players
            sql_query = sql_h if use_handicap else sql_s
            prior_anchor = anchor_h if use_handicap else anchor_s
            if "Quality_Rank" in top_players.columns:
                st.caption(
                    f"Quality data through {ctx['quality_status']['cutoff']}."
                )

            if prior_sessions > 0 and prior_anchor is not None:
                st.caption(
                    f"Headline shows **Published Elo** (Bayesian-shrunk toward "
                    f"median of qualifying players ≈ {prior_anchor:.0f}, "
                    f"prior_sessions={prior_sessions}). `{'HC_' if use_handicap else ''}Player_Elo_Raw` "
                    f"column shown alongside."
                )
            elif prior_sessions > 0:
                st.caption("Shrinkage unavailable: no qualifying players to anchor the prior. Headline shows Raw Elo.")
            else:
                st.caption("Shrinkage disabled (prior_sessions=0). Headline shows Raw Elo.")

            st.caption(
                " Elo is shown on a chess-style scale, 1500 + 400 × (rating − mean) / SD, with the "
                "mean and SD fixed (players with 5+ sessions, frozen 2026-12-17, rechecked quarterly), "
                "so your number moves only when your rating does. The **Title** column uses "
                "standard bands (≥2400 IM, ≥2500 GM, ≥2600 SGM)."
            )
            st.caption(
                "**Clone_Elo** is the rating this player would have partnered "
                "with a copy of themselves. **Clone_Pct** is the matchpoint "
                "percentage that rating implies. Ratings stay blank below 20 "
                "sessions or 3 partners, and when a player cannot be separated "
                "from their only partner."
            )

            if sql_query:
                _show_sql_query_block(sql_query)

            if not top_players.is_empty():
                try:
                    top_players = filter_ffbridge_leaderboard(
                        top_players,
                        rating_type="Players",
                        player_name=name_filter,
                        player_number=player_number_filter,
                    )
                except ValueError as exc:
                    st.warning(str(exc))
                top_players, replay_infos = _place_replay_robots(
                    top_players, top_n=int(top_n), use_handicap=use_handicap,
                    identity_search=bool(str(name_filter or "").strip() or str(player_number_filter or "").strip()),
                    prior_anchor=prior_anchor, prior_sessions=int(prior_sessions),
                )

                if not top_players.is_empty():
                    st.caption("Click a row to view player's tournament history")
                    # Create dynamic key based on filter parameters to reset selection when data changes
                    replays_key = st.session_state.get("ffbridge_replays", "") or ""
                    dynamic_key = _leaderboard_aggrid_key(
                        "players", rating_type, simultaneous_type,
                        club_filter, top_n, min_games, name_filter,
                        player_number_filter, int(prior_sessions),
                        date_range_choice, score_type + (f"_replays_{replays_key}" if replays_key else ""),
                    )
                    _load_debug_log(f"leaderboard panel: rendering AgGrid ({top_players.height} rows)")
                    grid_response = build_selectable_aggrid(
                        top_players, dynamic_key, render_links=False, persist_sort=True,
                    )
                    _load_debug_log("leaderboard panel: AgGrid render returned")

                    selected_rows = grid_response.get('selected_rows', None)
                    if selected_rows is not None and len(selected_rows) > 0:
                        selected_row = selected_rows.iloc[0] if hasattr(selected_rows, 'iloc') else selected_rows[0]
                        player_ids = _grid_player_ids(selected_row.get('Player_ID'))
                        player_name = selected_row.get('Player_Name', 'Unknown')
                        player_id = player_ids[0] if player_ids else None

                        if player_id and ffbridge_shadows.is_shadow(player_id):
                            st.markdown(f"#### {player_name}")
                            st.markdown(REPLAY_TOOLTIP)
                            for info in replay_infos:
                                if info["player_id"] == player_id:
                                    st.markdown(_replay_robot_line(info, int(top_n)))
                            for c in ffbridge_shadows.CAVEATS:
                                st.markdown(f"- {c}")
                        elif player_ids and not results_df.is_empty():
                            scroll_to_here(f"ffbridge:player:{player_id}")
                            st.markdown(f"#### Session History: **{player_name}** ({player_id})")
                            id_match = pl.col('player1_id').cast(pl.Utf8).is_in(player_ids) | pl.col('player2_id').cast(pl.Utf8).is_in(player_ids)
                            player_results = results_df.filter(id_match).sort('date', descending=True)

                            if not player_results.is_empty():
                                cols_to_select = [
                                    pl.col('date').str.slice(0, 10).alias('Date'),
                                    pl.col('tournament_id').alias('Event_ID'),
                                    _ffbridge_results_url_expr(),
                                    pl.when(pl.col('player1_id') == str(player_id))
                                      .then(pl.col('player2_name'))
                                      .otherwise(pl.col('player1_name'))
                                      .alias('Partner'),
                                    *[
                                        pl.col(column)
                                        .cast(pl.Float64, strict=False)
                                        .round(2)
                                        .alias(column)
                                        for column in (
                                            'Club_Scratch_Pct',
                                            'Club_Handicap_Pct',
                                            'National_Scratch_Pct',
                                            'National_Handicap_Pct',
                                        )
                                    ],
                                    *[
                                        pl.col(column)
                                        .cast(pl.Int64, strict=False)
                                        .alias(column)
                                        for column in (
                                            'Club_Scratch_Rank',
                                            'Club_Handicap_Rank',
                                            'National_Scratch_Rank',
                                            'National_Handicap_Rank',
                                        )
                                    ],
                                    pl.col('Theoretical_Rank')
                                    .cast(pl.Int64, strict=False),
                                    (pl.col('iv_bonus') if 'iv_bonus' in player_results.columns else pl.lit(None, dtype=pl.Float64)).cast(pl.Float64, strict=False).round(1).alias('IV_Bonus'),
                                    ((pl.col('handicap_field_strength') if use_handicap else pl.col('scratch_field_strength')) if (('handicap_field_strength' if use_handicap else 'scratch_field_strength') in player_results.columns) else pl.lit(None, dtype=pl.Float64)).cast(pl.Float64, strict=False).round(3).alias('Field_Strength'),
                                    (pl.col('score_status') if 'score_status' in player_results.columns else pl.lit('official')).alias('Score_Status'),
                                    _resolved_score_source_expr(use_handicap).alias('Score_Source'),
                                    pl.col('Scoring_Mode'),
                                    (pl.col('score_source_url') if 'score_source_url' in player_results.columns else pl.lit(None, dtype=pl.Utf8)).alias('Score_Source_URL'),
                                    _resolved_score_expr(use_handicap)
                                    .cast(pl.Float64, strict=False)
                                    .round(2)
                                    .alias('Pct_Used'),
                                ]
                                # Add current IV (note: this is current IV, not IV at tournament time)
                                if 'pair_iv' in player_results.columns:
                                    cols_to_select.append(pl.col('pair_iv').alias('Current_Pair_IV'))
                                # Select the clicked player's Elo, regardless of whether
                                # that player occupies player1 or player2 in this result.
                                elo_prefix = 'handicap' if use_handicap else 'scratch'
                                p1_before = f'player1_{elo_prefix}_elo_before'
                                p2_before = f'player2_{elo_prefix}_elo_before'
                                p1_after = f'player1_{elo_prefix}_elo_after'
                                p2_after = f'player2_{elo_prefix}_elo_after'
                                if all(
                                    column in player_results.columns
                                    for column in (p1_before, p2_before, p1_after, p2_after)
                                ):
                                    selected_before = (
                                        pl.when(pl.col('player1_id') == str(player_id))
                                        .then(pl.col(p1_before))
                                        .otherwise(pl.col(p2_before))
                                    )
                                    selected_after = (
                                        pl.when(pl.col('player1_id') == str(player_id))
                                        .then(pl.col(p1_after))
                                        .otherwise(pl.col(p2_after))
                                    )
                                    cols_to_select.extend(
                                        [
                                            selected_before.round(0).alias('Elo_Before'),
                                            selected_after.round(0).alias('Elo_After'),
                                            (selected_after - selected_before)
                                            .round(0)
                                            .alias('Elo_Delta'),
                                        ]
                                    )

                                # Also keep helper columns for URL construction and opponent lookup.
                                helper_cols = [pl.col('pair_id').alias('_pair_id')]
                                if 'team_id' in player_results.columns:
                                    helper_cols.append(pl.col('team_id').alias('_team_id'))
                                if 'club_id' in player_results.columns:
                                    helper_cols.append(pl.col('club_id').alias('_club_id'))
                                detail_df = player_results.select(cols_to_select + helper_cols)

                                st.caption(
                                    f"{detail_df.height} sessions{session_count_note} — click a session "
                                    "to see tournament opponents"
                                )
                                st.markdown("#### Sessions")
                                hidden = tuple(
                                    column
                                    for column in ('_pair_id', '_team_id', '_club_id')
                                    if column in detail_df.columns
                                )
                                selected_session = _render_ffbridge_session_summary(
                                    detail_df,
                                    key=f"sessions_player_{player_id}_{rating_type}_{score_type}",
                                    hidden_columns=hidden,
                                )

                                if selected_session is not None:
                                    scroll_to_here(f"ffbridge:session:{selected_session.get('Event_ID', '')}:{selected_session.get('_pair_id', '')}")
                                    event_id = str(selected_session.get('Event_ID', ''))
                                    row_pair_id = selected_session.get('_pair_id')
                                    if event_id:
                                        _show_tournament_opponents(
                                            results_df,
                                            event_id,
                                            exclude_pair_id=(
                                                str(row_pair_id)
                                                if row_pair_id is not None
                                                else None
                                            ),
                                        )

                                # 4th df: partner aggregation across all tournaments
                                display_detail = detail_df.drop(list(hidden)) if hidden else detail_df
                                _show_partner_aggregation(display_detail, key_suffix=f"player_{player_id}_{score_type}")

                                # Opponent History Details + Opponent Summary
                                _show_opponent_history(results_df, player_results, exclude_id=str(player_id), exclude_mode='player', key_suffix=f"player_{player_id}_{score_type}")
                                _show_opponent_summary(results_df, player_results, exclude_id=str(player_id), exclude_mode='player', key_suffix=f"player_{player_id}_{score_type}")
                            else:
                                st.info("No results in selected tournaments.")

                    st.session_state.display_df = top_players
                    st.session_state.report_title = f"FFBridge Top Players - {datetime.now().strftime('%Y-%m-%d')}"
                else:
                    if player_number_filter and player_number_filter.strip():
                        st.info(
                            f"No players match player number '{player_number_filter.strip()}'."
                        )
                    elif name_filter and name_filter.strip():
                        st.info(f"No players match the name filter '{name_filter}'.")
                    else:
                        st.info(f"No players match the minimum requirement of {min_games} games.")
            else:
                st.info(f"No players match the minimum requirement of {min_games} games.")
    else:
        if not results_df.is_empty():
            _load_debug_log("leaderboard panel: running top pairs SQL (hc+sc)")
            hc_pairs, sc_pairs, sql_h, sql_s, anchor_h, anchor_s = _cached_top_pairs_both(
                results_df, top_n, min_games, int(prior_sessions),
                quality_pairs, foresight_pairs,
            )
            _load_debug_log(
                f"leaderboard panel: top pairs ready "
                f"(hc={hc_pairs.height}, sc={sc_pairs.height} rows)"
            )
            top_pairs = hc_pairs if use_handicap else sc_pairs
            sql_query = sql_h if use_handicap else sql_s
            prior_anchor = anchor_h if use_handicap else anchor_s
            if "Quality_Rank" in top_pairs.columns:
                st.caption(
                    f"Quality data through {ctx['quality_status']['cutoff']}."
                )

            if prior_sessions > 0 and prior_anchor is not None:
                st.caption(
                    f"Headline shows **Published Elo** (Bayesian-shrunk toward "
                    f"median of qualifying pairs ≈ {prior_anchor:.0f}, "
                    f"prior_sessions={prior_sessions}). `{'HC_' if use_handicap else ''}Pair_Elo_Raw` "
                    f"column shown alongside."
                )
            elif prior_sessions > 0:
                st.caption("Shrinkage unavailable: no qualifying pairs to anchor the prior. Headline shows Raw Elo.")
            else:
                st.caption("Shrinkage disabled (prior_sessions=0). Headline shows Raw Elo.")

            st.caption(
                " Elo is shown on a chess-style scale, 1500 + 400 × (rating − mean) / SD, with the "
                "mean and SD fixed (players with 5+ sessions, frozen 2026-12-17, rechecked quarterly), "
                "so your number moves only when your rating does. The **Title** column uses "
                "standard bands (≥2400 IM, ≥2500 GM, ≥2600 SGM)."
            )

            if sql_query:
                _show_sql_query_block(sql_query)

            if not top_pairs.is_empty():
                try:
                    top_pairs = filter_ffbridge_leaderboard(
                        top_pairs,
                        rating_type="Pairs",
                        player_name=name_filter,
                        player_number=player_number_filter,
                    )
                except ValueError as exc:
                    st.warning(str(exc))

                if not top_pairs.is_empty():
                    st.caption("Click a row to view pair's tournament history")
                    # Create dynamic key based on filter parameters to reset selection when data changes
                    dynamic_key = _leaderboard_aggrid_key(
                        "pairs", rating_type, simultaneous_type,
                        club_filter, top_n, min_games, name_filter,
                        player_number_filter, int(prior_sessions),
                        date_range_choice, score_type,
                    )
                    _load_debug_log(f"leaderboard panel: rendering AgGrid ({top_pairs.height} rows)")
                    grid_response = build_selectable_aggrid(
                        top_pairs, dynamic_key, render_links=False, persist_sort=True,
                    )
                    _load_debug_log("leaderboard panel: AgGrid render returned")

                    selected_rows = grid_response.get('selected_rows', None)
                    if selected_rows is not None and len(selected_rows) > 0:
                        selected_row = selected_rows.iloc[0] if hasattr(selected_rows, 'iloc') else selected_rows[0]
                        pair_id = selected_row.get('Pair_ID')
                        pair_name = selected_row.get('Pair_Name', 'Unknown')

                        if pair_id and not results_df.is_empty():
                            scroll_to_here(f"ffbridge:pair:{pair_id}")
                            st.markdown(f"#### Session History: **{pair_name}**")

                            pair_results = results_df.filter(
                                pl.col('pair_id') == str(pair_id)
                            ).sort('date', descending=True)

                            if not pair_results.is_empty():
                                cols_to_select = [
                                    pl.col('date').str.slice(0, 10).alias('Date'),
                                    pl.col('tournament_id').alias('Event_ID'),
                                    _ffbridge_results_url_expr(),
                                    *[
                                        pl.col(column)
                                        .cast(pl.Float64, strict=False)
                                        .round(2)
                                        .alias(column)
                                        for column in (
                                            'Club_Scratch_Pct',
                                            'Club_Handicap_Pct',
                                            'National_Scratch_Pct',
                                            'National_Handicap_Pct',
                                        )
                                    ],
                                    *[
                                        pl.col(column)
                                        .cast(pl.Int64, strict=False)
                                        .alias(column)
                                        for column in (
                                            'Club_Scratch_Rank',
                                            'Club_Handicap_Rank',
                                            'National_Scratch_Rank',
                                            'National_Handicap_Rank',
                                        )
                                    ],
                                    pl.col('Theoretical_Rank')
                                    .cast(pl.Int64, strict=False),
                                    (pl.col('iv_bonus') if 'iv_bonus' in pair_results.columns else pl.lit(None, dtype=pl.Float64)).cast(pl.Float64, strict=False).round(1).alias('IV_Bonus'),
                                    ((pl.col('handicap_field_strength') if use_handicap else pl.col('scratch_field_strength')) if (('handicap_field_strength' if use_handicap else 'scratch_field_strength') in pair_results.columns) else pl.lit(None, dtype=pl.Float64)).cast(pl.Float64, strict=False).round(3).alias('Field_Strength'),
                                    (pl.col('score_status') if 'score_status' in pair_results.columns else pl.lit('official')).alias('Score_Status'),
                                    _resolved_score_source_expr(use_handicap).alias('Score_Source'),
                                    pl.col('Scoring_Mode'),
                                    (pl.col('score_source_url') if 'score_source_url' in pair_results.columns else pl.lit(None, dtype=pl.Utf8)).alias('Score_Source_URL'),
                                    _resolved_score_expr(use_handicap)
                                    .cast(pl.Float64, strict=False)
                                    .round(2)
                                    .alias('Pct_Used'),
                                ]
                                # Add current IV (note: this is current IV, not IV at tournament time)
                                if 'pair_iv' in pair_results.columns:
                                    cols_to_select.append(pl.col('pair_iv').alias('Current_Pair_IV'))
                                # Dynamically select Pair Elo based on current use_handicap setting
                                pair_elo_col = 'pair_handicap_elo' if use_handicap else 'pair_scratch_elo'
                                pair_elo_alias = 'HC_Pair_Elo' if use_handicap else 'Pair_Elo'
                                if pair_elo_col in pair_results.columns:
                                    cols_to_select.append(pl.col(pair_elo_col).round(0).alias(pair_elo_alias))
                                elif 'pair_elo' in pair_results.columns:
                                    cols_to_select.append(pl.col('pair_elo').round(0).alias(pair_elo_alias))

                                # Keep helper columns for URL construction; hidden from display.
                                helper_cols = []
                                if 'team_id' in pair_results.columns:
                                    helper_cols.append(pl.col('team_id').alias('_team_id'))
                                if 'club_id' in pair_results.columns:
                                    helper_cols.append(pl.col('club_id').alias('_club_id'))
                                detail_df = pair_results.select(cols_to_select + helper_cols)

                                st.caption(
                                    f"{detail_df.height} sessions{session_count_note} — click a session "
                                    "to see tournament opponents"
                                )
                                st.markdown("#### Sessions")
                                hidden = tuple(
                                    column
                                    for column in ('_team_id', '_club_id')
                                    if column in detail_df.columns
                                )
                                selected_session = _render_ffbridge_session_summary(
                                    detail_df,
                                    key=f"sessions_pair_{pair_id}_{rating_type}_{score_type}",
                                    hidden_columns=hidden,
                                )

                                if selected_session is not None:
                                    scroll_to_here(f"ffbridge:session:{selected_session.get('Event_ID', '')}:{selected_session.get('_pair_id', '')}")
                                    event_id = str(selected_session.get('Event_ID', ''))
                                    if event_id:
                                        _show_tournament_opponents(
                                            results_df,
                                            event_id,
                                            exclude_pair_id=str(pair_id),
                                        )

                                # 4th df: club aggregation across all tournaments
                                display_detail = detail_df.drop(list(hidden)) if hidden else detail_df
                                _show_club_aggregation(display_detail, results_df, str(pair_id), key_suffix=f"pair_{pair_id}_{score_type}")

                                # Opponent History Details + Opponent Summary
                                _show_opponent_history(results_df, pair_results, exclude_id=str(pair_id), exclude_mode='pair', key_suffix=f"pair_{pair_id}_{score_type}")
                                _show_opponent_summary(results_df, pair_results, exclude_id=str(pair_id), exclude_mode='pair', key_suffix=f"pair_{pair_id}_{score_type}")
                            else:
                                st.info("No detailed results found for this pair.")

                    st.session_state.display_df = top_pairs
                    st.session_state.report_title = f"FFBridge Top Pairs - {datetime.now().strftime('%Y-%m-%d')}"
                else:
                    if player_number_filter and player_number_filter.strip():
                        st.info(
                            f"No pairs include player number '{player_number_filter.strip()}'."
                        )
                    elif name_filter and name_filter.strip():
                        st.info(f"No pairs match the name filter '{name_filter}'.")
                    else:
                        st.info(f"No pairs match the minimum requirement of {min_games} games.")
            else:
                st.info(f"No pairs match the minimum requirement of {min_games} games.")

    clear_row_click_hourglass()
    _load_debug_log("leaderboard panel complete")


# -------------------------------
# Main UI
# -------------------------------
def main():
    st.set_page_config(
        page_title="Unofficial FFBridge Elo Ratings Playground",
        page_icon=ASSISTANT_LOGO_URL,
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    initialize_session_state()

    # Apply URL query params -> session state BEFORE widgets render (first run only).
    init_url_params_to_state(st, FFBRIDGE_URL_PARAMS)

    # Apply common theme
    apply_app_theme(st)
    widen_scrollbars()
    if faq_requested(st):
        render_faq_page(st, "ffbridge", "FFBridge Elo Ratings")
        render_app_footer(st, source_line="Data sourced from FFBridge published results", diagnostics_lines=[])
        return

    # -------------------------------
    # Sidebar Controls
    # -------------------------------
    with st.sidebar:
        st.sidebar.markdown(
            (
                '<div style="display:flex;align-items:center;gap:0.6rem;margin:0 0 0.75rem 0;">'
                f'<img src="{ASSISTANT_LOGO_URL}" alt="Morty" width="40" height="40" '
                'style="width:2.5rem;height:2.5rem;border-radius:50%;flex:0 0 auto;">'
                '<div style="font-size:1.05rem;font-weight:700;line-height:1.25;">FFBridge Elo Ratings</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Build:{st.session_state.app_datetime}")
        st.sidebar.markdown("[What is Elo Rating?](https://en.wikipedia.org/wiki/Elo_rating_system)")
        st.sidebar.markdown(f"[FAQ: questions players ask]({FAQ_LINK})")

        st.radio(
            "Elo Based On",
            ["Scratch", "Handicap"],
            index=0,
            key="elo_score_type",
            horizontal=True,
            help="Choose which percentage to use for Elo calculations (rankings always sorted by Elo)",
        )

        rating_type = st.radio(
            "Ranking Type",
            ["Players", "Pairs"],
            index=0,
            key="elo_rating_type",
            horizontal=True,
            help="Switch between individual and partnership rankings"
        )

        # Lancelot-only in the UI. Classic stays in API_BACKENDS for later
        # removal; do not expose a sidebar selector (or honor ?api=).
        selected_api_name = "FFBridge Lancelot API"
        st.session_state.selected_api = selected_api_name
        st.session_state.selected_api_widget = selected_api_name
        api_module = API_BACKENDS[selected_api_name]
        
        # Check authentication if required; auto-fallback to Lancelot for easier deployment.
        if api_module.REQUIRES_AUTH and not api_module.is_authenticated():
            fallback_api = "FFBridge Lancelot API"
            if fallback_api in API_BACKENDS:
                st.warning("Classic API auth missing. Automatically using Lancelot API.")
                st.session_state.selected_api = fallback_api
                st.session_state.selected_api_widget = fallback_api
                selected_api_name = fallback_api
                api_module = API_BACKENDS[selected_api_name]
            else:
                st.error("**Authentication Error**")
                st.markdown(api_module.get_auth_error_message())
                return
        
        # Tournament selection
        series_names = api_module.SERIES_NAMES
        valid_series_ids = api_module.VALID_SERIES_IDS
        # Handicap tournament IDs that should have ' (H)' appended
        handicap_tournament_ids = {3, 4, 5, 384, 386}
        # Create list of (label, id) tuples for sorting
        tournament_items = [("All Tournaments", "all")]
        tournament_items.extend([
            (series_names[k] + (' (H)' if k in handicap_tournament_ids else ''), k)
            for k in valid_series_ids
        ])
        # Sort by label alphabetically, keeping "all" first
        all_item = tournament_items[0]
        other_items = sorted(tournament_items[1:], key=lambda x: x[0])
        tournament_items = [all_item] + other_items
        # Extract sorted lists
        tournament_labels = [item[0] for item in tournament_items]
        tournament_options_list = [item[1] for item in tournament_items]
        
        if "elo_tournament_selectbox" not in st.session_state:
            st.session_state.elo_tournament_selectbox = tournament_labels[0]
        
        if st.session_state.elo_tournament_selectbox not in tournament_labels:
            st.session_state.elo_tournament_selectbox = tournament_labels[0]
        
        selected_tournament_label = st.selectbox(
            "Filter by Tournament",
            options=tournament_labels,
            key="elo_tournament_selectbox",
            help="Select which simultaneous tournaments to analyze"
        )
        
        simultaneous_type = tournament_options_list[tournament_labels.index(selected_tournament_label)]
        
        club_options = _ffbridge_club_select_options()
        if "elo_club_selectbox" not in st.session_state:
            st.session_state.elo_club_selectbox = _ALL_CLUBS_LABEL
        # Migrate leftover text-input / URL values that are not in the list.
        if st.session_state.elo_club_selectbox not in club_options:
            st.session_state.elo_club_selectbox = _ALL_CLUBS_LABEL
        selected_club = st.selectbox(
            "Filter by Club",
            options=club_options,
            key="elo_club_selectbox",
            help="Filter results to show only players/pairs from a specific club",
        )
        club_filter = "" if selected_club == _ALL_CLUBS_LABEL else selected_club
        
        if "elo_player_query" not in st.session_state:
            number = str(st.session_state.get("elo_player_number_filter") or "").strip()
            name = str(st.session_state.get("elo_name_filter") or "").strip()
            st.session_state.elo_player_query = number or name
        player_query = st.text_input(
            "Player number or name",
            key="elo_player_query",
            placeholder="9500754 or Robert Salita",
            help=(
                "One box. Digits match a license, Lancelot, or Classic/migration ID. "
                "Anything else is a fuzzy name. For pairs, either partner matches."
            ),
        )
        name_filter, player_number_filter = split_player_query(player_query)
        st.session_state.elo_name_filter = name_filter
        st.session_state.elo_player_number_filter = player_number_filter

        date_range_choice = st.selectbox(
            "Date range",
            options=list(_DATE_RANGE_OPTIONS),
            index=0,
            key="ffbridge_date_range",
            help=(
                "Restrict rankings and detail to sessions in this window. "
                "FFBridge years run July 1–May 31 (ratings adjust each July 1)."
            ),
        )
        date_from, date_to = _date_range_bounds(date_range_choice)

        # IV fetching is always enabled (cached, refreshes monthly on 15th)
        fetch_iv = True
        
        # Number of results
        top_n = st.slider(
            "Show Top N",
            min_value=50,
            max_value=5000,
            value=250,
            step=50,
            key="elo_top_n"
        )
        
        # Minimum games
        min_games = st.slider(
            "Minimum Games",
            min_value=1,
            max_value=100,
            value=10,
            key="elo_min_games",
            help="Minimum tournaments played to appear in rankings"
        )

        prior_sessions = st.slider(
            "Shrinkage Prior (sessions)",
            min_value=0,
            max_value=200,
            value=50,
            step=5,
            key="elo_prior_sessions",
            help=(
                "Bayesian shrinkage prior weight in 'sessions equivalent'. "
                "Higher values pull less-played players/pairs toward the "
                "global median rating, dampening leaderboard noise from "
                "small-sample outliers. 0 disables shrinkage (headline shows Raw Elo)."
            ),
        )

        _replay_robot_list()

        # PDF Export
        generate_pdf = st.button("Export Report to PDF File", width='stretch')
        st.caption("PDF uses the leaderboard's last column sort.")
        st.sidebar.markdown('<p style="color: #ffc107; font-weight: 600;">Other Morty websites</p>', unsafe_allow_html=True)
        st.sidebar.markdown("[Bridge Chatbot](https://chat.7nt.info)")
        st.sidebar.markdown("[ACBL Elo Ratings](https://acbl-elo.7nt.info)")
        st.sidebar.markdown("[ACBL Postmortem](https://acbl.postmortem.chat)")
        st.sidebar.markdown("[ACBL Statistics](https://acbl-stats.7nt.info)")
        st.sidebar.markdown("[FFBridge Elo Ratings](https://ffbridge-elo.7nt.info)")
        st.sidebar.markdown("[FFBridge Postmortem](https://ffbridge.postmortem.chat)")
        st.sidebar.markdown("[FFBridge Statistics](https://ffbridge-stats.7nt.info)")
        st.sidebar.markdown("[PBN/LIN Postmortem](https://pbn.postmortem.chat)")

        st.sidebar.markdown("---")
        # Bound by key to st.session_state.show_sql_query (initialized False).
        st.sidebar.checkbox(
            "Show SQL query",
            key="show_sql_query",
            help="Show the SQL query above each table produced by SQL.",
        )

        with st.sidebar.expander("🔧 **Developer Settings**"):
            st.checkbox(
                "Show foresight columns",
                key="ffbridge_show_foresight",
                help=FORESIGHT_CHECKBOX_HELP,
            )

    # Persist current sidebar state to URL query params for shareable links.
    sync_state_to_url_params(st, FFBRIDGE_URL_PARAMS)

    # Header
    st.markdown(f"""
        <div style="text-align: center; padding: 0 0 1rem 0; margin-top: -2rem;">
            <h1 style="font-size: 2.8rem; margin-bottom: 0.2rem;">
                <img src="{ASSISTANT_LOGO_URL}" style="height: 2.5rem; vertical-align: middle; margin-right: 0.5rem;">
                Morty's Unofficial FFBridge Elo Ratings Playground
            </h1>
            <p style="color: #ffc107; font-size: 1.2rem; font-weight: 500; opacity: 0.9;">
                 {selected_tournament_label} using {selected_api_name}
            </p>
        </div>
    """, unsafe_allow_html=True)

    stats_placeholder = st.empty()

    # -------------------------------
    # Main Content
    # -------------------------------
    _load_debug_log("main content started", reset=True)

    try:
        _load_main_content(
            stats_placeholder=stats_placeholder,
            selected_api_name=selected_api_name,
            api_module=api_module,
            selected_tournament_label=selected_tournament_label,
            simultaneous_type=simultaneous_type,
            club_filter=club_filter,
            name_filter=name_filter,
            player_number_filter=player_number_filter,
            date_range_choice=date_range_choice,
            date_from=date_from,
            date_to=date_to,
            rating_type=rating_type,
            top_n=top_n,
            min_games=min_games,
            prior_sessions=prior_sessions,
            fetch_iv=fetch_iv,
            generate_pdf=generate_pdf,
        )
        _load_debug_log("main content complete")
    except Exception as exc:
        _load_debug_log(f"FAILED: {type(exc).__name__}: {exc}")
        if _FFBRIDGE_LOAD_DEBUG:
            import traceback
            traceback.print_exc()
        raise


def _load_main_content(
    *,
    stats_placeholder,
    selected_api_name: str,
    api_module,
    selected_tournament_label: str,
    simultaneous_type,
    club_filter: str,
    name_filter: str,
    player_number_filter: str,
    date_range_choice: str,
    date_from: Optional[str],
    date_to: Optional[str],
    rating_type: str,
    top_n: int,
    min_games: int,
    prior_sessions: int,
    fetch_iv: bool,
    generate_pdf: bool,
) -> None:
    """Load dataset, prepare leaderboard context, and render the main panel."""

    # Cache key includes API name to separate caches
    api_key = selected_api_name.replace(" ", "_")
    
    # Fetch all tournaments
    max_age_hours = float(os.environ.get("FFBRIDGE_ELO_MAX_AGE_HOURS", "20"))
    # Lancelot refreshes the series lists after SESSION_LIST_CACHE_HOURS and falls back to the last good
    # disk list if the API is empty. The builder asks for new lists itself, so no visitor waits for that.
    _load_debug_log("tournament list fetch")

    with st.spinner("Loading tournament data..."):
        all_tournaments, list_source = _fetch_tournament_list_resilient(
            api_module, force_refresh=False,
        )

        # Classic has been down for extended periods while tokens remain valid.
        # Fall back to Lancelot rather than erroring or triggering a doomed rebuild.
        if (
            not all_tournaments
            and selected_api_name == "FFBridge Classic API"
            and "FFBridge Lancelot API" in API_BACKENDS
        ):
            st.warning(
                "Classic API returned no tournaments (service may be unavailable). "
                "Falling back to Lancelot API."
            )
            selected_api_name = "FFBridge Lancelot API"
            api_module = API_BACKENDS[selected_api_name]
            api_key = selected_api_name.replace(" ", "_")
            st.session_state.selected_api = selected_api_name
            st.session_state.selected_api_widget = selected_api_name
            all_tournaments, list_source = _fetch_tournament_list_resilient(
                api_module, force_refresh=False,
            )
        
        if not all_tournaments:
            cache_age = _newest_persisted_age_hours(api_key, fetch_iv)
            age_label = "none" if cache_age is None else f"{cache_age:.1f}h"
            st.error(
                "Failed to retrieve tournament data. The on-disk session "
                f"cache and live API both returned empty (elo parquet age={age_label}). "
                "Check FFBRIDGE_CACHE_DIR and outbound access to the selected FFBridge API."
            )
            return
    _load_debug_log(f"tournament list ready ({len(all_tournaments)} tournaments, source={list_source})")

    n_tournaments = len(all_tournaments)
    prev_api_key = st.session_state.get("_ffbridge_loaded_api_key")
    if prev_api_key is not None and prev_api_key != api_key:
        print(
            f"[ffbridge] API changed ({prev_api_key} -> {api_key}); "
            "clearing in-process Elo dataset cache",
            flush=True,
        )
        load_ffbridge_elo_dataset.clear()
    builder_note = ""
    unusable = _elo_files_unusable(api_key, fetch_iv)
    if unusable:
        # Nothing to show yet: only this visitor has to wait for a build in the page.
        print(f"[ffbridge] rebuilding Elo dataset: {unusable}", flush=True)
        load_ffbridge_elo_dataset.clear()
        with st.spinner(f"Refreshing Elo ratings ({unusable})…"):
            dataset = compute_and_persist_elo_dataset(
                api_module, all_tournaments, api_key, fetch_iv, show_progress=True,
            )
    else:
        rebuild, rebuild_reason = _needs_elo_rebuild(
            api_key, fetch_iv, n_tournaments, all_tournaments, max_age_hours,
        )
        _load_debug_log(f"elo dataset path: rebuild={rebuild} reason={rebuild_reason or 'none'}")
        if rebuild and _build_elo_beside_the_page(selected_api_name, max_age_hours):
            builder_note = "newer results are being added and will show at one of your next clicks"
        # Load the full dataset once per process (shared across all sessions and
        # persisted to parquet). Both scratch and handicap Elo columns are stored;
        # the use_handicap-specific view is derived downstream.
        _load_debug_log("calling load_ffbridge_elo_dataset (cache_resource)")
        dataset = load_ffbridge_elo_dataset(
            api_module, all_tournaments, api_key, fetch_iv
        )
        # build_ffbridge_elo_parquets.py (or another process) may have replaced
        # the parquet since this process cached it; serve the newer build.
        disk_built_at = _persisted_built_at(api_key, fetch_iv)
        if disk_built_at is not None and dataset.get("built_at") != disk_built_at:
            print(
                f"[ffbridge] parquet rebuilt ({dataset.get('built_at')} -> "
                f"{disk_built_at}); reloading Elo dataset",
                flush=True,
            )
            load_ffbridge_elo_dataset.clear()
            dataset = load_ffbridge_elo_dataset(
                api_module, all_tournaments, api_key, fetch_iv
            )
        _load_debug_log("load_ffbridge_elo_dataset returned")
    st.session_state._ffbridge_loaded_api_key = api_key
    full_results_df = dataset['results_df']
    processing_stats = dataset['processing_stats']
    quality_players, quality_pairs, quality_status = _load_quality_sidecars()
    quality_summary = (
        f"quality available through {quality_status['cutoff']}"
        if quality_status["status"] == "available"
        else "quality unavailable"
    )

    stats_placeholder.caption(
        "Elo dataset — "
        + _ffbridge_dataset_summary_line(
            selected_api_name=selected_api_name,
            list_source=list_source,
            n_tournaments=n_tournaments,
            processing_stats=processing_stats,
            result_rows=full_results_df.height,
            builder_note=builder_note,
        )
        + f" • {quality_summary}"
    )

    # Exclude invalid percentage rows before any downstream filtering/aggregation
    _load_debug_log(f"filtering results ({full_results_df.height} rows before pct filter)")
    full_results_df = _filter_valid_percentages_ffbridge(full_results_df)
    _load_debug_log(f"pct filter done ({full_results_df.height} rows)")

    # Apply filters
    results_df = full_results_df
    
    results_df = _filter_ffbridge_results(
        results_df,
        series_id=simultaneous_type,
        club=club_filter,
        date_from=date_from,
        date_to=date_to,
    )
    _load_debug_log(f"sidebar filters applied ({results_df.height} rows)")
    global _FFBRIDGE_CLUB_OPTIONS
    if not full_results_df.is_empty() and "club_name" in full_results_df.columns:
        unique_clubs = sorted(
            {
                str(c).strip()
                for c in full_results_df.select("club_name").to_series().to_list()
                if c is not None and str(c).strip()
            }
        )
        new_clubs = [_ALL_CLUBS_LABEL] + unique_clubs
        prev_clubs = st.session_state.get("elo_available_clubs")
        _FFBRIDGE_CLUB_OPTIONS = new_clubs
        st.session_state.elo_available_clubs = new_clubs
        # Sidebar selectbox renders before this load; rerun once so options appear.
        if prev_clubs != new_clubs:
            _load_debug_log(f"club list updated ({len(unique_clubs)} clubs); rerunning for selectbox")
            st.rerun()
        _load_debug_log(f"club list unchanged ({len(unique_clubs)} clubs)")

    _load_debug_log("computing player metric triples")
    player_metrics_hc = (
        _cached_player_metrics(results_df, min_games, True)
        if not results_df.is_empty() else (0, 0.0, 0.0)
    )
    _load_debug_log("player metrics (handicap) done")
    player_metrics_sc = (
        _cached_player_metrics(results_df, min_games, False)
        if not results_df.is_empty() else (0, 0.0, 0.0)
    )
    _load_debug_log("player metrics (scratch) done")
    if rating_type == "Pairs":
        pair_metrics_hc = _cached_pair_metric_triple(results_df, min_games, True)
        _load_debug_log(f"pair metrics (handicap) done ({results_df.height} result rows scanned)")
        pair_metrics_sc = _cached_pair_metric_triple(results_df, min_games, False)
        _load_debug_log("pair metrics (scratch) done")
    else:
        pair_metrics_hc = (0, 0.0, 0.0)
        pair_metrics_sc = (0, 0.0, 0.0)
        _load_debug_log("pair metrics skipped (Players view)")
    st.session_state["_ff_lb_ctx"] = {
        "results_df": results_df,
        "rating_type": rating_type,
        "simultaneous_type": simultaneous_type,
        "club_filter": club_filter,
        "name_filter": name_filter,
        "player_number_filter": player_number_filter,
        "date_range_choice": date_range_choice,
        "date_from": date_from,
        "date_to": date_to,
        "top_n": top_n,
        "min_games": min_games,
        "prior_sessions": prior_sessions,
        "player_metrics_hc": player_metrics_hc,
        "player_metrics_sc": player_metrics_sc,
        "pair_metrics_hc": pair_metrics_hc,
        "pair_metrics_sc": pair_metrics_sc,
        "quality_status": quality_status,
    }
    _load_debug_log("leaderboard context ready; rendering panel")

    
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="metric-card"><small>Tournaments</small><br>'
            f'<span style="font-size:1.4rem; color:#ffc107; font-weight:700;">{len(all_tournaments)}</span></div>',
            unsafe_allow_html=True,
        )
    metric_m2 = m2.empty()
    metric_m3 = m3.empty()
    metric_m4 = m4.empty()
    lb_entity = "Players" if rating_type == "Players" else "Pairs"
    st.markdown(f"### Top {top_n} {lb_entity} (Min. {min_games} games)")
    render_rank_note(st)
    _ffbridge_leaderboard_panel(metric_m2, metric_m3, metric_m4)

    # PDF Export
    if generate_pdf:
        if 'display_df' in st.session_state and not st.session_state.display_df.is_empty():
            with st.spinner("Preparing PDF export..."):
                title = st.session_state.get('report_title', 'Unofficial FFBridge Elo Ratings')
                pdf_df = apply_aggrid_sort_model(
                    st.session_state.display_df,
                    st.session_state.get(LEADERBOARD_SORT_MODEL_KEY)
                    or default_leaderboard_sort_model(
                        st.session_state.display_df.columns
                    ),
                )
                pdf_bytes = create_pdf(
                    [
                        f"# {title}",
                        f"### Processed on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        "### Created by https://ffbridge-elo.7nt.info",
                        pdf_df,
                    ],
                    title=title,
                    shrink_to_fit=True
                )
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"FFBridge_Elo_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )
    
    render_app_footer(
        st,
        source_line=f"Data sourced using {selected_api_name} • {selected_tournament_label}",
        diagnostics_lines=_ffbridge_footer_diagnostics_lines(st),
    )


if __name__ == "__main__":
    main()
