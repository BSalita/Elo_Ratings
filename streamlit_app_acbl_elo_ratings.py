# streamlit_app_elo_ratings.py
#
# streamlit==1.59.2 (see requirements.txt). Confirm AgGrid still paints
# (historical blank-frame risk with some streamlit/aggrid combos).
#
# Previous steps:
# acbl/acbl_elo_ratings_create.py

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Prevent Intel Fortran runtime (libifcoremd.dll / MKL) from installing its own
# Ctrl+C handler that crashes with "forrtl: error (200)".
# Must be set before any numpy/scipy/MKL imports.
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import logging
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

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
        sys.stderr.write(f"[acbl] console ctrl handler setup skipped: {exc}\n")

import pandas as pd
import polars as pl
import streamlit as st
import duckdb
import requests
from streamlit_extras.bottom_container import bottom

from streamlitlib.streamlitlib import (
    ShowDataFrameTable,
    create_pdf,
    stick_it_good,
    widen_scrollbars,
)

# Import common Elo utilities (shared with FFBridge app)
from acbl_strata import STRATA_DEFAULT, STRATA_OPTIONS
from foresight import FORESIGHT_CHECKBOX_HELP, foresight_caption
from elo_faq import FAQ_LINK, faq_requested, render_faq_page, render_rank_note
from elo_common import (
    ASSISTANT_LOGO_URL,
    SKILL_GATE_DISABLED,
    apply_aggrid_sort_model,
    apply_app_theme,
    apply_sort_model_to_grid_options,
    LEADERBOARD_SORT_MODEL_KEY,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_numeric_columns,
    current_leaderboard_sort,
    default_leaderboard_sort_model,
    default_min_skill_z,
    NUMERIC_NULLS_LAST_COMPARATOR_JS,
    init_url_params_to_state,
    split_player_query,
    leaderboard_aggrid_viewport_height,
    LEADERBOARD_PAGE_SIZE,
    LEADERBOARD_ROW_HEIGHT,
    remember_leaderboard_sort,
    render_app_footer,
    package_versions_line,
    footer_streamlit_app_diagnostics_line,
    sync_state_to_url_params,
)
from elo_filter_common import (
    ACBL_DATE_RANGE_OPTIONS as _DATE_RANGE_OPTIONS,
    ACBL_MASTERPOINT_RANGES as MASTERPOINT_RANGES,
    acbl_date_from_for_range,
    format_masterpoints_label,
    masterpoints_bounds as get_masterpoints_bounds,
)
from elo_session_common import summarize_acbl_sessions
from streamlit_scroll import scroll_to_here
import acbl_shadows
import field_skills
from replay_ui import REPLAY_RANK_COMPARATOR_JS, REPLAY_RANK_FORMATTER_JS, REPLAY_ROW_STYLE_JS

logger = logging.getLogger(__name__)

# -------------------------------
# Config / API
# -------------------------------

# Default shrinkage prior (sessions). 0 since 2026-11-25: the published Elo is
# the raw Elo (elo/ELO_PLATINUM_BENCHMARK.md). Users can still raise it.
ACBL_DEFAULT_PRIOR_SESSIONS = 0

def _acbl_api_base_url() -> str | None:
    """Return configured ACBL API base URL, if enabled."""
    raw = os.getenv("ACBL_API_BASE_URL", "").strip()
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _fetch_remote_report_table(
    club_or_tournament: str,
    rating_type: str,
    top_n: int,
    min_sessions: int,
    rating_method: str,
    moving_avg_days: int,
    elo_rating_type: str,
    date_from: datetime | None,
    online_filter: str,
    prior_sessions: int = ACBL_DEFAULT_PRIOR_SESSIONS,
    strata: str = STRATA_DEFAULT,
    platinum_events: bool = False,
    min_skill_z: float | None = None,
    foresight: bool = False,
    replays: str = "",
    field_skills_on: bool = False,
    player_name: str = "",
    player_number: str = "",
    masterpoints_range: str = "All",
) -> tuple[pl.DataFrame, dict]:
    """Fetch pre-aggregated report rows from the ACBL API service.

    ``prior_sessions`` is the Bayesian shrinkage prior weight passed through
    to the API; 0 disables shrinkage (Published == Raw). Default matches
    the API server's default. ``min_skill_z`` is the Skill_Z gate; omit to
    use the API per-source default (tournament 0.0, club 0.7).
    """
    base_url = _acbl_api_base_url()
    if base_url is None:
        raise ValueError("ACBL_API_BASE_URL is not configured")
    if int(top_n) > 5000:
        raise ValueError("Top N must be <= 5000 for /acbl/report")

    params = {
        "club_or_tournament": club_or_tournament.lower(),
        "rating_type": rating_type,
        "top_n": int(top_n),
        "min_sessions": int(min_sessions),
        "rating_method": rating_method,
        "moving_avg_days": int(moving_avg_days),
        "elo_rating_type": elo_rating_type,
        "date_from": _acbl_date_from_param(date_from),
        "online_filter": online_filter,
        "strata": strata,
        "prior_sessions": int(prior_sessions),
        "platinum_events": bool(platinum_events),
        "min_skill_z": (
            None if min_skill_z is None else float(min_skill_z)
        ),
    }
    if params["min_skill_z"] is None:
        params.pop("min_skill_z")
    if foresight:
        # Developer Settings: foresight z-score columns (elo/foresight.py).
        params["foresight"] = True
    if replays:
        params["replays"] = replays
    if field_skills_on:
        params["field_skills"] = True
    # The service looks through every rated player; the page only has the first top_n.
    if player_name:
        params["player_name"] = player_name
    if player_number:
        params["player_number"] = player_number
    if masterpoints_range != "All":
        params["masterpoints_range"] = masterpoints_range

    timeout_connect = int(os.getenv("ACBL_API_CONNECT_TIMEOUT_SECONDS", "15"))
    timeout_read = int(os.getenv("ACBL_API_TIMEOUT_SECONDS", "600"))
    request_url = f"{base_url}/acbl/report"
    max_attempts = int(os.getenv("ACBL_API_RETRY_ATTEMPTS", "3"))
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            response = requests.get(
                request_url,
                params=params,
                timeout=(timeout_connect, timeout_read),
            )
            if response.status_code == 503 and attempt < max_attempts - 1:
                time.sleep(min(30, 5 + attempt * 10))
                continue
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("rows", [])
            return pl.DataFrame(rows, infer_schema_length=None), payload
        except requests.exceptions.HTTPError as exc:
            last_exc = exc
            status = exc.response.status_code if exc.response is not None else "unknown"
            detail = ""
            if exc.response is not None:
                try:
                    detail = str(exc.response.json())
                except ValueError:
                    detail = (exc.response.text or "").strip()
            if status == 422:
                raise RuntimeError(
                    f"ACBL API request failed for {request_url}: HTTP 422 Unprocessable Entity. "
                    f"Request params were invalid. Details: {detail}"
                ) from exc
            if status == 503 and attempt < max_attempts - 1:
                time.sleep(min(30, 5 + attempt * 10))
                continue
            hint = (
                "Check ACBL_API_BASE_URL — in Docker use the service hostname "
                "(e.g. http://acbl-api:8505), not localhost."
            )
            raise RuntimeError(
                f"ACBL API request failed for {request_url}: {exc}. {hint}"
            ) from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(min(30, 5 + attempt * 10))
                continue
            hint = (
                "The API process may have been killed loading Club data (out of memory). "
                "Wait 30 seconds and retry. Operator: check `wslc logs acbl-api` and "
                "`Invoke-RestMethod http://localhost:8505/health` for build_tag. "
                "In Docker use ACBL_API_BASE_URL=http://acbl-api:8505."
            )
            raise RuntimeError(
                f"ACBL API request failed for {request_url}: {exc}. {hint}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"ACBL API request failed for {request_url}: {exc}"
            ) from exc
    if last_exc is not None:
        raise RuntimeError(f"ACBL API request failed for {request_url}: {last_exc}") from last_exc
    raise RuntimeError(f"ACBL API request failed for {request_url}: unknown error")


def _fetch_remote_sql(sql: str, ctx: dict) -> tuple[pl.DataFrame, str]:
    """Run developer SQL against the API board-level DuckDB table ``self``."""
    base_url = _acbl_api_base_url()
    if base_url is None:
        raise ValueError("ACBL_API_BASE_URL is not configured")
    date_from = ctx.get("date_from")
    params = {
        "club_or_tournament": str(ctx["club_or_tournament"]).lower(),
        "rating_type": ctx["rating_type"],
        "top_n": int(ctx["top_n"]),
        "min_sessions": int(ctx["min_sessions"]),
        "rating_method": ctx["rating_method"],
        "elo_rating_type": ctx["elo_rating_type"],
        "date_from": _acbl_date_from_param(date_from) if date_from is not None else None,
        "online_filter": ctx["online_filter"],
        "strata": ctx["strata"],
        "prior_sessions": int(ctx.get("prior_sessions", ACBL_DEFAULT_PRIOR_SESSIONS)),
        "platinum_events": bool(ctx.get("platinum_events", False)),
        "min_skill_z": float(ctx["min_skill_z"]),
    }
    timeout_connect = int(os.getenv("ACBL_API_CONNECT_TIMEOUT_SECONDS", "15"))
    timeout_read = int(os.getenv("ACBL_API_TIMEOUT_SECONDS", "600"))
    response = requests.post(
        f"{base_url}/acbl/sql",
        params=params,
        json={"sql": sql},
        timeout=(timeout_connect, timeout_read),
    )
    if response.status_code == 422:
        # The service says what is wrong with the query, also when it was stopped for taking too long.
        raise ValueError(response.json()["detail"])
    response.raise_for_status()
    payload = response.json()
    return pl.DataFrame(payload.get("rows", []), infer_schema_length=None), str(payload.get("generated_sql") or sql)


def _fetch_remote_detail_table(
    club_or_tournament: str,
    rating_type: str,
    elo_rating_type: str,
    date_from: datetime | None,
    online_filter: str,
    player_id: str | None = None,
    pair_ids: str | None = None,
    strata: str = STRATA_DEFAULT,
    platinum_events: bool = False,
) -> pl.DataFrame:
    """Fetch session-level detail rows from the ACBL API service."""
    base_url = _acbl_api_base_url()
    if base_url is None:
        raise ValueError("ACBL_API_BASE_URL is not configured")

    params = {
        "club_or_tournament": club_or_tournament.lower(),
        "rating_type": rating_type,
        "elo_rating_type": elo_rating_type,
        "date_from": _acbl_date_from_param(date_from),
        "online_filter": online_filter,
        "strata": strata,
        "player_id": player_id,
        "pair_ids": pair_ids,
        "platinum_events": bool(platinum_events),
    }

    timeout_seconds = int(os.getenv("ACBL_API_TIMEOUT_SECONDS", "180"))
    request_url = f"{base_url}/acbl/detail"
    try:
        response = requests.get(request_url, params=params, timeout=timeout_seconds)
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"ACBL API detail request failed for {request_url}: {exc}") from exc

    # All rows decide a column's type: the newest boards may have no masterpoints yet (see masterpoint_colors).
    return pl.DataFrame(payload.get("rows", []), infer_schema_length=None)


def _vs_morty_fmt(d: dict | None, unit: str = "", digits: int = 1) -> str:
    if not d or d.get("mean") is None:
        return "-"
    hw = d.get("hw")
    text = f"{d['mean']:+.{digits}f}{unit}"
    return f"{text} ±{hw:.{digits}f}" if hw is not None else text


def _render_vs_morty(player_id: str, player_name: str) -> None:
    """'vs Morty' expander: the player compared with Morty, our robot, on the player's own deals (GET /acbl/vs_morty)."""
    base_url = _acbl_api_base_url()
    if base_url is None:
        return
    with st.expander(f"🤖 vs Morty: {player_name} compared with our robot on the same deals", expanded=False):
        cols = st.columns(2)
        venue = cols[0].radio("Events", ["all", "club", "tournament"], horizontal=True, key=f"vsm_venue_{player_id}")
        timeout = int(os.getenv("ACBL_API_TIMEOUT_SECONDS", "180"))
        try:
            r = requests.get(f"{base_url}/acbl/vs_morty", params={"player": player_id, "venue": venue}, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            st.warning(f"vs Morty is not reachable: {exc}")
            return
        if r.status_code == 404:
            st.info("Not computed yet for this player. Morty replays the auctions of a player's own deals on request; "
                    "results usually arrive within a day.")
            if st.button("Request the comparison", key=f"vsm_request_{player_id}"):
                q = requests.post(f"{base_url}/acbl/vs_morty/request", params={"player": player_id}, timeout=timeout)
                if q.status_code == 200:
                    st.success(f"Requested ({q.json().get('status', '').replace('_', ' ')}).")
                else:
                    st.warning(f"Not queued: {q.json().get('detail')}")
            return
        r.raise_for_status()
        out = r.json()
        partners = {"All partners": None}
        for p in out.get("by_partner", []):
            if p.get("partner_id"):
                partners[f"{p['partner_name']} ({p['boards']:,} boards)"] = p["partner_id"]
        choice = cols[1].selectbox("Partner", list(partners), key=f"vsm_partner_{player_id}")
        if partners[choice]:
            r = requests.get(f"{base_url}/acbl/vs_morty",
                             params={"player": player_id, "venue": venue, "partner": partners[choice]}, timeout=timeout)
            r.raise_for_status()
            out = r.json()
        h = out.get("headline")
        if not h:
            st.info("No boards for this choice.")
            return
        st.caption(f"{h['boards']:,} boards in {h['sessions']:,} sessions. Figures are Morty minus the player per board "
                   "(MP% points against the real field; ± = 95% range). Negative = the player did better.")
        m = st.columns(4)
        m[0].metric("Bidding (MP%, double dummy)", _vs_morty_fmt(h["bidding_gap_mp"]))
        m[1].metric("Competitive part", _vs_morty_fmt(h["competitive_mp"]))
        m[2].metric("Constructive part", _vs_morty_fmt(h["constructive_mp"]))
        m[3].metric("Overall (MP%)", _vs_morty_fmt(h["overall_mp"]))
        m = st.columns(4)
        m[0].metric("Player's declarer edge (tricks)", _vs_morty_fmt(h["declarer_edge_tricks"], digits=2))
        m[1].metric("Player's defense edge (tricks)", _vs_morty_fmt(h["defense_edge_tricks"], digits=2))
        m[2].metric("Player's real MP%", f"{h['real_mp']['mean']:.1f}")
        m[3].metric("Morty's MP% (average card play)", f"{h['morty_mp_model']['mean']:.1f}")
        st.caption(f"The player's side declared {h['his_side_declares_pct']:.0f}% of boards, Morty's side "
                   f"{h['morty_side_declares_pct']:.0f}%; same contract on {h['same_contract_pct']:.0f}%. The edges are the "
                   "player's tricks against the other tables in the same deal.")
        if out.get("by_partner") and not partners[choice]:
            st.markdown("**By partner** (partners with 300+ boards; the rest pooled)")
            st.dataframe(pl.DataFrame([{
                "Partner": p["partner_name"], "Boards": p["boards"],
                "Bidding": _vs_morty_fmt(p["bidding_gap_mp"]), "Competitive": _vs_morty_fmt(p["competitive_mp"]),
                "Constructive": _vs_morty_fmt(p["constructive_mp"]),
                "Declarer edge": _vs_morty_fmt(p["declarer_edge_tricks"], digits=2),
                "Defense edge": _vs_morty_fmt(p["defense_edge_tricks"], digits=2),
                "Real MP%": round(p["real_mp"]["mean"], 1), "Overall": _vs_morty_fmt(p["overall_mp"]),
            } for p in out["by_partner"]]).to_pandas(), hide_index=True, use_container_width=True)
        if out.get("examples"):
            st.markdown("**Example boards**")
            st.dataframe(pl.DataFrame([{
                "Date": e["date"], "Session": e["session"], "Seat": e["seat"], "Partner": e["partner_name"],
                "Player's contract": e["his_contract"], "Tricks": e["his_tricks"], "Morty's contract": e["m_contract"],
                "Morty's auction": e["m_auction"], "Field": e["field_contracts"],
                "MP% DD (player / Morty)": f"{e['his_dd_mp']:.0f} / {e['m_dd_mp']:.0f}",
            } for e in out["examples"]]).to_pandas(), hide_index=True, use_container_width=True)
        st.caption(" ".join(out.get("caveats", [])))
        stamp = out.get("stamp", {})
        st.caption(f"Morty engine {stamp.get('engine_sha')}, config {str(stamp.get('served_config_md5'))[:8]}, "
                   f"opponents: {stamp.get('opponents')}, computed {stamp.get('computed_at')}.")


def _table_cache_keys() -> list[str]:
    return [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith("cached_table_")]


def _clear_table_cache() -> None:
    for k in _table_cache_keys():
        del st.session_state[k]


# -------------------------------
# SQL Query Support
# -------------------------------

def get_db_connection():
    """Get or create a session-specific database connection.
    
    This ensures each Streamlit session has its own database connection,
    preventing concurrency issues when multiple users access the app.
    
    Returns:
        duckdb.DuckDBPyConnection: Session-specific database connection
    """
    if 'db_connection' not in st.session_state:
        # Create a new connection for this session
        st.session_state.db_connection = duckdb.connect()
    # Configure DuckDB pragmas on every access (idempotent), so existing sessions pick up settings
    try:
        import tempfile
        tmp_dir = tempfile.gettempdir().replace('\\', '/')
        st.session_state.db_connection.execute(f"PRAGMA temp_directory='{tmp_dir}';")
        # Use a conservative memory limit and enable parallelism sensibly
        st.session_state.db_connection.execute("PRAGMA memory_limit='6GB';")
        threads = max(4, (os.cpu_count() or 4) // 2)
        st.session_state.db_connection.execute(f"PRAGMA threads={threads};")
        # Reduce overhead in certain aggregations
        st.session_state.db_connection.execute("PRAGMA preserve_insertion_order=false;")
    except (duckdb.Error, OSError, RuntimeError) as exc:
        logger.warning("DuckDB PRAGMA setup failed; continuing with defaults: %s", exc)
    return st.session_state.db_connection

def _db_register(con, name: str, df) -> None:
    """Unregister any existing view then register the new frame.
    
    DuckDB holds a reference to the registered Arrow/Polars buffer, so
    re-registering without unregistering first leaks the old frame.
    """
    try:
        con.unregister(name)
    except Exception:
        pass
    con.register(name, df)


def _get_cached_report_table_df(
    cache_key: str,
) -> tuple[pl.DataFrame, bool]:
    """Return cached report DataFrame. Raises KeyError if not cached."""
    if cache_key in st.session_state:
        return st.session_state[cache_key], True
    raise KeyError(f"Report not cached for key: {cache_key}")


# (Data is fetched exclusively via the remote ACBL API.)


# -------------------------------
# First-time Initialization
# -------------------------------
def initialize_session_state():
    """Initialize session state variables on first run."""
    if 'first_time' not in st.session_state:
        st.session_state.first_time = True
        
        # First-time only logic
        st.session_state.app_datetime = datetime.fromtimestamp(
            pathlib.Path(__file__).stat().st_mtime, 
            tz=timezone.utc
        ).strftime('%Y-%m-%d %H:%M:%S %Z')
        
        # Initialize other session state variables
        if 'show_sql_query' not in st.session_state:
            st.session_state.show_sql_query = False
        if 'enable_custom_queries' not in st.session_state:
            st.session_state.enable_custom_queries = False
        if 'sql_queries' not in st.session_state:
            st.session_state.sql_queries = []
        if 'use_sql_engine' not in st.session_state:
            st.session_state.use_sql_engine = True  # Default to SQL (faster)
        # Auto-display table on first page load
        st.session_state.show_main_content = True
        st.session_state.content_mode = 'table'
    else:
        st.session_state.first_time = False


# -------------------------------
# UI
# -------------------------------

def app_info() -> None:
    """Display app information"""
    info_line_1 = f"Query Params:{st.query_params.to_dict()} Environment:{os.getenv('STREAMLIT_ENV','')}"
    info_line_2 = package_versions_line()
    try:
        import psutil

        def _gb(v: int) -> float:
            return v / (1024 ** 3)

        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        cpu_count = os.cpu_count() or 0
        threads = max(4, cpu_count // 2) if cpu_count else 0
        if sm.total > 0:
            swap_str = f"{_gb(sm.used):.2f}/{_gb(sm.total):.2f} GB ({sm.percent:.1f}%)"
        else:
            swap_str = "N/A (swap disabled)"
        info_line_3 = (
            f"Memory: RAM {_gb(vm.used):.2f}/{_gb(vm.total):.2f} GB ({vm.percent:.1f}%) "
            f"• Virtual/Pagefile {swap_str} • CPU/Threads {cpu_count}/{threads}"
        )
    except Exception:
        info_line_3 = "Memory: RAM/Virtual usage unavailable"
    info_line_4 = f"System Current Date: {datetime.now().strftime('%Y-%m-%d')}"

    st.markdown(
        f"""
        <div style="text-align: center;">
            <p>{info_line_1}</p>
            <p>{info_line_2}</p>
            <p>{info_line_3}</p>
            <p>{info_line_4}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return


# AG Grid component class used to turn any cell containing an http(s) URL into
# a clickable anchor that opens in a new tab. Implemented as a JS class with
# init()/getGui() because streamlit-aggrid renders through React, which cannot
# accept a raw DOM element or unescaped HTML string returned from a function
# cellRenderer.
_URL_CELL_RENDERER_JS = """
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
        // Row selection on the session grid reruns Streamlit and swallows
        // the default anchor navigation unless the click is stopped here.
        a.addEventListener('click', function(e) {
            e.stopPropagation();
            window.open(v, '_blank', 'noopener,noreferrer');
            e.preventDefault();
        });
        this.eGui.appendChild(a);
    }
    getGui() {
        return this.eGui;
    }
    refresh(params) {
        return false;
    }
}
"""


def _url_columns_pandas(display_df) -> list:
    """Return column names whose non-null values look like http(s) URLs."""
    url_cols: list = []
    for col in display_df.columns:
        try:
            series = display_df[col].dropna()
        except Exception:
            continue
        if series.empty:
            continue
        if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
            continue
        sample = series.astype(str).str.strip()
        if sample.str.match(r"^https?://", case=False).any():
            url_cols.append(col)
    return url_cols


def _render_detail_aggrid(detail_df: pl.DataFrame, key: str, selectable: bool = False):
    """Render a detail DataFrame as an AgGrid table.

    Returns the grid response dict when *selectable* is True, else None.
    """
    from st_aggrid import GridOptionsBuilder, AgGrid, AgGridTheme, JsCode

    pdf = detail_df.to_pandas()
    # Force numeric-named columns to numeric dtype so AgGrid sorts them
    # numerically rather than alphabetically.
    coerce_numeric_columns(pdf)

    gb = GridOptionsBuilder.from_dataframe(pdf)
    if selectable:
        gb.configure_selection(selection_mode='single', use_checkbox=False, suppressRowClickSelection=False)
    gb.configure_default_column(
        cellStyle={'color': 'black', 'font-size': '12px'},
        suppressMenu=True,
        wrapHeaderText=True,
        autoHeaderHeight=True,
    )
    # Configure numeric columns for proper sorting. The explicit JsCode
    # comparator is required because streamlit-aggrid serializes cell values
    # as strings to the JS side; type=['numericColumn'] alone would not
    # force numeric sort.
    numeric_comparator = JsCode(NUMERIC_NULLS_LAST_COMPARATOR_JS)
    for col in pdf.columns:
        if pd.api.types.is_numeric_dtype(pdf[col]):
            gb.configure_column(
                col,
                type=['numericColumn', 'numberColumnFilter'],
                comparator=numeric_comparator,
            )

    # Render any column containing http(s) URLs as clickable links.
    url_renderer = JsCode(_URL_CELL_RENDERER_JS)
    for col in _url_columns_pandas(pdf):
        gb.configure_column(col, cellRenderer=url_renderer, minWidth=240, width=360)

    grid_options = gb.build()
    grid_options['rowHeight'] = 28
    grid_options['domLayout'] = 'normal'

    # Dynamic height: up to 25 rows visible
    header_height = 50
    row_height = grid_options['rowHeight']
    max_visible = 25
    n_rows = len(pdf)
    visible = max(1, min(n_rows, max_visible))
    if n_rows <= max_visible:
        grid_options['alwaysShowVerticalScroll'] = False
        height = header_height + visible * row_height + 20
    else:
        grid_options['alwaysShowVerticalScroll'] = True
        height = header_height + max_visible * row_height + 20

    from st_aggrid import DataReturnMode
    response = AgGrid(
        pdf,
        gridOptions=grid_options,
        height=height,
        theme=AgGridTheme.BALHAM,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        key=key,
        allow_unsafe_jscode=True,
        update_on=["selectionChanged"] if selectable else [],
    )
    return response if selectable else None


def _render_session_summary(
    detail: pl.DataFrame,
    key: str,
    club_or_tournament: str,
) -> dict | None:
    """Render one AgGrid row per session and return the selected summary row."""
    summary = summarize_acbl_sessions(detail, club_or_tournament)
    if summary.is_empty():
        st.info("No sessions found in the board detail.")
        return None

    response = _render_detail_aggrid(
        summary,
        key=key,
        selectable=True,
    )
    if response is None:
        return None
    selected_rows = response.get("selected_rows", None)
    if selected_rows is None or len(selected_rows) == 0:
        return None
    return (
        selected_rows.iloc[0]
        if hasattr(selected_rows, "iloc")
        else selected_rows[0]
    )


def _show_sql_query_block(sql_text: str) -> None:
    """Render SQL in a collapsed expander when SQL visibility is enabled."""
    if not st.session_state.get("show_sql_query", False):
        return
    with st.expander("SQL Query", expanded=False):
        st.code(sql_text, language="sql")


def _show_opponent_aggregation(detail: pl.DataFrame, selected_row) -> None:
    """Given the full board-level detail and a clicked row, show per-opponent aggregation for that session."""
    session_id = selected_row.get('Session')
    if session_id is None:
        return

    session_boards = detail.filter(pl.col("Session") == session_id)
    if session_boards.is_empty():
        return

    date_val = session_boards.select("Date").row(0)[0]
    st.markdown(f"#### Opponent Breakdown — Session {session_id} ({str(date_val)[:10]})")
    _show_sql_query_block(
        f"""SELECT
  Opponents,
  COUNT(*) AS Boards,
  AVG(Pct) AS Avg_Pct,
  FIRST(Elo_Before) AS Elo_Start,
  LAST(Elo_After) AS Elo_End,
  LAST(Elo_After) - FIRST(Elo_Before) AS Elo_Delta
FROM detail
WHERE Session = '{session_id}'
GROUP BY Opponents
ORDER BY Opponents;"""
    )

    agg_cols = [
        pl.col("Opponents").first().alias("Opponents"),
        pl.len().alias("Boards"),
    ]
    if "Pct" in session_boards.columns:
        agg_cols.append(pl.col("Pct").mean().cast(pl.Float64).round(1).alias("Avg_Pct"))
    if "Elo_Before" in session_boards.columns:
        agg_cols.append(pl.col("Elo_Before").first().cast(pl.Int32, strict=False).alias("Elo_Start"))
    if "Elo_After" in session_boards.columns:
        agg_cols.append(pl.col("Elo_After").last().cast(pl.Int32, strict=False).alias("Elo_End"))

    opp_agg = (
        session_boards
        .sort("Round" if "Round" in session_boards.columns else "Board")
        .group_by("Opponents", maintain_order=True)
        .agg(agg_cols[1:])  # skip the first Opponents alias — it's the group key
    )

    if "Elo_Start" in opp_agg.columns and "Elo_End" in opp_agg.columns:
        opp_agg = opp_agg.with_columns(
            (pl.col("Elo_End") - pl.col("Elo_Start")).alias("Elo_Delta")
        )

    st.caption(f"{len(opp_agg)} opponent pairs, {len(session_boards)} boards")
    _render_detail_aggrid(opp_agg, key=f"opp_agg_{session_id}")


def _show_all_opponents_aggregation(detail: pl.DataFrame, key_suffix: str) -> None:
    """Show per-opponent aggregation across ALL sessions in the detail data."""
    if detail.is_empty() or "Opponents" not in detail.columns:
        return

    st.markdown("#### Opponent Summary — All Sessions")
    _show_sql_query_block(
        """SELECT
  Opponents,
  COUNT(*) AS Boards,
  COUNT(DISTINCT Session) AS Sessions,
  AVG(Pct) AS Avg_Pct,
  AVG(Elo_Delta) AS Avg_Elo_Delta
FROM detail
GROUP BY Opponents
ORDER BY Boards DESC;"""
    )

    agg_cols = [
        pl.len().alias("Boards"),
        pl.col("Session").n_unique().alias("Sessions"),
    ]
    if "Pct" in detail.columns:
        agg_cols.append(pl.col("Pct").mean().cast(pl.Float64).round(1).alias("Avg_Pct"))
    if "Elo_Delta" in detail.columns:
        agg_cols.append(pl.col("Elo_Delta").mean().cast(pl.Float64).round(1).alias("Avg_Elo_Delta"))

    opp_all = (
        detail
        .group_by("Opponents")
        .agg(agg_cols)
        .sort("Boards", descending=True)
    )

    st.caption(f"{len(opp_all)} unique opponent pairs")
    _render_detail_aggrid(opp_all, key=f"opp_all_{key_suffix}")




_ELO_MOMENT_OPTIONS = (
    "Current Rating (End of Session)",
    "Rating at Start of Session",
    "Rating at Event Start",
    "Rating at Event End",
    "Expected Rating",
)

def _acbl_date_from_param(date_from: datetime | None) -> str | None:
    """Stable YYYY-MM-DD for API/cache keys (avoids post-fetch st.rerun loops)."""
    if date_from is None:
        return None
    return date_from.strftime("%Y-%m-%d")


def _acbl_date_from_for_choice(date_range_choice: str) -> datetime | None:
    """Lower bound for Date range, floored to local midnight for stable cache signatures."""
    date_from = acbl_date_from_for_range(date_range_choice)
    return datetime.fromisoformat(date_from) if date_from else None


def _acbl_report_fetch_signature(
    club_or_tournament: str,
    rating_type: str,
    top_n: int,
    min_sessions: int,
    rating_method: str,
    moving_avg_days: int,
    elo_rating_type: str,
    date_from: datetime | None,
    online_filter: str,
    prior_sessions: int,
    strata: str = STRATA_DEFAULT,
    platinum_events: bool = False,
    min_skill_z: float | None = None,
    foresight: bool = False,
    replays: str = "",
    field_skills_on: bool = False,
    player_name: str = "",
    player_number: str = "",
    masterpoints_range: str = "All",
) -> str:
    return json.dumps(
        {
            "club_or_tournament": club_or_tournament.lower(),
            "rating_type": rating_type,
            "top_n": int(top_n),
            "min_sessions": int(min_sessions),
            "rating_method": rating_method,
            "moving_avg_days": int(moving_avg_days),
            "elo_rating_type": elo_rating_type,
            "date_from": _acbl_date_from_param(date_from),
            "online_filter": online_filter,
            "strata": strata,
            "prior_sessions": int(prior_sessions),
            "platinum_events": bool(platinum_events),
            "min_skill_z": None if min_skill_z is None else float(min_skill_z),
            "foresight": bool(foresight),
            "replays": replays,
            "field_skills": bool(field_skills_on),
            "player_name": player_name,
            "player_number": player_number,
            "masterpoints_range": masterpoints_range,
        },
        sort_keys=True,
    )


def _acbl_report_cache_key(
    club_or_tournament: str,
    rating_type: str,
    top_n: int,
    min_sessions: int,
    rating_method: str,
    moving_avg_days: int,
    elo_rating_type: str,
    date_range: str,
    online_filter: str,
    masterpoints_filter: str,
    prior_sessions: int,
    strata: str = STRATA_DEFAULT,
    platinum_events: bool = False,
    min_skill_z: float | None = None,
    foresight: bool = False,
    replays: str = "",
    field_skills_on: bool = False,
) -> str:
    plat = "plat1" if platinum_events else "plat0"
    skill = "off" if min_skill_z is None or float(min_skill_z) <= SKILL_GATE_DISABLED else f"{float(min_skill_z):.2f}"
    return (
        f"cached_table_{club_or_tournament}_{rating_type}_{top_n}_{min_sessions}_"
        f"{rating_method}_{moving_avg_days}_{elo_rating_type}_{date_range}_"
        f"{online_filter}_{strata}_{masterpoints_filter}_prior{prior_sessions}_{plat}_z{skill}"
        f"{'_foresight' if foresight else ''}{'_replays_' + replays if replays else ''}"
        f"{'_field' if field_skills_on else ''}"
    )


def _acbl_leaderboard_aggrid_key(
    rating_type: str,
    top_n: int,
    min_sessions: int,
    rating_method: str,
    elo_rating_type: str,
    online_filter: str,
    masterpoints_filter: str,
    name_filter: str,
    player_number_filter: str,
    strata: str = STRATA_DEFAULT,
    platinum_events: bool = False,
    replays: str = "",
) -> str:
    """Stable AgGrid key — omit club_or_tournament and API date_range so Club/Tournament toggles update in place."""
    import re as _re
    nf = _re.sub(r"[^\w\-]", "_", (name_filter or "").strip())[:48]
    pnf = _re.sub(r"\D", "", (player_number_filter or "").strip())[:16]
    elo_part = _re.sub(r"[^\w\-]", "_", elo_rating_type)[:32]
    mp_part = _re.sub(r"[^\w\-]", "_", masterpoints_filter)[:24]
    strata_part = _re.sub(r"[^\w\-]", "_", strata)[:24]
    plat = "plat1" if platinum_events else "plat0"
    return (
        f"acbl_table_{rating_type}_top{top_n}_min{min_sessions}_{rating_method}_"
        f"{elo_part}_{online_filter}_{strata_part}_mp{mp_part}_name_{nf}_number_{pnf}_{plat}"
        f"{'_replays_' + _re.sub(r'[^A-Za-z0-9_]', '_', replays) if replays else ''}"
    )


def _store_acbl_api_diagnostics(remote_payload: dict) -> None:
    """Persist API perf/server stats for the footer (not inline captions)."""
    if not isinstance(remote_payload, dict):
        return
    perf = remote_payload.get("perf", {})
    server = remote_payload.get("server", {})
    if not isinstance(perf, dict) or not perf:
        return

    report_parts: list[str] = []
    if isinstance(server, dict) and server:
        source_mtime = server.get("api_source_mtime", "n/a")
        uptime_seconds = float(server.get("api_uptime_seconds", 0) or 0)
        uptime_minutes = uptime_seconds / 60.0
        report_parts.append(
            f"data {source_mtime} • uptime {uptime_minutes:.1f}m ({uptime_seconds:.0f}s)"
        )
    report_parts.extend([
        f"source {perf.get('source', 'unknown')}",
        f"parse {perf.get('parse_seconds', 0)}s",
        f"load {perf.get('load_seconds', 0)}s",
        f"filter {perf.get('filter_seconds', 0)}s",
        f"sql {perf.get('sql_seconds', 0)}s",
        f"serialize {perf.get('serialize_seconds', 0)}s",
        f"total {perf.get('total_seconds', 0)}s",
        f"rows {perf.get('input_rows') if perf.get('input_rows') is not None else '?'} → {perf.get('output_rows', '?')}",
    ])

    server_line = ""
    if isinstance(server, dict) and server:
        if server.get("swap_enabled", False):
            swap_str = (
                f"pagefile {server.get('swap_used_gb', 0)}/"
                f"{server.get('swap_total_gb', 0)} GB ({server.get('swap_percent', 0)}%)"
            )
        else:
            swap_str = "pagefile n/a"
        server_line = (
            f"RAM {server.get('ram_used_gb', 0)}/{server.get('ram_total_gb', 0)} GB "
            f"({server.get('ram_percent', 0)}%) • {swap_str} • "
            f"CPU/threads {server.get('cpu_count', 0)}/{server.get('threads', 0)}"
        )

    st.session_state.acbl_api_diagnostics = {
        "server": server_line,
        "report": " • ".join(report_parts),
    }


def _acbl_footer_diagnostics_lines(st_module) -> list[str]:
    """Streamlit container + acbl-api stats for the page footer."""
    lines = [footer_streamlit_app_diagnostics_line(st_module)]

    diag = st_module.session_state.get("acbl_api_diagnostics")
    if isinstance(diag, dict):
        if diag.get("server"):
            lines.append(f"acbl-api server — {diag['server']}")
        if diag.get("report"):
            lines.append(f"Last report request — {diag['report']}")
    return lines


# URL query param -> sidebar widget session state.
# Keys are short, URL-friendly names; session_key matches the widget's `key=...`.
ACBL_URL_PARAMS = {
    "event": {
        "session_key": "event_type",
        "parser": str,
        "valid_values": ("Club", "Tournament"),
        "default": "Club",
    },
    "rating": {
        "session_key": "rating_type",
        "parser": str,
        "valid_values": ("Players", "Pairs"),
        "default": "Players",
    },
    "top_n": {
        "session_key": "acbl_top_n",
        "parser": coerce_int(50, 5000, 50),
        "default": 250,
    },
    "min_sessions": {
        "session_key": "acbl_min_sessions",
        "parser": coerce_int(1, 200),
        "default": 30,
    },
    "method": {
        "session_key": "acbl_rating_method",
        "parser": str,
        "valid_values": ("Avg", "Max", "Latest"),
        "default": "Latest",
    },
    "elo_moment": {
        "session_key": "elo_rating_type",
        "parser": str,
        "valid_values": _ELO_MOMENT_OPTIONS,
        "default": "Current Rating (End of Session)",
    },
    "name": {
        "session_key": "player_name_filter",
        "parser": str,
        "default": "",
    },
    "player_number": {
        "session_key": "player_number_filter",
        "parser": str,
        "default": "",
    },
    "date_range": {
        "session_key": "acbl_date_range",
        "parser": str,
        "valid_values": _DATE_RANGE_OPTIONS,
        "default": "All time",
    },
    "game_type": {
        "session_key": "acbl_online_filter",
        "parser": str,
        "valid_values": ("All", "Local Only", "Online Only"),
        "default": "Local Only",
    },
    "strata": {
        "session_key": "acbl_strata",
        "parser": str,
        "valid_values": STRATA_OPTIONS,
        "default": STRATA_DEFAULT,
    },
    "mp": {
        "session_key": "acbl_masterpoints",
        "parser": str,
        "default": "All",
    },
    "prior_sessions": {
        "session_key": "acbl_prior_sessions",
        "parser": coerce_int(0, 1000),
        "default": ACBL_DEFAULT_PRIOR_SESSIONS,
    },
    "platinum": {
        "session_key": "acbl_platinum_events",
        "parser": coerce_bool,
        "default": False,
    },
    "skill_gate": {
        "session_key": "acbl_skill_gate_on",
        "parser": coerce_bool,
        "default": True,
    },
    "min_skill_z": {
        "session_key": "acbl_min_skill_z",
        "parser": coerce_float(-90.0, 5.0),
    },
    # Replay robots placed on the Players leaderboard: comma-separated short names (MortyAI); none by default.
    "replays": {
        "session_key": "acbl_replays",
        "parser": str,
        "default": "",
    },
    # Bidding, declarer, defense and lead figures against the field on the same boards (off by default: one more scan).
    "field": {
        "session_key": "acbl_field_skills",
        "parser": coerce_bool,
        "default": False,
    },
}

# What a replay robot is, for the sidebar list and the tinted rows.
REPLAY_TOOLTIP = (
    "Robots that didn't play these sessions. Morty AI, our robot, bid one partnership's hands on every board of a "
    "sample of real ACBL sessions (robots bid the other hands, since ACBL records no auctions), its contracts were "
    "scored with average ACBL card play against every real table, and it is rated against the real players' "
    "ratings, which never change. Club and tournament are rated separately. Its rank, in parentheses, shows where "
    "it would have placed."
)




def _replay_robot_list() -> None:
    """The checkable list of replay robots (none ticked by default); acbl_replays (URL "replays") holds the ticked
    short names."""
    shorts = {pid: meta["short"] for pid, meta in acbl_shadows.SHADOW_ROBOTS.items()}
    if "_acbl_replays_seeded" not in st.session_state:
        wanted = acbl_shadows.parse_ids(st.session_state.get("acbl_replays", ""))
        for pid, short in shorts.items():
            st.session_state[f"acbl_replay_{short}"] = pid in wanted
        st.session_state._acbl_replays_seeded = True
    st.markdown("**Replay robots**", help=REPLAY_TOOLTIP)
    picked = []
    for pid, meta in acbl_shadows.SHADOW_ROBOTS.items():
        if st.checkbox(meta["name"], key=f"acbl_replay_{meta['short']}",
                       help=f"{REPLAY_TOOLTIP}\n\nShown on the Players leaderboard, per event type."):
            picked.append(meta["short"])
    st.session_state.acbl_replays = ",".join(picked)


def _replay_robot_line(info: dict, top_n: int) -> str:
    place = (
        f"below the top {top_n} (about the top {info['pool_top_pct']:g}% of {info['pool_players']:,} rated players)"
        if info["below_list"] else f"as if ranked {info['as_if_rank']}"
    )
    return (
        f"**{info['name']}**: Elo **{info['score']}** ({info['score_lo']} to {info['score_hi']}, 95%), "
        f"{info['title']}, {place}. Rated on {info['sessions']:,} {info['venue']} sessions "
        f"({info['boards']:,} boards, {info['first']} to {info['last']}), a sample; it scored {info['robot_pct']:.1f}% "
        f"against fields averaging {info['field_elo']:.0f} on the raw scale, where its own rating is "
        f"{info['rating']:.0f} ({info['lo']:.0f} to {info['hi']:.0f})."
    )


def _replay_robot_caption(payload: dict, top_n: int) -> None:
    info = payload.get("replay_robots") if isinstance(payload, dict) else None
    if not isinstance(info, dict) or not info.get("requested"):
        return
    if info.get("note"):
        st.caption(f"🤖 {info['note']}")
        return
    for robot in info.get("robots") or []:
        st.info("🤖 Replay robot (tinted row). " + _replay_robot_line(robot, top_n))
    with st.expander("What a replay robot is"):
        st.markdown(REPLAY_TOOLTIP)
        for c in info.get("caveats") or []:
            st.markdown(f"- {c}")
        if info.get("built_at"):
            st.caption(f"Replay data built {info['built_at']}.")


def _render_replay_robot_detail(player_id: str, payload: dict) -> None:
    """A replay robot has no session history: show what it is and what its rating covers."""
    robots = {r["player_id"]: r for r in ((payload or {}).get("replay_robots") or {}).get("robots") or []}
    r = robots.get(player_id)
    name = acbl_shadows.SHADOW_ROBOTS.get(player_id, {}).get("name", player_id)
    st.markdown(f"#### {name}")
    st.markdown(REPLAY_TOOLTIP)
    if r:
        st.markdown(_replay_robot_line(r, int(st.session_state.get("acbl_top_n", 100) or 100)))
    for c in ((payload or {}).get("replay_robots") or {}).get("caveats") or []:
        st.markdown(f"- {c}")


def _acbl_search_note(found: int, top_n: int, rating_type: str, min_sessions: int, pool: dict | None, *,
                      looks_for_player: bool, masterpoints_range: str, gate_on: bool) -> str:
    """What a search found, among whom, and which rank the rows show."""
    who = rating_type.lower()
    everybody = f"all {pool['players']:,} {who}" if pool else f"all {who}"
    if not found:
        return (
            f"🔍 No match among {everybody} with at least {min_sessions} sessions. Lower **Minimum sessions played** "
            "or choose another event type, date range, game type or strata."
        )
    first = "The first " if found == top_n else ""
    band = "" if masterpoints_range == "All" else f" with {masterpoints_range} masterpoints"
    if not looks_for_player:
        return f"🔍 {first}{found:,} {who}{band}. The ranks are those of the whole list."
    note = f"🔍 {first}{found:,} {'match' if found == 1 else 'matches'}{band} among {everybody} with at least {min_sessions} sessions."
    if gate_on:
        note += (
            " The ranks here count all of them. The list without a search leaves out everyone below the skill "
            "gate, so the same player has a smaller rank number there, or none."
        )
    return note


def _acbl_report_panel() -> None:
    ctx = st.session_state.get("_acbl_sidebar_ctx")
    if not ctx:
        return
    rating_type = ctx["rating_type"]
    top_n = ctx["top_n"]
    min_sessions = ctx["min_sessions"]
    rating_method = ctx["rating_method"]
    moving_avg_days = ctx["moving_avg_days"]
    elo_rating_type = ctx["elo_rating_type"]
    date_from = ctx["date_from"]
    online_filter = ctx["online_filter"]
    strata = ctx.get("strata", STRATA_DEFAULT)
    club_or_tournament = ctx["club_or_tournament"]
    platinum_events = bool(ctx.get("platinum_events", False))
    min_skill_z = float(ctx.get("min_skill_z", default_min_skill_z(club_or_tournament)))
    foresight = bool(st.session_state.get("acbl_show_foresight", False))
    replays = str(ctx.get("replays", "") or "")
    field_skills_on = bool(ctx.get("field_skills", False))

    prior_sessions = int(st.session_state.get("acbl_prior_sessions", ACBL_DEFAULT_PRIOR_SESSIONS))
    masterpoints_range = st.session_state.get("masterpoints_filter", "All")
    player_name = st.session_state.get("player_name_filter", "").strip()
    player_number = st.session_state.get("player_number_filter", "").strip()
    looks_for_player = bool(player_name or player_number)
    request = dict(
        club_or_tournament=club_or_tournament,
        rating_type=rating_type,
        top_n=int(top_n),
        min_sessions=int(min_sessions),
        rating_method=rating_method,
        moving_avg_days=int(moving_avg_days),
        elo_rating_type=elo_rating_type,
        date_from=date_from,
        online_filter=online_filter,
        prior_sessions=prior_sessions,
        strata=strata,
        platinum_events=platinum_events,
        # Left out, the service searches without the skill gate: a player below it must be found, too.
        min_skill_z=None if looks_for_player else min_skill_z,
        foresight=foresight,
        replays=replays,
        field_skills_on=field_skills_on,
        player_name=player_name,
        player_number=player_number,
        masterpoints_range=masterpoints_range,
    )
    fetch_sig = _acbl_report_fetch_signature(**request)
    # A search keeps its own answer, so that the list is there at once when the search is cleared.
    searches = looks_for_player or masterpoints_range != "All"
    fetch_slot = "_acbl_search_fetch_cache" if searches else "_acbl_report_fetch_cache"
    cached_fetch = st.session_state.get(fetch_slot)
    if (
        isinstance(cached_fetch, dict)
        and cached_fetch.get("sig") == fetch_sig
        and cached_fetch.get("table") is not None
        and cached_fetch.get("payload") is not None
    ):
        remote_table_df = cached_fetch["table"]
        remote_payload = cached_fetch["payload"]
    else:
        try:
            load_hint = (
                "Club first load can take 1-2 minutes"
                if club_or_tournament.lower() == "club"
                else "up to 30 seconds"
            )
            with st.spinner(f"Fetching data from API server ({load_hint})..."):
                remote_table_df, remote_payload = _fetch_remote_report_table(**request)
        except Exception as exc:
            st.error(str(exc))
            st.stop()
        st.session_state[fetch_slot] = {
            "sig": fetch_sig,
            "table": remote_table_df,
            "payload": remote_payload,
        }
        st.rerun()
    dataset_type = club_or_tournament.lower()
    date_range = str(remote_payload.get("date_range", "") or "")
    generated_sql = str(remote_payload.get("generated_sql", "") or "")
    _store_acbl_api_diagnostics(remote_payload)

    # Surface the shrinkage state the API actually applied so users see
    # the headline as Published Elo, with the prior they chose.
    shrinkage_info = remote_payload.get("shrinkage", {}) if isinstance(remote_payload, dict) else {}
    if shrinkage_info:
        anchor = shrinkage_info.get("prior_anchor")
        applied = shrinkage_info.get("applied", False)
        ps = shrinkage_info.get("prior_sessions", 0)
        kind = shrinkage_info.get("kind", "?")
        if applied:
            shrink_msg = (
                f"📐 Headline shows **Published Elo** (Bayesian-shrunk, {kind} prior_anchor={anchor}, "
                f"prior_sessions={ps}). `Player_Elo_Raw` / `Pair_Elo_Raw` available alongside."
            )
        elif anchor is None:
            shrink_msg = (
                "📐 Shrinkage unavailable: no `acbl_*_elo_shrinkage.json` sidecar found. "
                "Run `acbl_elo_ratings_create.py` after the recompute to generate it. "
                "Headline currently shows Raw Elo."
            )
        else:
            shrink_msg = "📐 Shrinkage disabled (prior_sessions=0). Headline shows Raw Elo."
        st.caption(shrink_msg)

    skill_info = remote_payload.get("skill_gate", {}) if isinstance(remote_payload, dict) else {}
    if skill_info:
        applied = skill_info.get("applied", False)
        z_used = skill_info.get("min_skill_z")
        if applied:
            st.caption(
                f"🎯 Skill gate on: rows with Skill_Z < **{z_used}** are hidden "
                "(field-independent card play + par bidding). "
                "Uncheck **Skill gate** in the sidebar to show everyone."
            )
        else:
            st.caption("🎯 Skill gate off. Headline includes every Elo-qualified row.")

    platinum_info = remote_payload.get("platinum_events", {}) if isinstance(remote_payload, dict) else {}
    if platinum_events and isinstance(platinum_info, dict):
        plat_events = platinum_info.get("events") or []
        plat_names = [
            str(row.get("event_name") or row.get("event_id") or "").strip()
            for row in plat_events
            if isinstance(row, dict)
        ]
        plat_names = [name for name in plat_names if name]
        names_text = ", ".join(plat_names) if plat_names else "none found"
        st.caption(
            "**Platinum Events Only** is on: rankings use only events whose ACBL "
            f"`mp_color` is Platinum ({platinum_info.get('event_count', len(plat_events))} "
            f"events: {names_text}). Regional, sectional, and other non-platinum "
            "events are excluded. These events are sparse — lower "
            "Minimum sessions played if the table is empty."
        )

    # Explain the Quality_Rank sidecar column so users understand what it
    # measures and when to look at it.
    st.caption(
        "🎯 Leaderboard is sorted by **Player_Elo_Rank** / "
        "**Pair_Elo_Rank** (pure Bayesian-shrunk Elo). "
        "**Sessions_Played** / **Sessions** count sessions in the selected "
        "Event type; **Tournament_Sessions_Played** / **Club_Sessions_Played** "
        "(or **Tournament_Sessions** / **Club_Sessions** for pairs) and "
        "**Tournament_Elo** / **Club_Elo** are sessions and chess-scaled "
        "published Elo in the other event type (club↔tournament crossover). "
        "The **Quality_Rank** column (after Sessions) is the average of "
        "`Player_Elo_Rank` (or `Pair_Elo_Rank`), `Par_Suit_Rank`, "
        "`Par_Contract_Rank`, and `DD_Tricks_Diff_Rank` over the "
        "qualifying pool — when a player's Quality_Rank is much higher "
        "(worse) than their Elo rank, their Elo is being inflated by "
        "weak-field play. **Lead_Cost_Avg** is the opening leader's mean "
        "tricks lost versus the best double-dummy lead (0 is best, lower is "
        "better; club only), with **Lead_Best_Pct** and **Leads_Scored**. "
        "Click any column header to re-sort."
    )

    colors_note = remote_payload.get("masterpoint_colors") or {}
    if colors_note.get("covered_until") and not colors_note["complete"]:
        last_day = datetime.fromisoformat(colors_note["covered_until"])
        st.caption(
            "**Platinum**, **Gold**, **Red** and **Black** count the masterpoints of games up to "
            f"{last_day:%B} {last_day.day}, {last_day.year}. The points of later {club_or_tournament.lower()} games "
            "are not here yet: a player with only later games has empty cells, and so have these games in "
            "the session history."
        )

    # Explain the unified chess-anchored Elo scale + titles.
    st.caption(
        "♟️ **Elo** is shown on a chess-style scale: 1500 + 400 × (rating − mean) / SD, "
        "with the mean and SD fixed per event type and for players or pairs (players with "
        "10+ sessions there, frozen 2026-12-17, rechecked quarterly). Your number does "
        "not move when you change the filters; it moves only when your rating does. The "
        "**Title** column uses standard bands (≥2400 IM, ≥2500 GM, ≥2600 SGM; "
        "1400–1599 Novice, etc.)."
    )
    st.caption(
        "**Clone_Elo** is the rating this player would have partnered with a "
        "copy of themselves, on the same chess scale as **Player_Elo_Score**. "
        "**Clone_Pct** is the matchpoint percentage that rating implies. "
        "Ratings stay blank below 20 sessions or 3 partners, and when a "
        "player cannot be separated from their only partner."
    )
    foresight_info = remote_payload.get("foresight", {}) if isinstance(remote_payload, dict) else {}
    if foresight and isinstance(foresight_info, dict):
        st.caption(foresight_caption(foresight_info.get("status") or {}))
    _replay_robot_caption(remote_payload, int(top_n))
    field_info = remote_payload.get("field_skills", {}) if isinstance(remote_payload, dict) else {}
    if field_skills_on and isinstance(field_info, dict):
        st.caption(field_skills.field_caption(field_info.get("status") or {}))

    # Store online filter and current dataset type for downstream controls
    st.session_state.online_filter = online_filter
    st.session_state.current_dataset_type = dataset_type

    method_desc = f"{rating_method} method"
    platinum_suffix = " — Platinum Events Only" if platinum_events else ""
    if rating_type == "Players":
        title = f"Top {top_n} ACBL {club_or_tournament} Players by {elo_rating_type} ({method_desc}){platinum_suffix}"
    elif rating_type == "Pairs":
        title = f"Top {top_n} ACBL {club_or_tournament} Pairs by {elo_rating_type} ({method_desc}){platinum_suffix}"
    else:
        raise ValueError(f"Invalid rating type: {rating_type}")

    # Store the generated SQL for the display table functionality
    st.session_state.generated_sql = generated_sql
    st.session_state.report_title = title

    # Show SQL-based interface when in table mode
    show_table = st.session_state.get('content_mode') == 'table'
    if show_table:
        if date_range:
            st.subheader(f"{title} From {date_range}")
        else:
            st.subheader(title)
    
        # 1. Show the SQL query used in a compact scrollable container (only if enabled)
        if st.session_state.get('show_sql_query', False):
            with st.expander("SQL Query", expanded=False):
                st.code(generated_sql, language='sql')
    
        # 2. Show results from remote API
        cache_key = _acbl_report_cache_key(
            club_or_tournament, rating_type, int(top_n), int(min_sessions),
            rating_method, int(moving_avg_days), elo_rating_type, date_range,
            online_filter, st.session_state.get('masterpoints_filter', 'All'),
            int(st.session_state.get('acbl_prior_sessions', ACBL_DEFAULT_PRIOR_SESSIONS)),
            strata=strata,
            platinum_events=platinum_events,
            min_skill_z=min_skill_z,
            foresight=foresight,
            replays=replays,
            field_skills_on=field_skills_on,
        )
        st.session_state.acbl_report_cache_key = cache_key
        st.session_state.acbl_club_or_tournament = club_or_tournament
        st.session_state.acbl_report_title = title
        st.session_state.acbl_date_range_str = date_range
        if remote_table_df is not None:
            st.session_state[cache_key] = remote_table_df
        try:
            table_df, _used_cache = _get_cached_report_table_df(cache_key)
        except KeyError:
            st.error("Report data not available. Please refresh.")
            return
    
        # Display results with paginated AgGrid (page size = LEADERBOARD_PAGE_SIZE)
        if 'table_df' in locals():
            st.markdown(f"### 📊 Query Results ({len(table_df)} rows)")
            render_rank_note(st)
            # Standardize on Polars for filtering; convert to pandas only right before AgGrid
            work_df = table_df
            try:
                if not hasattr(work_df, 'select'):
                    # Convert pandas -> Polars if needed
                    work_df = pl.from_pandas(work_df)
            except Exception:
                pass
            if searches:
                st.info(_acbl_search_note(
                    len(work_df), int(top_n), rating_type, int(min_sessions), remote_payload.get("pool"),
                    looks_for_player=looks_for_player, masterpoints_range=masterpoints_range,
                    gate_on=min_skill_z > SKILL_GATE_DISABLED,
                ))
        
            # Convert to pandas for AgGrid
            # Convert to pandas for AgGrid rendering
            display_df = work_df.to_pandas()
            # Force columns whose names suggest numeric content (e.g. *_Rank,
            # *_Score, *_Pct, MasterPoints, Sessions_Played) to numeric
            # dtype so AgGrid sorts them numerically instead of alphabetically.
            # Defensive against JSON round-trips that leave nullable INTEGER
            # columns as pandas object dtype.
            coerce_numeric_columns(display_df)
        
            # Use AgGrid with pagination (same pattern as FFBridge leaderboard)
            from st_aggrid import (
                GridOptionsBuilder,
                AgGrid,
                AgGridTheme,
                ColumnsAutoSizeMode,
                DataReturnMode,
                JsCode,
            )

            page_size = LEADERBOARD_PAGE_SIZE
            gb = GridOptionsBuilder.from_dataframe(display_df)
            gb.configure_selection(selection_mode='single', use_checkbox=False)  # Enable single row selection
            gb.configure_pagination(
                enabled=True,
                paginationAutoPageSize=False,
                paginationPageSize=page_size,
            )
            gb.configure_default_column(
                cellStyle={'color': 'black', 'font-size': '12px'},
                suppressMenu=True,
                wrapHeaderText=True,
                autoHeaderHeight=False,
            )

            # Configure numeric columns for proper sorting.
            # IMPORTANT: streamlit-aggrid 1.1.x serializes the DataFrame to
            # the JS side in a way that delivers cell values as STRINGS,
            # so `type=['numericColumn']` alone is not enough (it only
            # right-aligns + sets the number filter); without an explicit
            # numeric comparator AgGrid would sort "10" before "2".
            numeric_comparator = JsCode(NUMERIC_NULLS_LAST_COMPARATOR_JS)
            for col in display_df.columns:
                if pd.api.types.is_numeric_dtype(display_df[col]):
                    gb.configure_column(
                        col,
                        type=['numericColumn', 'numberColumnFilter'],
                        comparator=numeric_comparator,
                    )

            if "Player_ID" in display_df.columns and display_df["Player_ID"].astype(str).str.startswith("S:").any():
                for rank_col in ("Player_Elo_Rank",):
                    if rank_col in display_df.columns:
                        gb.configure_column(
                            rank_col,
                            type=['numericColumn', 'numberColumnFilter'],
                            comparator=JsCode(REPLAY_RANK_COMPARATOR_JS),
                            valueFormatter=JsCode(REPLAY_RANK_FORMATTER_JS),
                        )
                if "Player_Name" in display_df.columns:
                    gb.configure_column("Player_Name", tooltipValueGetter=JsCode(
                        "function(p){ return (p.data && typeof p.data.Player_ID === 'string' && "
                        "p.data.Player_ID.startsWith('S:')) ? " + json.dumps(REPLAY_TOOLTIP) + " : null; }"))

            # Skip URL cell renderers on the main leaderboard (detail grids still link).
            gb.configure_side_bar()
            gridOptions = gb.build()
            gridOptions['getRowStyle'] = JsCode(REPLAY_ROW_STYLE_JS)
            gridOptions['tooltipShowDelay'] = 300

            gridOptions['rowHeight'] = LEADERBOARD_ROW_HEIGHT
            gridOptions['headerHeight'] = 50
            gridOptions['suppressHorizontalScroll'] = False  # Allow horizontal scrollbar if needed
            gridOptions['domLayout'] = 'normal'

            total_rows = len(display_df)
            exact_height = leaderboard_aggrid_viewport_height(
                total_rows, page_size, pagination=True,
            )

            st.caption("Click a row to view session history details")
        
            # Create dynamic key that resets selection when data/filters change
            dynamic_key = _acbl_leaderboard_aggrid_key(
                rating_type, int(top_n), int(min_sessions), rating_method,
                elo_rating_type, online_filter,
                st.session_state.get('masterpoints_filter', 'All'),
                st.session_state.get('player_name_filter', ''),
                st.session_state.get('player_number_filter', ''),
                strata=strata,
                platinum_events=platinum_events,
                replays=replays,
            )
        
            default_sort = default_leaderboard_sort_model(display_df.columns)
            sort_model = current_leaderboard_sort(st.session_state, dynamic_key, default_sort)
            apply_sort_model_to_grid_options(gridOptions, sort_model)
            grid_response = AgGrid(
                display_df,
                gridOptions=gridOptions,
                height=exact_height,
                columns_auto_size_mode=ColumnsAutoSizeMode.NO_AUTOSIZE,
                theme=AgGridTheme.BALHAM,
                data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
                key=dynamic_key,
                allow_unsafe_jscode=True,
                update_on=["selectionChanged", "sortChanged"],
            )
            remember_leaderboard_sort(
                st.session_state, dynamic_key, grid_response, default_sort,
            )
        
            # --- Row-click detail view ---
            selected_rows = grid_response.get('selected_rows', None)
            if selected_rows is not None and len(selected_rows) > 0:
                selected_row = selected_rows.iloc[0] if hasattr(selected_rows, 'iloc') else selected_rows[0]
                try:
                    with st.spinner("Loading session history from ACBL API..."):
                        if rating_type == "Players":
                            player_id = str(selected_row.get("Player_ID", ""))
                            player_name = selected_row.get("Player_Name", "Unknown")
                            if not player_id:
                                st.warning("Missing Player_ID in selected row.")
                            elif acbl_shadows.is_shadow(player_id):
                                _render_replay_robot_detail(player_id, remote_payload)
                            else:
                                scroll_to_here(f"acbl:{club_or_tournament}:player:{player_id}")
                                _render_vs_morty(player_id, player_name)
                                st.markdown(f"#### Session History: **{player_name}** ({player_id})")
                                detail = _fetch_remote_detail_table(
                                    club_or_tournament=club_or_tournament,
                                    rating_type=rating_type,
                                    elo_rating_type=elo_rating_type,
                                    date_from=date_from,
                                    online_filter=online_filter,
                                    player_id=player_id,
                                    strata=strata,
                                    platinum_events=platinum_events,
                                )
                                if detail.is_empty():
                                    st.info("No session data found for this player.")
                                else:
                                    n_sessions = (
                                        detail.filter(pl.col("Session").is_not_null())
                                        .get_column("Session")
                                        .n_unique()
                                    )
                                    st.caption(f"{len(detail)} boards across {n_sessions} sessions — click a session to see opponents and boards")
                                    _show_sql_query_block(
                                        f"""SELECT *
    FROM acbl_detail_api
    WHERE rating_type = 'Players'
      AND player_id = '{player_id}'
    ORDER BY Date DESC, Session DESC, Round ASC, Board ASC;"""
                                    )
                                    st.markdown("#### Sessions")
                                    selected_session = _render_session_summary(
                                        detail,
                                        key=f"sessions_player_{player_id}",
                                        club_or_tournament=club_or_tournament,
                                    )
                                    if selected_session is not None:
                                        scroll_to_here(f"acbl:{club_or_tournament}:session:{selected_session['Session']}")
                                        _show_opponent_aggregation(detail, selected_session)
                                        session_id = selected_session["Session"]
                                        st.markdown(f"#### Boards — Session {session_id}")
                                        _render_detail_aggrid(
                                            detail.filter(pl.col("Session") == session_id),
                                            key=f"detail_player_remote_{player_id}_{session_id}",
                                        )
                        else:
                            pair_ids = str(selected_row.get("Pair_IDs", ""))
                            pair_names = selected_row.get("Pair_Names", "Unknown")
                            if not pair_ids:
                                st.warning("Missing Pair_IDs in selected row.")
                            else:
                                scroll_to_here(f"acbl:{club_or_tournament}:pair:{pair_ids}")
                                st.markdown(f"#### Session History: **{pair_names}**")
                                detail = _fetch_remote_detail_table(
                                    club_or_tournament=club_or_tournament,
                                    rating_type=rating_type,
                                    elo_rating_type=elo_rating_type,
                                    date_from=date_from,
                                    online_filter=online_filter,
                                    pair_ids=pair_ids,
                                    strata=strata,
                                    platinum_events=platinum_events,
                                )
                                if detail.is_empty():
                                    st.info("No session data found for this pair.")
                                else:
                                    n_sessions = (
                                        detail.filter(pl.col("Session").is_not_null())
                                        .get_column("Session")
                                        .n_unique()
                                    )
                                    st.caption(f"{len(detail)} boards across {n_sessions} sessions — click a session to see opponents and boards")
                                    _show_sql_query_block(
                                        f"""SELECT *
    FROM acbl_detail_api
    WHERE rating_type = 'Pairs'
      AND pair_ids = '{pair_ids}'
    ORDER BY Date DESC, Session DESC, Round ASC, Board ASC;"""
                                    )
                                    st.markdown("#### Sessions")
                                    selected_session = _render_session_summary(
                                        detail,
                                        key=f"sessions_pair_{pair_ids}",
                                        club_or_tournament=club_or_tournament,
                                    )
                                    if selected_session is not None:
                                        scroll_to_here(f"acbl:{club_or_tournament}:session:{selected_session['Session']}")
                                        _show_opponent_aggregation(detail, selected_session)
                                        session_id = selected_session["Session"]
                                        st.markdown(f"#### Boards — Session {session_id}")
                                        _render_detail_aggrid(
                                            detail.filter(pl.col("Session") == session_id),
                                            key=f"detail_pair_remote_{pair_ids}_{session_id}",
                                        )
                except Exception as exc:
                    st.error(f"Session detail API request failed: {exc}")
        
            # Mark that table is displayed (lightweight state only)
            st.session_state.table_displayed = True
    
        # 3. SQL Query Interface for additional queries (only if enabled)
        if st.session_state.get('show_sql_query', False) and st.session_state.get('enable_custom_queries', False):
            st.markdown("---")
            st.markdown("### 🔍 Run Additional SQL Queries")
            st.caption("Query the filtered board-level table ``self`` on the API (macros like {Elo_Col_N} are substituted).")
        
        
            # Initialize SQL query history if not exists
            if 'sql_query_history' not in st.session_state:
                st.session_state.sql_query_history = []
        
            # Add the generated query to history automatically (only once)
            content_is_table = st.session_state.get('content_mode') == 'table'
            if content_is_table and st.session_state.get('generated_sql'):
                if not any(h['query'] == st.session_state.generated_sql for h in st.session_state.sql_query_history):
                    st.session_state.sql_query_history.append({
                        'query': st.session_state.generated_sql,
                        'result': table_df,
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'auto_generated': True
                    })
        
            # Display additional query results (excluding the auto-generated one already shown above)
            additional_queries = [q for q in st.session_state.sql_query_history if not q.get('auto_generated', False)]
            if additional_queries:
                st.markdown("### 📋 Additional Query Results")
            
                # Show results in reverse order (most recent first)
                for i, query_result in enumerate(reversed(additional_queries)):
                    query_label = f"Query {len(additional_queries) - i} ({query_result['timestamp']})"
                
                    with st.expander(query_label, expanded=(i == 0)):
                        st.code(query_result['query'], language='sql')
                        ShowDataFrameTable(
                            query_result['result'], 
                            key=f"sql_result_{len(additional_queries) - i}",
                            output_method='aggrid',
                            height_rows=25
                        )
        
            # SQL Query input - fixed at bottom using streamlit-extras bottom container
            with bottom():
                query = st.text_input(
                    "💬 SQL Query (press Enter to execute):",
                    value='',
                    placeholder="SELECT Player_ID_N, Player_Name_N, {Elo_Col_N} FROM self LIMIT 20",
                    key="sql_query_text_input",
                    on_change=lambda: st.session_state.update({"execute_query_now": True})
                )

            # Execute query when Enter pressed
            if st.session_state.get('execute_query_now') and st.session_state.get('sql_query_text_input', '').strip():
                with st.spinner('ΓÅ│ Executing query...'):
                    try:
                        # Process query
                        processed_query = st.session_state.get('sql_query_text_input', '').strip()
                        if 'from ' not in processed_query.lower():
                            processed_query = 'FROM self ' + processed_query
                    
                        # Show the query being executed
                        if st.session_state.get('show_sql_query', False):
                            st.code(processed_query, language='sql')
                    
                        result_df, processed_query = _fetch_remote_sql(
                            processed_query,
                            st.session_state.get("_acbl_sidebar_ctx") or {},
                        )
                    
                        # Store in history
                        st.session_state.sql_query_history.append({
                            'query': st.session_state.get('sql_query_text_input', ''),
                            'result': result_df,
                            'timestamp': datetime.now().strftime('%H:%M:%S')
                        })
                    
                        st.success(f"✅ Query executed successfully! Returned {len(result_df)} rows.")
                    
                        # Display the result immediately
                        st.markdown("### 📊 Query Result")
                        st.code(st.session_state.get('sql_query_text_input', ''), language='sql')
                        ShowDataFrameTable(
                            result_df, 
                            key=f"sql_result_current_{datetime.now().strftime('%H%M%S')}",
                            output_method='aggrid',
                            height_rows=25
                        )
                    
                    except Exception as e:
                        st.error(f"❌ SQL Error: {e}")
                        if 'processed_query' in locals():
                            st.info(f"📝 Your query was transformed to:")
                            st.code(processed_query, language='sql')
                    finally:
                        # Reset flag so we don't re-run on each rerun
                        st.session_state.execute_query_now = False


def main():
    """Main application function."""
    # UI Configuration - must be first Streamlit command
    st.set_page_config(
        page_title="Unofficial ACBL Elo Ratings Playground",
        page_icon=ASSISTANT_LOGO_URL,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    # Initialize session state
    initialize_session_state()

    # Apply URL query params -> session state BEFORE widgets render (first run only).
    init_url_params_to_state(st, ACBL_URL_PARAMS)

    # API-only mode: require remote API base URL.
    api_base_url = _acbl_api_base_url()
    if not api_base_url:
        st.error(
            "ACBL_API_BASE_URL is required. This Streamlit app now runs in API-only mode. "
            "Set ACBL_API_BASE_URL to your deployed ACBL API service URL."
        )
        st.stop()
    
    # Apply common dark green/gold theme (shared with FFBridge app)
    apply_app_theme(st)
    widen_scrollbars()
    if faq_requested(st):
        render_faq_page(st, "acbl", "ACBL Elo Ratings")
        render_app_footer(st, source_line="Data sourced from ACBL club and tournament results", diagnostics_lines=[])
        return

    # Styled header
    st.markdown(f"""
        <div style="text-align: center; padding: 0 0 1rem 0; margin-top: -2rem;">
            <h1 style="font-size: 2.8rem; margin-bottom: 0.2rem;">
                <img src="{ASSISTANT_LOGO_URL}" style="height: 2.5rem; vertical-align: middle; margin-right: 0.5rem;">
                Morty's Unofficial ACBL Elo Ratings Playground
            </h1>
            <p style="color: #ffc107; font-size: 1.2rem; font-weight: 500; opacity: 0.9;">
                An interactive playground for ACBL Elo ratings
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    stick_it_good()

    # Sidebar will be created after data loading is complete
    # Set default values for data loading
    date_from = None  # Default to all time for initial loading

    # Load all columns initially (sidebar controls will be available after loading)
    # Initialize SQL query settings
    if 'show_sql_query' not in st.session_state:
        st.session_state.show_sql_query = False
    if 'enable_custom_queries' not in st.session_state:
        st.session_state.enable_custom_queries = False
    if 'sql_queries' not in st.session_state:
        st.session_state.sql_queries = []

    # -------------------------------
    # Create Sidebar Controls (After Data Loading)
    # -------------------------------

    with st.sidebar:
        # Improve contrast for sidebar expander titles (e.g., Developer Settings)
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] details summary p {
                color: #ffc107 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.sidebar.markdown(
            (
                '<div style="display:flex;align-items:center;gap:0.6rem;margin:0 0 0.75rem 0;">'
                f'<img src="{ASSISTANT_LOGO_URL}" alt="Morty" width="40" height="40" '
                'style="width:2.5rem;height:2.5rem;border-radius:50%;flex:0 0 auto;">'
                '<div style="font-size:1.05rem;font-weight:700;line-height:1.25;">ACBL Elo Ratings</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Build:{st.session_state.app_datetime}")
        st.sidebar.markdown("🔗 [What is Elo Rating?](https://en.wikipedia.org/wiki/Elo_rating_system)")
        st.sidebar.markdown(f"❓ [FAQ: questions players ask]({FAQ_LINK})")
        club_or_tournament = st.radio(
            "Event type",
            options=["Club", "Tournament"],
            index=0,
            horizontal=True,
            key="event_type",
        )
        if club_or_tournament == "Tournament":
            platinum_events = st.toggle(
                "Platinum Events Only",
                value=False,
                key="acbl_platinum_events",
                persist_state="session",
                help=(
                    "Rank players and pairs using only tournament events that "
                    "award platinum masterpoints. Every other event is ignored."
                ),
            )
        else:
            platinum_events = False
        rating_type = st.radio("Rating type", options=["Players", "Pairs"], index=0, horizontal=True, key="rating_type")
        top_n = st.number_input(
            "Top N players or pairs",
            min_value=50,
            max_value=5000,
            value=250,
            step=50,
            key="acbl_top_n",
        )
        min_sessions = st.number_input(
            "Minimum sessions played",
            min_value=1,
            max_value=200,
            value=30,
            step=1,
            key="acbl_min_sessions",
        )
        rating_method = st.selectbox(
            "Elo Rating statistic",
            options=["Latest", "Avg", "Max"],
            index=0,
            key="acbl_rating_method",
            help=(
                "How to aggregate each player/pair's per-session Elo into a "
                "single headline value. 'Latest' (default) shows the most "
                "recent end-of-session Elo - what most rating systems publish. "
                "'Avg' averages every board-level Elo (favors early "
                "plateauers). 'Max' shows the highest ever reached."
            ),
        )
        
        # Moving average days - not used anymore (Moving Avg disabled due to memory issues)
        moving_avg_days = 10  # Default value
        
        # Elo rating type selector - filter options based on rating type
        if rating_type == "Players":
            # Players don't have Expected Rating (only individual player ratings)
            elo_options = [
                "Current Rating (End of Session)",
                "Rating at Start of Session", 
                "Rating at Event Start",
                "Rating at Event End"
            ]
        else:  # Pairs
            # Pairs have all rating types including Expected Rating
            elo_options = [
                "Current Rating (End of Session)",
                "Rating at Start of Session", 
                "Rating at Event Start",
                "Rating at Event End",
                "Expected Rating"
            ]
        
        # Guard: if session state holds a value that is no longer valid for the
        # current rating_type (e.g. Pairs->Players removes "Expected Rating"),
        # reset to default so the widget doesn't raise.
        if (
            "elo_rating_type" in st.session_state
            and st.session_state.elo_rating_type not in elo_options
        ):
            st.session_state.elo_rating_type = elo_options[0]

        elo_rating_type = st.selectbox(
            "Elo rating moment",
            options=elo_options,
            index=0,
            key="elo_rating_type",
            help="Choose timing of Elo analysis"
        )
        
        # Player filters use stable session keys to avoid rerun inconsistencies.
        def _on_player_filter_enter():
            # Ensure table is shown when ENTER is pressed in either filter.
            st.session_state.show_main_content = True
            st.session_state.content_mode = 'table'

        if "acbl_player_query" not in st.session_state:
            number = str(st.session_state.get("player_number_filter") or "").strip()
            name = str(st.session_state.get("player_name_filter") or "").strip()
            st.session_state.acbl_player_query = number or name
        player_query = st.text_input(
            "Player number or name",
            placeholder="2663279 or Robert Salita",
            help=(
                "One box. Digits match an ACBL number. "
                "Anything else is a fuzzy name. For pairs, either partner matches."
            ),
            key="acbl_player_query",
            on_change=_on_player_filter_enter,
        )
        player_name_filter, player_number_filter = split_player_query(player_query)
        st.session_state.player_name_filter = player_name_filter
        st.session_state.player_number_filter = player_number_filter
        
        # Date range quick filter (default All time)
        date_range_choice = st.selectbox(
            "Date range",
            options=list(_DATE_RANGE_OPTIONS),
            index=0,
            key="acbl_date_range",
        )
        
        # Game type filter (Local / Online / All)
        online_filter = st.selectbox(
            "Game type",
            options=["All", "Local Only", "Online Only"],
            index=1,
            key="acbl_online_filter",
            help="Filter by game type: Local (in-person), Online (virtual), or All games"
        )

        # Event MP-limit strata (default: open / unlimited top flight)
        if (
            "acbl_strata" in st.session_state
            and st.session_state.acbl_strata not in STRATA_OPTIONS
        ):
            st.session_state.acbl_strata = STRATA_DEFAULT
        strata = st.selectbox(
            "Strata",
            options=list(STRATA_OPTIONS),
            index=list(STRATA_OPTIONS).index(STRATA_DEFAULT),
            key="acbl_strata",
            help=(
                "Filter which games count toward Elo. Open = unlimited top MP limit "
                "(includes stratified open-top club games). Restricted buckets use "
                "the event's top MP ceiling. Orthogonal to Masterpoints Range "
                "(player holdings)."
            ),
        )
        
        # Masterpoints range filter (Players only)
        masterpoints_options = ["All"] + [format_masterpoints_label(lo, hi) for (lo, hi) in MASTERPOINT_RANGES]
        # Guard against stale session value (e.g. options changed) before widget render
        if (
            "acbl_masterpoints" in st.session_state
            and st.session_state.acbl_masterpoints not in masterpoints_options
        ):
            st.session_state.acbl_masterpoints = "All"

        masterpoints_filter = "All"
        if rating_type == "Players":
            masterpoints_filter = st.selectbox(
                "Masterpoints Range",
                options=masterpoints_options,
                index=0,
                key="acbl_masterpoints",
                help="Filter players by ACBL MasterPoints range"
            )
        # When Pairs is selected, the widget is hidden and downstream filtering
        # is skipped; the widget's session value (acbl_masterpoints) is kept
        # around so URL state and the next Players switch preserve user intent.
        st.session_state.masterpoints_filter = masterpoints_filter

        # Bayesian shrinkage strength: higher values pull low-evidence ratings
        # toward the global median, suppressing "hot intermediate with limited
        # games" surprises in the leaderboard. 0 disables shrinkage entirely.
        prior_sessions = st.slider(
            "Shrinkage prior (sessions)",
            min_value=0,
            max_value=200,
            value=ACBL_DEFAULT_PRIOR_SESSIONS,
            step=5,
            key="acbl_prior_sessions",
            help=(
                "Bayesian shrinkage prior weight in 'sessions equivalent'. "
                "Higher values pull less-played players/pairs toward the "
                "global median rating, dampening leaderboard noise from "
                "small-sample outliers. 0 disables shrinkage."
            ),
        )

        skill_gate_on = st.checkbox(
            "Skill gate",
            value=True,
            key="acbl_skill_gate_on",
            help=(
                "Hide players/pairs whose field-independent Skill_Z "
                "(card play + par bidding) is below the threshold. "
                "Tournament default 0.0 drops Thomas-class last-board spikes. "
                "Club default 0.7 drops Zubatch-class local inflation. "
                "Uncheck to show the raw Elo list."
            ),
        )
        event_kind = club_or_tournament.lower()
        default_z = default_min_skill_z(event_kind)
        slider_key = f"acbl_min_skill_z_{event_kind}"
        if "acbl_skill_gates" not in st.session_state:
            # First run: a value in the link is meant for the event type of the link, not for the other one.
            linked = st.session_state.get("acbl_min_skill_z")
            st.session_state.acbl_skill_gates = (
                {event_kind: float(linked)} if linked is not None and 0.0 <= float(linked) <= 2.0 else {}
            )
        skill_gates = st.session_state.acbl_skill_gates
        if slider_key not in st.session_state:
            st.session_state[slider_key] = skill_gates.get(event_kind, default_z)
        min_skill_z_slider = st.slider(
            "Minimum Skill_Z",
            min_value=0.0,
            max_value=2.0,
            step=0.05,
            key=slider_key,
            disabled=not skill_gate_on,
            help=(
                "Pool z-score of DD_Tricks_Diff + Par_Suit + Par_Contract. "
                "Higher is stricter."
            ),
        )
        min_skill_z = (
            float(SKILL_GATE_DISABLED)
            if not skill_gate_on
            else float(min_skill_z_slider)
        )
        skill_gates[event_kind] = float(min_skill_z_slider)
        # For the link only. The two event types have different defaults, so the default itself is left out here.
        st.session_state.acbl_min_skill_z = None if min_skill_z == default_z else min_skill_z

        _replay_robot_list()
        st.checkbox(
            "Bidding and play vs the field",
            key="acbl_field_skills",
            help=(
                "Adds Bid_DD_Pct (each contract scored at double dummy and matchpointed against the other tables on "
                "the board, 50 = field), Declarer_vs_Field, Defense_vs_Field and Lead_Cost_vs_Field (tricks against "
                "the other tables on the same board), with 95% half-widths. Slower: one more pass over the boards."
            ),
        )

        generate_pdf = st.button("Generate PDF", type="primary")
        st.caption("PDF uses the leaderboard's last column sort.")
        
        
        # Other Morty websites
        st.sidebar.markdown('<p style="color: #ffc107; font-weight: 600;">Other Morty websites</p>', unsafe_allow_html=True)
        st.sidebar.markdown("🔗 [Bridge Chatbot](https://chat.7nt.info)")
        st.sidebar.markdown("🔗 [ACBL Elo Ratings](https://acbl-elo.7nt.info)")
        st.sidebar.markdown("🔗 [ACBL Postmortem](https://acbl.postmortem.chat)")
        st.sidebar.markdown("🔗 [ACBL Statistics](https://acbl-stats.7nt.info)")
        st.sidebar.markdown("🔗 [FFBridge Elo Ratings](https://ffbridge-elo.7nt.info)")
        st.sidebar.markdown("🔗 [FFBridge Postmortem](https://ffbridge.postmortem.chat)")
        st.sidebar.markdown("🔗 [FFBridge Statistics](https://ffbridge-stats.7nt.info)")
        st.sidebar.markdown("🔗 [PBN/LIN Postmortem](https://pbn.postmortem.chat)")

        st.sidebar.markdown("---")
        # Bound by key to st.session_state.show_sql_query (initialized False).
        st.sidebar.checkbox(
            "Show SQL query",
            key="show_sql_query",
            help="Show the SQL query above each table produced by SQL.",
        )

        # Developer Settings (custom SQL panel requires "Show SQL query" above)
        with st.sidebar.expander("🔧 **Developer Settings**"):
            enable_custom_queries = st.checkbox(
                "Enable custom queries",
                value=st.session_state.get("enable_custom_queries", False),
                help="Show the 'Run Additional SQL Queries' panel below the results table."
            )
            st.session_state.enable_custom_queries = enable_custom_queries
            st.session_state.use_sql_engine = True
            st.checkbox(
                "Show foresight columns",
                key="acbl_show_foresight",
                help=FORESIGHT_CHECKBOX_HELP,
            )

    # Persist current sidebar state to URL query params for shareable links.
    sync_state_to_url_params(st, ACBL_URL_PARAMS)

    # Floor to midnight so post-fetch st.rerun() keeps a stable fetch-cache signature.
    date_from = _acbl_date_from_for_choice(date_range_choice)

    st.session_state["_acbl_sidebar_ctx"] = {
        "club_or_tournament": club_or_tournament,
        "rating_type": rating_type,
        "top_n": int(top_n),
        "min_sessions": int(min_sessions),
        "rating_method": rating_method,
        "moving_avg_days": int(moving_avg_days),
        "elo_rating_type": elo_rating_type,
        "date_from": date_from,
        "online_filter": online_filter,
        "strata": strata,
        "platinum_events": bool(platinum_events),
        "min_skill_z": float(min_skill_z),
        "prior_sessions": int(prior_sessions),
        "replays": str(st.session_state.get("acbl_replays", "") or ""),
        "field_skills": bool(st.session_state.get("acbl_field_skills", False)),
    }

    # -------------------------------
    # Report Generation
    # -------------------------------
    # Track current settings to detect changes
    current_settings = {
        "club_or_tournament": club_or_tournament,
        "rating_type": rating_type,
        "top_n": int(top_n),
        "min_sessions": int(min_sessions),
        "rating_method": rating_method,
        "moving_avg_days": moving_avg_days,
        "elo_rating_type": elo_rating_type,
        "date_range_choice": date_range_choice,
        "online_filter": online_filter,
        "strata": strata,
        "platinum_events": bool(platinum_events),
        "min_skill_z": float(min_skill_z),
    }
    
    # Check if settings have changed since last report
    if 'last_settings' not in st.session_state:
        st.session_state.last_settings = current_settings
        settings_changed = False
    else:
        settings_changed = st.session_state.last_settings != current_settings
    
    # Clear table_displayed flag if settings changed
    if settings_changed:
        st.session_state.table_displayed = False
        st.session_state.last_settings = current_settings
        
        # Clear previous results immediately when settings change
        import gc
        _clear_table_cache()
        st.session_state.pop("_acbl_report_fetch_cache", None)
        st.session_state.pop("_acbl_search_fetch_cache", None)
        if 'sql_query_history' in st.session_state:
            st.session_state.sql_query_history = []
        gc.collect()
    
    # Persist the display state in session_state
    if generate_pdf:
        st.session_state.show_main_content = True
        st.session_state.content_mode = 'pdf'
    
    # Any control change keeps content visible (auto-refresh); just ensure mode is set
    if st.session_state.get('show_main_content') and not st.session_state.get('content_mode'):
        st.session_state.content_mode = 'table'
    
    st.session_state.previous_settings = current_settings.copy()
    
    # Always show main content (auto-started on first load)
    show_main_content = st.session_state.get('show_main_content', False)
    
    if not show_main_content:
        st.info("Select left sidebar options or click 'Generate PDF' button.")
    else:
        if 'sql_query_history' in st.session_state:
            st.session_state.sql_query_history = st.session_state.sql_query_history[-5:]
        
        _acbl_report_panel()

        # PDF generation when in PDF mode
        if st.session_state.get('content_mode') == 'pdf':
            cache_key = st.session_state.get('acbl_report_cache_key')
            if not cache_key:
                st.error('Report not loaded yet. View the table first.')
                return
            try:
                table_df, _used_cache = _get_cached_report_table_df(cache_key)
                st.info(f"✅ Using cached {rating_type} report for PDF generation ({len(table_df)} rows)")
            except (KeyError, Exception) as e:
                st.error(f"❌ PDF Generation Failed: {e}")
                st.error("Unable to generate PDF. Please try again or contact support if the problem persists.")
                return
            
            created_on = time.strftime("%Y-%m-%d")
            #pdf_title = f"{title} From {date_range}"
            club_or_tournament = st.session_state.get('acbl_club_or_tournament', 'Club')
            title = st.session_state.get('acbl_report_title', 'ACBL Report')
            date_range = st.session_state.get('acbl_date_range_str', '')
            pdf_filename = f"Unofficial Elo Scores for ACBL {club_or_tournament} MatchPoint Games - Top {top_n} {rating_type} {created_on}.pdf"
            # Generate PDF
            try:
                if not hasattr(table_df, 'select'):
                    table_df = pl.from_pandas(table_df)
                table_df = apply_aggrid_sort_model(
                    table_df,
                    st.session_state.get(LEADERBOARD_SORT_MODEL_KEY)
                    or default_leaderboard_sort_model(
                        table_df.columns if hasattr(table_df, "columns") else []
                    ),
                )
                # Enable shrink_to_fit for both Player and Pair reports to prevent truncation
                # really want title, from date to be centered with reduced line spacing between them.
                pdf_bytes = create_pdf([f"## {title}", f"### From {date_range}", "### Created by https://acbl-elo.7nt.info", table_df], title, max_rows=int(top_n), max_cols=None, rows_per_page=(21, 28), shrink_to_fit=True)
            except Exception as e:
                st.error(f"❌ PDF Creation Failed: {e}")
                st.error("Unable to create PDF file. Please try again or contact support if the problem persists.")
                return

            st.download_button(
                label="Download PDF",
                data=pdf_bytes,
                file_name=pdf_filename,
                mime="application/pdf",
            )

    render_app_footer(
        st,
        diagnostics_lines=_acbl_footer_diagnostics_lines(st),
    )


if __name__ == "__main__":
    main()

