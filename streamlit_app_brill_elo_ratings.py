# streamlit_app_brill_elo_ratings.py
"""
Brill Elo Ratings - Streamlit application (https://brill-elo.7nt.info, port 8532)

Elo ratings and skill rankings for the daily events at Brill Bridge Challenge
(https://brill.aalborgdata.dk), where humans and robots each play the same
boards at their own table beside three Brill robots.

The dataset is built by elo_brill.py (see build_brill_elo_parquets.py). This
app loads it, asks the site for newly closed events when the data is older
than BRILL_ELO_MAX_AGE_HOURS, and shows the rankings.
"""

import os

# Prevent Intel Fortran runtime (libifcoremd.dll / MKL) from installing its own
# Ctrl+C handler that crashes with "forrtl: error (200)".
# Must be set before any numpy/scipy/MKL imports.
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import pathlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import polars as pl
import streamlit as st
from st_aggrid import AgGrid, AgGridTheme, ColumnsAutoSizeMode, DataReturnMode, GridOptionsBuilder, JsCode
from streamlit_scroll import scroll_to_here

from streamlitlib.streamlitlib import (
    _ranking_row_click_jscode,
    clear_row_click_hourglass,
    create_pdf,
    widen_scrollbars,
)

import brill_shadows
import elo_brill
from elo_faq import FAQ_LINK, faq_requested, render_faq_page, render_rank_note
from elo_common import (
    ASSISTANT_LOGO_URL,
    LEADERBOARD_PAGE_SIZE,
    LEADERBOARD_ROW_HEIGHT,
    LEADERBOARD_SORT_MODEL_KEY,
    NUMERIC_NULLS_LAST_COMPARATOR_JS,
    apply_aggrid_sort_model,
    apply_app_theme,
    apply_sort_model_to_grid_options,
    coerce_bool,
    coerce_int,
    coerce_numeric_columns,
    current_leaderboard_sort,
    footer_streamlit_app_diagnostics_line,
    init_url_params_to_state,
    leaderboard_aggrid_viewport_height,
    remember_leaderboard_sort,
    render_app_footer,
    sync_state_to_url_params,
)

SITE_URL = "https://brill.aalborgdata.dk"
MAX_AGE_HOURS = float(os.environ.get("BRILL_ELO_MAX_AGE_HOURS", "1"))
# After a failed refresh, serve the data on disk this long before asking the site again.
REFRESH_RETRY_SECONDS = 15 * 60
DEFAULT_MIN_GAMES = 10
SCORING_OPTIONS = ("All", "MP", "IMP")

RANKING_TITLES = {
    "Elo": "Elo Rankings",
    "Declarer": "Best Declarers",
    "Defender": "Best Defenders",
    "Bidding": "Best Bidders",
    "Opening Lead": "Best Opening Leaders",
    "Par": "Par Rankings",
    "Off-system calls": "Off-System Calls (most frequent first)",
}
RANKING_NOTES = {
    "Elo": ("Elo", "Elo_HW", "ACBL_Elo_Est", "Events_Left", "Avg_Pct", "Avg_IMP", "Wins"),
    "Declarer": ("Declarer_vs_Field", "Declarer_vs_Field_HW", "DD_Tricks_Diff_Avg", "Declarer_Pct"),
    "Defender": ("Defense_vs_Field", "Defense_vs_Field_HW", "Defense_Tricks_Diff_Avg", "Defender_Pct"),
    "Bidding": ("Bid_IMP_Avg", "Bid_IMP_HW", "Bid_Pct", "Field_Contract_Rate_Pct"),
    "Opening Lead": ("Lead_Cost_vs_Field", "Lead_Cost_vs_Field_HW", "Lead_Cost_Avg", "Lead_Best_Pct"),
    "Par": ("Par_Rate_vs_Field", "Par_Rate_vs_Field_HW", "Par_Contract_Rate_Pct", "Par_Suit_Rate_Pct",
            "Sacrifice_Rate_Pct", "Par_Score_Rate_Pct", "Par_Diff_Avg"),
    "Off-system calls": ("OffSys_Per_100", "Boards_Bid", "OffSys_Pct", "OffSys_Pct_Effect", "OffSys_IMP_Effect",
                         "OffSys_Bid_IMP_Effect", "OffSys_Par_IMP_Effect"),
}

# URL query param -> sidebar widget session state.
BRILL_URL_PARAMS = {
    "rank": {"session_key": "brill_ranking", "parser": str, "valid_values": tuple(elo_brill.RANKINGS), "default": "Elo"},
    "players": {"session_key": "brill_player_type", "parser": str, "valid_values": elo_brill.PLAYER_TYPE_OPTIONS, "default": "All"},
    "event": {"session_key": "brill_event_type", "parser": str, "default": elo_brill.ALL_EVENTS},
    "scoring": {"session_key": "brill_scoring", "parser": str, "valid_values": SCORING_OPTIONS, "default": "All"},
    "name": {"session_key": "brill_name_filter", "parser": str, "default": ""},
    "date_range": {"session_key": "brill_date_range", "parser": str, "valid_values": elo_brill.DATE_RANGE_OPTIONS, "default": "All time"},
    "min_games": {"session_key": "brill_min_games", "parser": coerce_int(1, 100), "default": DEFAULT_MIN_GAMES},
    "exclude_psych": {"session_key": "brill_exclude_psych", "parser": coerce_bool, "default": True},
    "board_left_lost": {"session_key": "brill_board_left_lost", "parser": coerce_bool, "default": True},
    "mark_left": {"session_key": "brill_mark_left", "parser": coerce_bool, "default": True},
    # Replay robots shown beside the entrants: comma-separated short names (MortyAI,MortyAINovel); none by default.
    "replays": {"session_key": "brill_replays", "parser": str, "default": ""},
}

# What a replay robot is, for the sidebar list and the "Robot (replay)" type in the grids (user, 2026-12-16:
# "replay robots needs a tooltip to explain itself").
REPLAY_TOOLTIP = (
    "Robots that didn't play these events. Their current version bid South's hand on every board after the fact, "
    "Brill's robots bid the other hands and played the cards, and each result is scored against the real field. "
    "They never change any real player's score, rank or Elo; their rank shows where they would have placed."
)

# Hover text on the Type cell of a replay robot row.
_REPLAY_TYPE_TOOLTIP = JsCode("""
function(params) {
    return params.value === '""" + brill_shadows.SHADOW_TYPE + """' ? """ + json.dumps(REPLAY_TOOLTIP) + """ : null;
}
""")

def _rank_comparator(column: str) -> JsCode:
    """Grid sort for a rank column: a replay robot's as-if rank r sits just above the real entrant ranked r
    (elo_brill.rank_sort_key); ties by the ranked value. Missing ranks last."""
    value, higher = elo_brill.RANK_VALUES.get(column, ("", True))
    tie = "vb - va" if higher else "va - vb"
    return JsCode("""
function(valueA, valueB, nodeA, nodeB, isDescending) {
    const replay = (n) => !!(n && n.data && n.data.Type === '""" + brill_shadows.SHADOW_TYPE + """');
    const num = (v) => (v === null || v === undefined || v === '') ? NaN : Number(v);
    let a = num(valueA), b = num(valueB);
    if (Number.isNaN(a) && Number.isNaN(b)) return 0;
    if (Number.isNaN(a)) return isDescending ? -1 : 1;
    if (Number.isNaN(b)) return isDescending ? 1 : -1;
    a -= replay(nodeA) ? 0.5 : 0;
    b -= replay(nodeB) ? 0.5 : 0;
    if (a !== b) return a - b;
    const va = num(nodeA && nodeA.data ? nodeA.data['""" + value + """'] : null);
    const vb = num(nodeB && nodeB.data ? nodeB.data['""" + value + """'] : null);
    if (Number.isNaN(va) || Number.isNaN(vb)) return 0;
    return """ + tie + """;
}
""")


# A replay robot's rank is where it would have placed, shown in parentheses so it doesn't read as a real rank.
_RANK_FORMATTER = JsCode("""
function(params) {
    if (params.value === null || params.value === undefined || params.value === '') return '';
    const replay = params.data && params.data.Type === '""" + brill_shadows.SHADOW_TYPE + """';
    return replay ? '(' + params.value + ')' : String(params.value);
}
""")


def _pdf_frame(df: pl.DataFrame, sort_model: list, mark_left: bool = True) -> pl.DataFrame:
    """The leaderboard as the grid shows it, for the PDF: same order (replay rows at their own places) and
    replay ranks in parentheses."""
    model = [m for m in (sort_model or []) if m.get("colId") in df.columns]
    first = model[0] if model else None
    if first and first["colId"] in elo_brill.RANK_VALUES and len(model) == 1:
        df = elo_brill.sort_by_rank(df, first["colId"])
        if str(first.get("sort", "asc")).lower() == "desc":
            df = df.reverse()
    else:
        df = apply_aggrid_sort_model(df, model)
    if mark_left and {"Events_Left", "Games"} <= set(df.columns):           # the mark of the page's amber cells, as text
        share = 100 * pl.col("Events_Left") / pl.col("Games")
        df = df.with_columns(
            pl.when(elo_brill.left_often()).then(pl.format("{} ({}%)", pl.col("Events_Left"), share.round(0).cast(pl.Int32)))
            .otherwise(pl.col("Events_Left").cast(pl.String)).alias("Events_Left"))
    if "Type" not in df.columns:
        return df
    replay = pl.col("Type") == brill_shadows.SHADOW_TYPE
    ranks = [c for c in df.columns if c in elo_brill.RANK_VALUES]
    return df.with_columns(
        pl.when(replay).then(pl.format("({})", pl.col(c))).otherwise(pl.col(c).cast(pl.String)).alias(c) for c in ranks)


# Entrants who left elo_brill.LEFT_OFTEN_PCT percent or more of their events: amber name and Events_Left, with the share.
LEFT_OFTEN_COLOR = "#ffd98a"
_LEFT_OFTEN_JS = f"params.data && 100 * params.data.Events_Left >= {elo_brill.LEFT_OFTEN_PCT} * params.data.Games"
_LEFT_OFTEN_STYLE = JsCode("""
function(params) {
    const style = {'color': 'black', 'font-size': '12px', 'background-color': ''};
    if (""" + _LEFT_OFTEN_JS + """) { style['background-color'] = '""" + LEFT_OFTEN_COLOR + """'; }
    return style;
}
""")
_LEFT_OFTEN_FORMATTER = JsCode("""
function(params) {
    if (params.value === null || params.value === undefined) { return ''; }
    if (""" + _LEFT_OFTEN_JS + """) {
        return params.value + ' (' + Math.round(100 * params.value / params.data.Games) + '%)';
    }
    return String(params.value);
}
""")
_LEFT_OFTEN_TOOLTIP = JsCode("""
function(params) {
    return (""" + _LEFT_OFTEN_JS + """)
        ? 'Did not finish ' + params.data.Events_Left + ' of ' + params.data.Games + ' events' : null;
}
""")


# Replay (shadow) robot rows: tinted and italic in every grid.
_REPLAY_ROW_STYLE = JsCode("""
function(params) {
    if (params.data && params.data.Type === '""" + brill_shadows.SHADOW_TYPE + """') {
        return {'background-color': '#e8f1fb', 'font-style': 'italic'};
    }
    return null;
}
""")

_URL_CELL_RENDERER = JsCode("""
class UrlCellRenderer {
    init(params) {
        this.eGui = document.createElement('span');
        var v = (params.value === null || params.value === undefined) ? '' : String(params.value).trim();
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
        a.textContent = 'Open postmortem';
        this.eGui.appendChild(a);
    }
    getGui() { return this.eGui; }
    refresh(params) { return false; }
}
""")

# Process-wide: when the last refresh failed, and why.
_refresh_failure: Dict[str, Any] = {}


# -------------------------------
# Dataset
# -------------------------------
@st.cache_resource(show_spinner=False, max_entries=1)
def _load_dataset(version: str) -> Dict[str, Any]:
    """The dataset on disk, with the fixed Elo scale of its all-event ratings.
    version (elo_brill.dataset_version: built_at and the shadow robots file) is the cache key: a rebuild or a new
    replay export loads anew."""
    dataset = elo_brill.load_dataset()
    return {**dataset, "scale": elo_brill.DISPLAY_SCALE}


@st.cache_resource(show_spinner=False, max_entries=48)
def _rated_selection(version: str, event_choice: str, scoring: str, exclude_psych: bool, board_left_lost: bool,
                     shadows: tuple[str, ...] = ()) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Boards and sessions of one event series and scoring, Elo replayed over them alone (psych boards left out
    of the ratings when exclude_psych, the board an entrant left counted as lost when board_left_lost), with the
    chosen replay robots beside the entrants."""
    dataset = _load_dataset(version)
    return elo_brill.rated_selection(dataset["boards"], event_choice, scoring, exclude_psych,
                                     shadow_boards=dataset["shadow_boards"], shadows=shadows,
                                     board_left_lost=board_left_lost)


def _refresh_dataset() -> Optional[str]:
    """Ask Brill for newly closed events when the data is stale.

    Returns a warning to show when the refresh failed and older data is served.
    With no data on disk at all, a failure is raised.
    """
    have_data = elo_brill.dataset_exists()
    age = elo_brill.dataset_age_hours() if have_data else None
    if have_data and age is not None and age < MAX_AGE_HOURS:
        return None
    failed_at = _refresh_failure.get("at")
    if have_data and failed_at and time.time() - failed_at < REFRESH_RETRY_SECONDS:
        return _refresh_failure["message"]
    label = "Checking Brill for new events…" if have_data else "Building the Brill Elo dataset (a few minutes the first time)…"
    try:
        with st.spinner(label):
            elo_brill.update_dataset(max_age_hours=MAX_AGE_HOURS)
    except Exception as exc:  # the site, the sign-in or the solver; older data still serves
        print(f"[brill-elo] refresh failed: {type(exc).__name__}: {exc}", flush=True)
        if not have_data:
            raise
        _refresh_failure["at"] = time.time()
        _refresh_failure["message"] = (
            f"Could not check Brill for new events ({type(exc).__name__}: {exc}). "
            "Showing the data from the last successful update."
        )
        return _refresh_failure["message"]
    _refresh_failure.clear()
    return None


# -------------------------------
# Grids
# -------------------------------
def _aggrid_key_part(value: str) -> str:
    return re.sub(r"[^\w\-]", "_", (value or "").strip())[:48]


def _configure_columns(gb: GridOptionsBuilder, display_df: pd.DataFrame, hidden: tuple[str, ...]) -> None:
    gb.configure_default_column(cellStyle={"color": "black", "font-size": "12px"}, suppressMenu=True)
    numeric_comparator = JsCode(NUMERIC_NULLS_LAST_COMPARATOR_JS)
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            gb.configure_column(col, type=["numericColumn", "numberColumnFilter"], comparator=numeric_comparator)
        if col.endswith("_URL"):
            gb.configure_column(col, cellRenderer=_URL_CELL_RENDERER, width=150)
    if "Type" in display_df.columns:
        gb.configure_column("Type", tooltipValueGetter=_REPLAY_TYPE_TOOLTIP)
        for col in display_df.columns:
            if col in elo_brill.RANK_VALUES:
                gb.configure_column(col, comparator=_rank_comparator(col), valueFormatter=_RANK_FORMATTER)
    for col in hidden:
        if col in display_df.columns:
            gb.configure_column(col, hide=True)


def _selected_row(response: Any) -> Optional[Any]:
    selected = response.get("selected_rows", None) if response is not None else None
    if selected is None or len(selected) == 0:
        return None
    return selected.iloc[0] if hasattr(selected, "iloc") else selected[0]


def _leaderboard_grid(df: pl.DataFrame, key: str, rank_column: str, mark_left: bool = True) -> Any:
    """The leaderboard: paged, one row selectable, sort remembered for the PDF."""
    display_df = df.to_pandas(use_pyarrow_extension_array=False)
    coerce_numeric_columns(display_df)
    gb = GridOptionsBuilder.from_dataframe(display_df)
    gb.configure_selection(selection_mode="single", use_checkbox=False, suppressRowClickSelection=False)
    gb.configure_pagination(enabled=True, paginationAutoPageSize=False, paginationPageSize=LEADERBOARD_PAGE_SIZE)
    _configure_columns(gb, display_df, hidden=("Player_ID",))
    gb.configure_column(rank_column, pinned="left", width=120)
    gb.configure_column("Player_Name", pinned="left", width=180)
    gb.configure_column("Events_Left", width=120)
    if mark_left:
        mark = dict(cellStyle=_LEFT_OFTEN_STYLE, tooltipValueGetter=_LEFT_OFTEN_TOOLTIP)
        gb.configure_column("Player_Name", **mark)
        gb.configure_column("Events_Left", valueFormatter=_LEFT_OFTEN_FORMATTER, **mark)
    gb.configure_column("Type", width=90)
    gb.configure_column("Elo", width=90)
    gb.configure_column("Elo_HW", width=100)
    grid_options = gb.build()
    grid_options["onRowClicked"] = _ranking_row_click_jscode()
    grid_options["getRowStyle"] = _REPLAY_ROW_STYLE
    grid_options["tooltipShowDelay"] = 300
    grid_options["rowHeight"] = LEADERBOARD_ROW_HEIGHT
    grid_options["headerHeight"] = 50
    grid_options["domLayout"] = "normal"
    default_sort = [{"colId": rank_column, "sort": "asc"}]
    apply_sort_model_to_grid_options(grid_options, current_leaderboard_sort(st.session_state, key, default_sort))
    response = AgGrid(
        display_df,
        gridOptions=grid_options,
        columns_auto_size_mode=ColumnsAutoSizeMode.NO_AUTOSIZE,
        theme=AgGridTheme.BALHAM,
        height=leaderboard_aggrid_viewport_height(len(display_df), LEADERBOARD_PAGE_SIZE, pagination=True),
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        key=key,
        allow_unsafe_jscode=True,
        update_on=["selectionChanged", "sortChanged"],
    )
    remember_leaderboard_sort(st.session_state, key, response, default_sort)
    return response


def _detail_grid(df: pl.DataFrame, key: str, selectable: bool = False, hidden: tuple[str, ...] = ()) -> Any:
    """A detail table under the leaderboard, up to 25 rows tall."""
    display_df = df.to_pandas(use_pyarrow_extension_array=False)
    coerce_numeric_columns(display_df)
    gb = GridOptionsBuilder.from_dataframe(display_df)
    if selectable:
        gb.configure_selection(selection_mode="single", use_checkbox=False, suppressRowClickSelection=False)
    _configure_columns(gb, display_df, hidden=hidden)
    grid_options = gb.build()
    if selectable:
        grid_options["onRowClicked"] = _ranking_row_click_jscode()
    if "Type" in display_df.columns:
        grid_options["getRowStyle"] = _REPLAY_ROW_STYLE
        grid_options["tooltipShowDelay"] = 300
    grid_options["rowHeight"] = 28
    grid_options["domLayout"] = "normal"
    visible = max(1, min(len(display_df), 25))
    grid_options["alwaysShowVerticalScroll"] = len(display_df) > 25
    return AgGrid(
        display_df,
        gridOptions=grid_options,
        height=50 + visible * 28 + 20,
        theme=AgGridTheme.BALHAM,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        key=key,
        allow_unsafe_jscode=True,
        update_on=["selectionChanged"] if selectable else [],
    )


def _metric_card(column, label: str, value: str) -> None:
    column.markdown(
        f'<div class="metric-card"><small>{label}</small><br>'
        f'<span style="font-size:1.4rem; color:#ffc107; font-weight:700;">{value}</span></div>',
        unsafe_allow_html=True,
    )


# -------------------------------
# Player detail
# -------------------------------
def _signed(value: Any, digits: int, unit: str = "") -> str:
    return "n/a" if value is None or pd.isna(value) else f"{float(value):+.{digits}f}{unit}"


def _show_offsys_boards(boards: pl.DataFrame, row: Any, player_id: str, key_suffix: str) -> None:
    """The player's off-system calls in the selection: summary line and the flagged boards."""
    flagged = elo_brill.player_offsys_boards(boards, player_id)
    bid = row.get("Boards_Bid")
    if flagged.is_empty():
        st.caption(f"**Off-system calls:** none in {bid if bid is not None else 0} boards bid: no call by this "
                   "entrant was far outside the Brill daily's system (GIB-BBO 2/1) in the selected events.")
        return
    st.markdown(f"##### Off-system calls: {flagged.height} of {bid} boards bid")
    st.caption(
        f"**{row.get('OffSys_Per_100')} per 100 boards.** On these boards the entrant scored "
        f"{row.get('OffSys_Pct')}% against the field; against their other boards that is "
        f"{_signed(row.get('OffSys_Pct_Effect'), 1, ' points')} (±{row.get('OffSys_Pct_Effect_HW')}), "
        f"{_signed(row.get('OffSys_IMP_Effect'), 2)} IMPs a board against the field, "
        f"{_signed(row.get('OffSys_Bid_IMP_Effect'), 2)} on the contract alone (double dummy) and "
        f"{_signed(row.get('OffSys_Par_IMP_Effect'), 2)} against par. "
        "**Why** gives the hand and the card's range; the rules are in the FAQ."
    )
    _detail_grid(flagged, key=f"brill_offsys_{_aggrid_key_part(player_id)}_{key_suffix}")


def _show_player_history(sessions: pl.DataFrame, boards: pl.DataFrame, row: Any, key_suffix: str) -> None:
    player_id = str(row.get("Player_ID"))
    player_name = row.get("Player_Name", "Unknown")
    scroll_to_here(f"brill:player:{player_id}")
    st.markdown(f"#### Event History: **{player_name}** ({row.get('Type', '')})")
    history = elo_brill.player_sessions(sessions, player_id)
    if history.is_empty():
        st.info("No events in the current selection.")
        return
    _show_offsys_boards(boards, row, player_id, key_suffix)
    if brill_shadows.is_shadow(player_id):
        st.caption(
            "**Replay robot.** It did not enter these events: its current model's calls were replayed on the real "
            "boards (Brill's robots in the other seats and playing the contract) and scored against the real tables. "
            "Site_Rank and Pct_Rank are the places it would have had among the real entrants; Field_Elo is their "
            "mean rating, which the replay never changes."
        )
    st.caption(
        f"{history.height} events. Pct is the mean board matchpoint percentage against the other tables, "
        "Site_Rank is Brill's own final rank, Pct_Rank ranks the field by Pct. "
        "Click an event for its standings and this player's boards."
    )
    selected = _selected_row(_detail_grid(
        history, key=f"brill_sessions_{_aggrid_key_part(player_id)}_{key_suffix}",
        selectable=True, hidden=("_tournament_id",),
    ))
    if selected is None:
        return
    tournament_id = str(selected.get("_tournament_id"))
    scroll_to_here(f"brill:event:{tournament_id}:{player_id}")
    st.markdown(f"#### Standings: **{selected.get('Event', '')}**")
    _detail_grid(
        elo_brill.event_standings(sessions, tournament_id),
        key=f"brill_standings_{tournament_id[:8]}_{_aggrid_key_part(player_id)}",
    )
    st.markdown(f"#### Boards: **{player_name}**")
    st.caption(
        "DD_Tricks_Diff is tricks taken minus double-dummy tricks for the declarer. "
        "DD_Lead_Cost is the tricks the opening lead gave up against the best double-dummy lead. "
        "Bid_Score_NS is the final contract scored double dummy, and Bid_IMP_NS its cross-IMPs against "
        "the other tables' contracts, also scored double dummy."
    )
    _detail_grid(
        elo_brill.player_event_boards(boards, tournament_id, player_id),
        key=f"brill_boards_{tournament_id[:8]}_{_aggrid_key_part(player_id)}",
    )


# -------------------------------
# Main UI
# -------------------------------
def _initialize_session_state() -> None:
    if "app_datetime" not in st.session_state:
        st.session_state.app_datetime = datetime.fromtimestamp(
            pathlib.Path(__file__).stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S %Z")


def _replay_robot_list(robots: List[tuple[str, str, str]]) -> tuple[str, ...]:
    """The checkable list of replay robots; returns the Player_IDs ticked. brill_replays (URL "replays") holds the
    short names, so a link keeps the choice."""
    if not robots:
        return ()
    shorts = {pid: brill_shadows.SHADOW_ROBOTS.get(pid, {}).get("short", pid[2:]) for pid, _, _ in robots}
    if "_brill_replays_seeded" not in st.session_state:
        wanted = brill_shadows.parse_ids(st.session_state.get("brill_replays", ""), shorts)
        for pid in shorts:
            st.session_state[f"brill_replay_{shorts[pid]}"] = pid in wanted
        st.session_state._brill_replays_seeded = True
    picked = []
    with st.container(border=True):
        st.markdown("**Replay robots**", help=f"{REPLAY_TOOLTIP} [FAQ]({FAQ_LINK})")
        for pid, name, model in robots:
            if st.checkbox(name, key=f"brill_replay_{shorts[pid]}", help=f"{REPLAY_TOOLTIP}\n\nModel: {model}"):
                picked.append(pid)
    st.session_state.brill_replays = ",".join(shorts[p] for p in picked)
    return tuple(picked)


def _sidebar(event_types: List[str], robots: List[tuple[str, str, str]]) -> Dict[str, Any]:
    with st.sidebar:
        st.markdown(
            (
                '<div style="display:flex;align-items:center;gap:0.6rem;margin:0 0 0.75rem 0;">'
                f'<img src="{ASSISTANT_LOGO_URL}" alt="Morty" width="40" height="40" '
                'style="width:2.5rem;height:2.5rem;border-radius:50%;flex:0 0 auto;">'
                '<div style="font-size:1.05rem;font-weight:700;line-height:1.25;">Brill Elo Ratings</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.caption(f"Build:{st.session_state.app_datetime}")
        st.markdown("[What is Elo Rating?](https://en.wikipedia.org/wiki/Elo_rating_system)")
        st.markdown(f"[FAQ: questions players ask]({FAQ_LINK})")
        st.markdown(f"[Brill Bridge Challenge]({SITE_URL})")

        ranking = st.radio(
            "Rank By", list(elo_brill.RANKINGS), key="brill_ranking",
            help="Elo, or one skill: declarer play, defense, bidding against the field, opening leads, bidding to par.",
        )
        player_type = st.radio(
            "Players", list(elo_brill.PLAYER_TYPE_OPTIONS), key="brill_player_type", horizontal=True,
            help="Show humans, robots or both. Ranks are always among all listed players.",
        )
        event_options = [elo_brill.ALL_EVENTS, *event_types]
        if st.session_state.get("brill_event_type") not in event_options:
            st.session_state.brill_event_type = elo_brill.ALL_EVENTS
        event_choice = st.selectbox(
            "Filter by Event", event_options, key="brill_event_type",
            help=f"Use only the events of one daily series. Elo is replayed over those events alone ([why ranks differ]({FAQ_LINK})).",
        )
        scoring = st.radio(
            "Scoring", list(SCORING_OPTIONS), key="brill_scoring", horizontal=True,
            help=f"Use only matchpoint events or only IMP events. Elo is replayed over those events alone ([why ranks differ]({FAQ_LINK})).",
        )
        name_filter = st.text_input("Player name", key="brill_name_filter", placeholder="Part of a name")
        date_range = st.selectbox(
            "Date range", list(elo_brill.DATE_RANGE_OPTIONS), key="brill_date_range",
            help="Use only the events played in this window. Elo is the rating after the last of them.",
        )
        if "brill_min_games" not in st.session_state:
            st.session_state.brill_min_games = DEFAULT_MIN_GAMES
        min_games = st.slider(
            "Minimum Games", min_value=1, max_value=100, key="brill_min_games",
            help="Events played, in the current selection, to appear in the rankings.",
        )
        if "brill_exclude_psych" not in st.session_state:
            st.session_state.brill_exclude_psych = True
        exclude_psych = st.checkbox(
            "Exclude psych bids", key="brill_exclude_psych",
            help="Leave out of the Elo ratings the boards where the entrant made a call far outside the GIB 2/1 "
                 "card the Brill robots play (the off-system calls: for example a 1NT opening with 13 HCP or a "
                 f"strong 2C on a weak hand). Only that entrant's own rating changes. [FAQ]({FAQ_LINK})",
        )
        if "brill_board_left_lost" not in st.session_state:
            st.session_state.brill_board_left_lost = True
        board_left_lost = st.checkbox(
            "Board left counts as lost", key="brill_board_left_lost",
            help="In an event the entrant did not finish, the first board without a result counts in the Elo rating "
                 "as the worst result any table had on it. Later boards don't count. Unticked, only the finished "
                 f"boards count. [FAQ]({FAQ_LINK})",
        )
        if "brill_mark_left" not in st.session_state:
            st.session_state.brill_mark_left = True
        mark_left = st.checkbox(
            f"Left {elo_brill.LEFT_OFTEN_PCT}%+ of their events unfinished", key="brill_mark_left",
            help=f"Marks in amber the entrants who did not finish {elo_brill.LEFT_OFTEN_PCT}% or more of their events in "
                 "the current selection, with the share in Events_Left. It changes no rating or rank. People also stop "
                 "for lack of time; Brill keeps no reason.",
        )
        shadows = _replay_robot_list(robots)
        generate_pdf = st.button("Export Report to PDF File", width="stretch")
        st.caption("PDF uses the leaderboard's last column sort.")
        st.markdown('<p style="color: #ffc107; font-weight: 600;">Other Morty websites</p>', unsafe_allow_html=True)
        st.markdown("[Bridge Chatbot](https://chat.7nt.info)")
        st.markdown("[ACBL Elo Ratings](https://acbl-elo.7nt.info)")
        st.markdown("[ACBL Postmortem](https://acbl.postmortem.chat)")
        st.markdown("[ACBL Statistics](https://acbl-stats.7nt.info)")
        st.markdown("[Brill Elo Ratings](https://brill-elo.7nt.info)")
        st.markdown("[Brill Postmortem](https://brill.postmortem.chat)")
        st.markdown("[FFBridge Elo Ratings](https://ffbridge-elo.7nt.info)")
        st.markdown("[FFBridge Postmortem](https://ffbridge.postmortem.chat)")
        st.markdown("[FFBridge Statistics](https://ffbridge-stats.7nt.info)")
        st.markdown("[PBN/LIN Postmortem](https://pbn.postmortem.chat)")
    return {
        "ranking": ranking, "player_type": player_type, "event_choice": event_choice, "scoring": scoring,
        "name_filter": name_filter, "date_range": date_range, "min_games": int(min_games),
        "exclude_psych": bool(exclude_psych),
        "board_left_lost": bool(board_left_lost),
        "mark_left": bool(mark_left),
        "shadows": shadows,
        "generate_pdf": generate_pdf,
    }


def main() -> None:
    st.set_page_config(
        page_title="Unofficial Brill Elo Ratings Playground",
        page_icon=ASSISTANT_LOGO_URL,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _initialize_session_state()
    init_url_params_to_state(st, BRILL_URL_PARAMS)
    apply_app_theme(st)
    widen_scrollbars()
    if faq_requested(st):
        render_faq_page(st, "brill", "Brill Elo Ratings")
        render_app_footer(st, source_line=f"Data sourced from Brill Bridge Challenge ({SITE_URL})", diagnostics_lines=[])
        return

    refresh_warning = _refresh_dataset()
    metadata = elo_brill.read_metadata()
    version = elo_brill.dataset_version(metadata)
    dataset = _load_dataset(version)
    # The events that count, not those on disk (elo_brill.RETIRED_EVENT_TYPES); checked_at stays the newest.
    metadata = {**metadata, **{key: dataset["metadata"][key] for key in ("tournaments", "first_date", "last_date")}}
    all_boards: pl.DataFrame = dataset["boards"]
    all_sessions: pl.DataFrame = dataset["sessions"]

    event_types = (
        all_sessions.group_by("Event_Type").agg(pl.col("tournament_id").n_unique().alias("n"))
        .sort("n", "Event_Type", descending=[True, False])["Event_Type"].to_list()
    )
    choices = _sidebar(event_types, dataset.get("shadow_robots", []))
    sync_state_to_url_params(st, BRILL_URL_PARAMS)
    ranking = choices["ranking"]

    st.markdown(f"""
        <div style="text-align: center; padding: 0 0 1rem 0; margin-top: -2rem;">
            <h1 style="font-size: 2.8rem; margin-bottom: 0.2rem;">
                <img src="{ASSISTANT_LOGO_URL}" style="height: 2.5rem; vertical-align: middle; margin-right: 0.5rem;">
                Morty's Unofficial Brill Elo Ratings Playground
            </h1>
            <p style="color: #ffc107; font-size: 1.2rem; font-weight: 500; opacity: 0.9;">
                 {choices["event_choice"]} at Brill Bridge Challenge
            </p>
        </div>
    """, unsafe_allow_html=True)

    players = all_sessions.select("Player_ID", "Player_Type").unique()
    st.caption(
        f"Elo dataset — {metadata['tournaments']} events • {all_boards.height:,} board results • "
        f"{players.height} players ({players.filter(pl.col('Player_Type') == elo_brill.HUMAN).height} humans, "
        f"{players.filter(pl.col('Player_Type') == elo_brill.ROBOT).height} robots) • "
        f"{metadata['first_date']} to {metadata['last_date']} • updated {metadata['built_at'][:16].replace('T', ' ')} UTC"
    )
    if refresh_warning:
        st.warning(refresh_warning)

    date_from = elo_brill.date_range_start(choices["date_range"])
    # The series and scoring filters replay Elo over their own events; the date
    # range then keeps the events in the window, so Elo is as of its last event.
    boards, sessions = _rated_selection(version, choices["event_choice"], choices["scoring"],
                                        choices["exclude_psych"], choices["board_left_lost"], choices["shadows"])
    boards = elo_brill.filter_frame(boards, date_from=date_from)
    sessions = elo_brill.filter_frame(sessions, date_from=date_from)
    table = elo_brill.leaderboard(boards, sessions, dataset["scale"], min_games=choices["min_games"])

    m1, m2, m3, m4 = st.columns(4)
    _metric_card(m1, "Tournaments", str(sessions["tournament_id"].n_unique()))
    _metric_card(m2, "Active Players", str(table.filter(~brill_shadows.shadow_flag()).height))
    _metric_card(m3, "Avg Games", f"{table['Games'].cast(pl.Float64).mean():.1f}" if table.height else "0")
    _metric_card(m4, "Highest Elo", str(table["Elo"].max()) if table.height else "0")
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"### {RANKING_TITLES[ranking]} (Min. {choices['min_games']} games)")
    render_rank_note(st)
    if choices["date_range"] != "All time":
        st.caption(f"Date range: {choices['date_range']} (from {date_from})")
    st.caption(
        "Every entrant sits South at their own table beside three Brill robots and plays the same boards "
        "as the rest of the field. The **Type** column says whether the entrant is a human or a robot."
    )
    if ranking == "Elo":
        st.caption(
            "Elo is replayed in time order over the selected events alone, from each entrant's mean board "
            "matchpoint percentage against the other tables (IMP events included). Choosing one event series "
            "or one scoring gives a rating of its own that never sees the other events. A newcomer's rating "
            "moves fast and settles as their history grows (the step per event falls from 32 to about 9 after "
            "60 events). Every view uses one fixed chess-style scale: **1500** and **400** are the mean and "
            f"standard deviation of the all-event ratings of the players with {elo_brill.SCALE_MIN_GAMES} or more "
            f"events as of {elo_brill.DISPLAY_SCALE_FROZEN_ON}, so a number means the same whichever filters are "
            "set, and it doesn't move on days you don't play. The **Title** column uses standard bands (≥2400 IM, "
            "≥2500 GM, ≥2600 SGM). **Elo_Raw** is the rating before scaling."
        )
    if choices["shadows"]:
        names = ", ".join(n for pid, n, _ in dataset.get("shadow_robots", []) if pid in choices["shadows"])
        st.caption(
            f"**Replay robots shown (tinted rows): {names}.** They did not enter: the current model's calls were "
            "replayed on the real boards (Brill's robots bid the other seats and play the contract) and scored "
            "against the real tables, and their Elo is replayed against the real entrants' ratings, which stay "
            "as they are. Every entrant's rank is among the actual entrants; a replay robot's rank is the place "
            "it would have had. Declare only and Defend only events are left out for them (the entrant does not "
            "bid there)."
        )
    psych = boards.filter(pl.col("Is_OffSys") & ~brill_shadows.shadow_flag())
    if choices["exclude_psych"] and psych.height:
        st.caption(
            f"**Psych bids excluded:** {psych.height} boards of {psych['Player_ID'].n_unique()} entrants (calls far "
            "outside the GIB 2/1 card) are left out of their own Elo; everyone else's rating is unchanged. The "
            "other columns still count every board. Untick **Exclude psych bids** to rate every board."
        )
    left = sessions.filter((pl.col("Boards") < pl.col("Boards_In_Event")) & ~brill_shadows.shadow_flag())
    if choices["board_left_lost"] and left.height:
        st.caption(
            f"**Board left counts as lost:** {left['Player_ID'].n_unique()} entrants did not finish {left.height} of "
            "their events. There the first board without a result counts in their Elo as the worst result any table "
            "had on it, and the later boards don't count. People also stop for lack of time; Brill keeps no reason. "
            "The other columns count the finished boards. Untick **Board left counts as lost** to rate only those."
        )
    if ranking != "Elo":
        st.caption(
            "Every skill ranking compares each board with the **other tables on the same board**, so a player "
            "who joined later, or played harder deals, is not ranked up or down for the boards they happened "
            "to get. The **_HW** column is the 95% range: ranks closer together than that are not reliably apart."
        )
    for column in (*RANKING_NOTES[ranking], *(() if ranking == "Elo" else ("Events_Left",))):
        if not (ranking == "Elo" and column == "Elo"):
            st.caption(f"**{column}**: {elo_brill.METRIC_DEFINITIONS[column]}")

    if table.is_empty():
        st.info(f"No players match the minimum requirement of {choices['min_games']} games.")
    else:
        shown = elo_brill.filter_players(
            elo_brill.order_for_ranking(table, ranking), choices["player_type"], choices["name_filter"])
        if shown.is_empty():
            st.info("No players match the Players and name filters.")
        else:
            if choices["mark_left"] and shown.select(elo_brill.left_often().any()).item():
                st.markdown(
                    f'<span style="background:{LEFT_OFTEN_COLOR};color:black;padding:0 6px;border-radius:3px">Amber</span> '
                    f"Left {elo_brill.LEFT_OFTEN_PCT}%+ of their events unfinished (the share is in Events_Left). "
                    "Every skill ranking counts finished boards only. People also stop for lack of time; Brill keeps "
                    "no reason.", unsafe_allow_html=True)
            st.caption("Click a row to view the player's event history")
            rank_column = elo_brill.RANKINGS[ranking][0]
            grid_key = "brill_lb_" + "_".join(_aggrid_key_part(str(part)) for part in (
                ranking, choices["player_type"], choices["event_choice"], choices["scoring"],
                choices["date_range"], choices["min_games"], choices["name_filter"], choices["exclude_psych"],
                choices["board_left_lost"], choices["mark_left"], "-".join(choices["shadows"]), version,
            ))
            row = _selected_row(_leaderboard_grid(shown, grid_key, rank_column, choices["mark_left"]))
            if row is not None:
                _show_player_history(sessions, boards, row, key_suffix=grid_key[-40:])
            st.session_state.display_df = shown.drop("Player_ID")
            st.session_state.report_title = f"Brill {RANKING_TITLES[ranking]} - {datetime.now().strftime('%Y-%m-%d')}"
            st.session_state.report_rank_column = rank_column

    if choices["generate_pdf"] and "display_df" in st.session_state and not st.session_state.display_df.is_empty():
        with st.spinner("Preparing PDF export..."):
            title = st.session_state.get("report_title", "Unofficial Brill Elo Ratings")
            pdf_df = _pdf_frame(
                st.session_state.display_df,
                st.session_state.get(LEADERBOARD_SORT_MODEL_KEY)
                or [{"colId": st.session_state.report_rank_column, "sort": "asc"}],
                mark_left=choices["mark_left"],
            )
            pdf_bytes = create_pdf(
                [
                    f"# {title}",
                    f"### Processed on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                    "### Created by https://brill-elo.7nt.info",
                    pdf_df,
                ],
                title=title,
                shrink_to_fit=True,
            )
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"Brill_Elo_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
            )

    clear_row_click_hourglass()
    render_app_footer(
        st,
        source_line=f"Data sourced from Brill Bridge Challenge ({SITE_URL})",
        diagnostics_lines=[
            footer_streamlit_app_diagnostics_line(st),
            f"Cache: dir={elo_brill.CACHE_DIR} • events={metadata['tournaments']} • "
            f"checked {metadata.get('checked_at', metadata['built_at'])[:16].replace('T', ' ')} UTC",
        ],
    )


if __name__ == "__main__":
    main()
