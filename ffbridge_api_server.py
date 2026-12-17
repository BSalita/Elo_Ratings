"""First-party REST API for persisted FFBridge Elo reports, and the read-only Brill Elo routes (brill_api, /brill/*)."""

from __future__ import annotations

import os
import re
import threading
from datetime import datetime, timezone

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, BeforeValidator, Field

import brill_api
import ffbridge_board_service as boards
import ffbridge_report_service as reports
import ffbridge_session_ranking_service as rankings
from streamlitlib.memory_usage import get_memory_usage_dict


FFBRIDGE_API_BUILD_TAG = "2026-12-15-brill-elo-routes"
app = FastAPI(title="FFBridge Elo API", version="1.7.0")
# Brill Elo (brill-elo.7nt.info) reads the dataset the Brill Elo app builds in BRILL_ELO_CACHE_DIR.
app.include_router(brill_api.router)


def _optional_player_id(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not re.fullmatch(reports.PLAYER_ID_PATTERN, text):
        raise ValueError(reports.PLAYER_ID_ERROR)
    return text


OptionalPlayerId = Annotated[str | None, BeforeValidator(_optional_player_id)]


class PlayerHistorySqlBody(BaseModel):
    player_id: OptionalPlayerId = None
    sql: str
    score: str = Field("Scratch", pattern="^(Scratch|Handicap)$")
    limit: int = Field(reports.DEFAULT_HISTORY_SQL_LIMIT, ge=1, le=reports.MAX_HISTORY_SQL_LIMIT)
    api_backend: str | None = None


class EloSqlBody(BaseModel):
    sql: str = Field(..., min_length=1)


def _run(callable_, /, **kwargs):
    try:
        return callable_(**kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _warm_dataset() -> None:
    try:
        reports.load_results()
        print("[ffbridge-api] dataset warmup done", flush=True)
    except Exception as exc:
        print(f"[ffbridge-api] dataset warmup failed: {exc}", flush=True)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_warm_dataset, name="ffbridge-api-warmup", daemon=True).start()
    threading.Thread(target=brill_api.warm, name="brill-elo-api-warmup", daemon=True).start()


@app.get("/health")
def health() -> dict:
    """Liveness only. Do not load parquets here — that OOMs the shared container
    and makes MortyBridgeMCP's 2s health probe time out while Streamlit stays up.
    Dataset details live on /ffbridge/dataset-info.
    """
    return {
        "status": "ok",
        "service": "ffbridge-api",
        "api_version": app.version,
        "build_tag": FFBRIDGE_API_BUILD_TAG,
        "memory": get_memory_usage_dict(),
    }


@app.get("/ffbridge/dataset-info")
def dataset_info(
    api_backend: str | None = Query(None),
) -> dict:
    return _run(reports.dataset_info, api_key=api_backend)


@app.get("/ffbridge/report")
def leaderboard_report(
    rating_type: str = Query("Players", pattern="^(Players|Pairs)$"),
    score: str = Query("Scratch", pattern="^(Scratch|Handicap)$"),
    top_n: int = Query(reports.DEFAULT_TOP_N, ge=1, le=5000),
    min_games: int = Query(reports.DEFAULT_MIN_GAMES, ge=1, le=10000),
    prior_sessions: int = Query(
        reports.DEFAULT_PRIOR_SESSIONS, ge=0, le=1000
    ),
    api_backend: str | None = Query(None),
    series_id: str | None = Query(None),
    tournament_name: str | None = Query(None),
    tournament: str | None = Query(None),
    tournament_contains: str | None = Query(None),
    club: str | None = Query(None),
    player_name: str | None = Query(None),
    player_number: str | None = Query(None, pattern=r"^\d*$"),
    date_range: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    sort_by: str | None = Query(None),
    sort_descending: bool | None = Query(None),
    foresight: bool = Query(
        False,
        description=(
            "Add Foresight_Z, Lead_Foresight_Z, Guess_Foresight_Z and Home_Edge_Z "
            "(peer z-scores; see foresight.metric_definitions in the response)."
        ),
    ),
    replays: str = Query(
        "",
        description=(
            "Replay robots to place on the scratch Players leaderboard: comma-separated short names (MortyAI). "
            "Morty AI did not play: its calls were replayed on a sample of real simultaneous sessions and it is "
            "rated against the real players' ratings, held fixed. Real rows unchanged. Empty: none."
        ),
    ),
) -> dict:
    """Return filtered Elo rows with role-aware bridge-quality metrics."""
    tournament_filters = [
        value
        for value in (
            series_id,
            tournament_name,
            tournament,
            tournament_contains,
        )
        if value
    ]
    if len(tournament_filters) > 1:
        raise HTTPException(
            status_code=422,
            detail=(
                "Pass only one of series_id, tournament_name, tournament, "
                "or tournament_contains"
            ),
        )
    return _run(
        reports.run_leaderboard_report,
        rating=rating_type,
        score=score,
        top_n=top_n,
        min_games=min_games,
        prior_sessions=prior_sessions,
        api_key=api_backend,
        series_id=series_id or tournament_name,
        tournament=tournament,
        tournament_contains=tournament_contains,
        club=club,
        player_name=player_name,
        player_number=player_number,
        date_range=date_range,
        date_from=date_from,
        date_to=date_to,
        sort_by=sort_by,
        sort_descending=sort_descending,
        foresight=foresight,
        replays=replays,
    )


@app.get("/ffbridge/favorites")
def favorites_catalog(favorite_id: str | None = Query(None)) -> dict:
    try:
        return reports.list_favorites(favorite_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/ffbridge/sql")
def elo_sql(
    body: EloSqlBody,
    rating_type: str = Query("Players", pattern="^(Players|Pairs)$"),
    score: str = Query("Scratch", pattern="^(Scratch|Handicap)$"),
    top_n: int = Query(reports.DEFAULT_TOP_N, ge=1, le=5000),
    min_games: int = Query(reports.DEFAULT_MIN_GAMES, ge=1, le=10000),
    prior_sessions: int = Query(reports.DEFAULT_PRIOR_SESSIONS, ge=0, le=1000),
    api_backend: str | None = Query(None),
    series_id: str | None = Query(None),
    tournament: str | None = Query(None),
    tournament_contains: str | None = Query(None),
    club: str | None = Query(None),
    date_range: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    limit: int = Query(reports.DEFAULT_ELO_SQL_LIMIT, ge=1, le=reports.MAX_ELO_SQL_LIMIT),
) -> dict:
    """DuckDB SELECT against filtered session rows registered as table ``self``."""
    return _run(
        reports.run_elo_sql,
        sql=body.sql,
        rating=rating_type,
        score=score,
        top_n=top_n,
        min_games=min_games,
        prior_sessions=prior_sessions,
        api_key=api_backend,
        series_id=series_id,
        tournament=tournament,
        tournament_contains=tournament_contains,
        club=club,
        date_range=date_range,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )


@app.get("/ffbridge/tournaments")
def tournaments(
    club: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    contains: str | None = Query(None),
    limit: int = Query(500, ge=1, le=5000),
    api_backend: str | None = Query(None),
) -> dict:
    return _run(
        reports.list_tournaments,
        club=club,
        date_from=date_from,
        date_to=date_to,
        contains=contains,
        limit=limit,
        api_key=api_backend,
    )


@app.get("/ffbridge/player-lookup")
def player_lookup(
    name: str = Query(..., min_length=1),
    limit: int = Query(reports.DEFAULT_PLAYER_LOOKUP_LIMIT, ge=1, le=50),
) -> dict:
    """Resolve an FFBridge player name or number from the local persons index."""
    return _run(reports.run_player_lookup, name=name, limit=limit)


@app.get("/ffbridge/player-history")
def player_history(
    player_id: str = Query(..., pattern=reports.PLAYER_ID_PATTERN),
    limit: int = Query(100, ge=1, le=500),
    score: str = Query("Scratch", pattern="^(Scratch|Handicap)$"),
    max_national_rank: int | None = Query(None, ge=1, le=5000),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    api_backend: str | None = Query(None),
) -> dict:
    """Return canonical score provenance and Results_URL for newest sessions."""
    return _run(
        reports.run_player_history,
        player_id=player_id,
        limit=limit,
        score=score,
        max_national_rank=max_national_rank,
        date_from=date_from,
        date_to=date_to,
        api_key=api_backend,
    )


@app.get("/ffbridge/player-history/schema")
def player_history_schema(
    player_id: OptionalPlayerId = None,
    score: str = Query("Scratch", pattern="^(Scratch|Handicap)$"),
    api_backend: str | None = Query(None),
) -> dict:
    """Column names and dtypes for history table `self`. Omit player_id for the field."""
    return _run(
        reports.player_history_schema,
        player_id=player_id,
        score=score,
        api_key=api_backend,
    )


@app.post("/ffbridge/player-history/sql")
def player_history_sql(body: PlayerHistorySqlBody) -> dict:
    """DuckDB SELECT against history registered as table `self`. Omit player_id for every pair."""
    return _run(
        reports.run_player_history_sql,
        player_id=body.player_id,
        sql=body.sql,
        score=body.score,
        limit=body.limit,
        api_key=body.api_backend,
    )


@app.get("/ffbridge/board-results")
def board_results(
    session_id: str = Query(..., pattern=r"^\d+$"),
    board_number: int = Query(..., ge=1),
    force_refresh: bool = Query(False),
) -> dict:
    """Return all published results for one board across all session clubs."""
    return _run(
        boards.get_board_results,
        session_id=session_id,
        board_number=board_number,
        force_refresh=force_refresh,
    )


@app.get("/ffbridge/session-ranking")
def session_ranking(
    session_id: str = Query(..., pattern=r"^\d+$"),
    scope: str = Query("national", pattern="^(national|club)$"),
    club_code: str | None = Query(None),
    api_backend: str | None = Query(None),
) -> dict:
    """Official per-pair scratch and handicap ranking for one FFBridge session."""
    return _run(
        rankings.get_session_ranking,
        session_id=session_id,
        scope=scope,
        club_code=club_code,
        api_key=api_backend,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("FFBRIDGE_API_PORT", "8511"))
    started_at = datetime.now(timezone.utc)
    print(f"[ffbridge-api] start {started_at.isoformat()} port={port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
