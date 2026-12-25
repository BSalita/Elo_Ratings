"""Reusable historical FFBridge board-quality pipeline.

The module is deliberately free of import-time I/O.  Callers must explicitly
choose an output directory before any artifact is written.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import polars as pl
import requests


# 3: opening-lead columns (DD_Lead_Cost, Lead_Is_DD_Best, SD_Lead_Cost).
# 4: Deal_Mismatch on the board parquet; flagged rows left out of the sidecars.
SCHEMA_VERSION = 4
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
_NATIVE_IMPORT_ATTEMPTS = 4
DEFAULT_SOURCE_DIR = pathlib.Path(r"E:\bridge\data\ffbridge\data")
DEFAULT_CUTOFF = date.today()
DEFAULT_DISCOVERY_START = date(2026, 1, 1)
BOARD_FILENAME = "ffbridge_quality_boards.parquet"
PLAYER_FILENAME = "ffbridge_quality_players.parquet"
PAIR_FILENAME = "ffbridge_quality_pairs.parquet"
METADATA_FILENAME = "ffbridge_quality_metadata.json"
FRAGMENT_DIRNAME = "session_fragments"
HRS_CACHE_FILENAME = "ffbridge_hand_records_cache.parquet"
# Solved SD lead positions (make_sd_lead_cache), kept beside the raw source
# directory and shared by stage 1, Club BridgeStats (stage 2) and the archive.
SD_LEAD_CACHE_DIRNAME = "ffbridge_sd_lead_cache"
# Single-dummy samples per side for each new deal. Deals cached with fewer
# are re-solved only by backfill_sd_trials (ffbridge_sd_backfill.py).
SD_PRODUCTIONS = 40
AUDIT_MANIFEST_FILENAME = "ffbridge_cache_audit.json"
IDENTITY_CACHE_FILENAME = "ffbridge_identity_map.json"
_EV_SUMMARY_RE = re.compile(r"^EV_(NS|EW)_[NESW]_[SHDCN]_[1-7]_(V|NV)$")
_EV_PAIR_MAX_RE = re.compile(r"^EV_(NS|EW)_(V|NV)_Max$")
SEATS = ("N", "E", "S", "W")
# Opening-lead scores from mlBridge (add_dd_lead_cost / add_sd_lead_score).
# Null on boards with no recorded lead, on sessions taken from the training
# parquet (it has no lead columns), and SD_Lead_Cost when the single-dummy
# lead option did not run.
LEAD_QUALITY_DTYPES = {
    "DD_Lead_Cost": pl.UInt8,
    "Lead_Is_DD_Best": pl.Boolean,
    "SD_Lead_Cost": pl.Float32,
}
# The opening leader sits to the declarer's left: seat -> declarer it leads against.
LEAD_DECLARER_FOR_SEAT = {"N": "W", "E": "N", "S": "E", "W": "S"}
QUALITY_COLUMNS = (
    "Is_Par_Suit",
    "Is_Sacrifice",
    "Sacrifice_Opportunity",
    "Par_Contract_Score_NS",
    "Par_Contract_Score_EW",
    "DD_Tricks_Diff",
    *LEAD_QUALITY_DTYPES,
)
QUALITY_BOARD_COLUMNS = (
    "session_id",
    "board_id",
    "Board",
    "group_id",
    "team_id",
    "Date",
    "Pair_Declarer_Direction",
    "Declarer_Direction",
    *(f"Player_ID_{seat}" for seat in SEATS),
    "Pair_ID_NS",
    "Pair_ID_EW",
    *QUALITY_COLUMNS,
)
# True where the row's club did not play FFBridge's official deal (see
# postmortem-ffbridge/ffbridge_deal_check.py). Written to the board parquet
# only (session fragments do not store it); every quality metric leaves
# these rows out. Elo ratings from FFBridge percentages are unaffected.
DEAL_MISMATCH_COLUMN = "Deal_Mismatch"
# Each table's contract scored at double-dummy tricks, NS view (0 when passed out). Joined into the board parquet
# from the club board-results file (CLUB_BOARD_RESULTS_FILENAME) when it is present; session fragments do not store
# it. Feeds the bidding-against-the-field figure (bid_dd_pct). Sessions newer than that file have none.
DD_SCORE_COLUMN = "DD_Score_NS"
CLUB_BOARD_RESULTS_FILENAME = "ffbridge_club_board_results_augmented.parquet"
QUALITY_METRIC_DEFINITIONS = {
    "DD_Tricks_Diff_Avg": {
        "formula": "mean(Tricks - DD_Tricks)",
        "attribution": "declarer only; declaring partnership in pair reports",
    },
    "DD_Tricks_Declared": {
        "formula": "count of boards where Tricks-DD is defined",
        "attribution": "declarer only; declaring partnership in pair reports",
    },
    "Par_Contract_Rate_Pct": {
        "formula": "success percentage derived from +1 when directional DD score >= directional par, otherwise -1",
        "attribution": "both partnerships on every board",
    },
    "Par_Suit_Rate_Pct": {
        "formula": "par-strain declarations / all declarations",
        "attribution": "declaring partnership",
    },
    "Sacrifice_Rate_Pct": {
        "formula": "DD score equals negative directional par / negative-par declarations",
        "attribution": "declaring partnership",
    },
    "Lead_Cost_Avg": {
        "formula": "mean(DD_Lead_Cost): defenders' tricks lost vs the best double-dummy opening lead; 0 is best, lower is better",
        "attribution": "opening leader only; defending partnership in pair reports",
    },
    "Lead_Best_Pct": {
        "formula": "leads with Lead_Is_DD_Best / scored leads",
        "attribution": "opening leader only; defending partnership in pair reports",
    },
    "Leads_Scored": {
        "formula": "count of opening leads with a DD_Lead_Cost",
        "attribution": "opening leader only; defending partnership in pair reports",
    },
    "SD_Lead_Cost_Avg": {
        "formula": "mean(SD_Lead_Cost): single-dummy tricks lost vs the best lead; null when the single-dummy lead score was not computed",
        "attribution": "opening leader only; defending partnership in pair reports",
    },
    "filter_scope": "same sessions and teams selected by the leaderboard filters",
    "deal_mismatch": (
        "results whose club did not play the official deal (Deal_Mismatch) are left "
        "out of every metric above"
    ),
    "ranks": (
        "a rank needs 30 boards behind the figure (contracts declared, leads made, sacrifice chances); "
        "below that the figure is shown, the rank is empty and the row comes last in a list sorted by it"
    ),
}


@dataclass(frozen=True)
class SessionAudit:
    session_id: str
    session_date: str
    metadata_path: str
    in_training: bool
    ranking_present: bool
    expected_team_ids: tuple[str, ...]
    present_team_ids: tuple[str, ...]
    missing_team_ids: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.ranking_present and not self.missing_team_ids


@dataclass(frozen=True)
class AuditReport:
    source_dir: str
    cutoff: str
    training_session_count: int
    cached_session_count: int
    sessions: tuple[SessionAudit, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["summary"] = {
            "sessions_through_cutoff": len(self.sessions),
            "covered_by_training": sum(s.in_training for s in self.sessions),
            "missing_from_training": sum(not s.in_training for s in self.sessions),
            "complete_raw_sessions": sum(s.complete for s in self.sessions),
            "missing_rankings": sum(not s.ranking_present for s in self.sessions),
            "missing_team_score_files": sum(len(s.missing_team_ids) for s in self.sessions),
        }
        return result


class NoQualityRowsError(ValueError):
    """The upstream session publishes no rows that can produce quality metrics."""


class LancelotDDMismatchError(ValueError):
    """Lancelot's embedded DD table does not match ddss on the audit sample."""


def _read_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON from {path}: {exc}") from exc


def _atomic_write_json(
    value: Any,
    path: pathlib.Path,
    *,
    skip_if_exists: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        for attempt in range(10):
            if skip_if_exists and path.is_file():
                return
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _fragment_schema_is_current(path: pathlib.Path) -> bool:
    """Reuse a session fragment only when it already has schema-v2 columns."""
    return set(QUALITY_BOARD_COLUMNS).issubset(pl.read_parquet_schema(path))


def _atomic_write_parquet(frame: pl.DataFrame, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        frame.write_parquet(temporary)
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _clean_identifier(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"none", "null"}:
        return None
    if normalized.endswith(".0") and normalized[:-2].isdigit():
        normalized = normalized[:-2]
    if normalized.isdigit():
        normalized = normalized.lstrip("0") or "0"
    return normalized


def stable_pair_id(player_a: Any, player_b: Any) -> str | None:
    """Return the current FFBridge Elo pair key (lexical IDs joined by ``_``)."""
    first = _clean_identifier(player_a)
    second = _clean_identifier(player_b)
    if first is None or second is None:
        return None
    return "_".join(sorted((first, second)))


def _session_date(metadata: Mapping[str, Any]) -> date:
    candidates: list[Any] = [metadata.get("date"), metadata.get("startDate")]
    candidates.extend(
        group_session.get("date")
        for group_session in metadata.get("groupSessions") or []
        if isinstance(group_session, Mapping)
    )
    for candidate in candidates:
        if candidate in (None, ""):
            continue
        try:
            return datetime.fromisoformat(str(candidate).replace("Z", "+00:00")).date()
        except ValueError:
            continue
    raise ValueError(f"Session {metadata.get('id')!r} has no parseable date")


def load_session_metadata(
    source_dir: pathlib.Path = DEFAULT_SOURCE_DIR,
    cutoff: date = DEFAULT_CUTOFF,
) -> dict[str, tuple[date, pathlib.Path, dict[str, Any]]]:
    sessions_dir = pathlib.Path(source_dir) / "competitions" / "sessions"
    if not sessions_dir.is_dir():
        raise FileNotFoundError(f"Session metadata directory not found: {sessions_dir}")
    sessions: dict[str, tuple[date, pathlib.Path, dict[str, Any]]] = {}
    for path in sorted(sessions_dir.glob("*.json")):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            raise ValueError(f"Session metadata must be an object: {path}")
        session_id = _clean_identifier(payload.get("id") or path.stem)
        if session_id is None:
            raise ValueError(f"Session metadata has no ID: {path}")
        session_date = _session_date(payload)
        if session_date <= cutoff:
            if session_id in sessions:
                raise ValueError(f"Duplicate session metadata for {session_id}")
            sessions[session_id] = (session_date, path, payload)
    return sessions


def discover_session_metadata(
    source_dir: pathlib.Path = DEFAULT_SOURCE_DIR,
    *,
    start_date: date = DEFAULT_DISCOVERY_START,
    cutoff: date | None = None,
    timeout: float = 30.0,
    delay: float = 0.1,
) -> int:
    """Discover Lancelot sessions in a date window and cache their metadata."""
    if cutoff is None:
        cutoff = date.today()
    if start_date > cutoff:
        raise ValueError(
            f"Discovery start {start_date.isoformat()} is after cutoff "
            f"{cutoff.isoformat()}"
        )

    ffbridge = _import_ffbridge_lib()
    sessions_dir = pathlib.Path(source_dir) / "competitions" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    writes = 0
    seen_ids: set[str] = set()

    with requests.Session() as http:
        for lancelot_series_id in sorted(ffbridge.LANCELOT_TO_MIGRATION):
            page = 1
            while True:
                payload = ffbridge.get_simultaneous_sessions_page(
                    lancelot_series_id,
                    page=page,
                    per_page=80,
                    timeout=timeout,
                    rate_limit_delay=delay,
                    session=http,
                )
                if not isinstance(payload, Mapping):
                    raise ValueError(
                        f"Session discovery returned non-object for series "
                        f"{lancelot_series_id}, page {page}"
                    )
                items = payload.get("items")
                if not isinstance(items, list):
                    raise ValueError(
                        f"Session discovery lacks items for series "
                        f"{lancelot_series_id}, page {page}"
                    )
                for item in items:
                    if not isinstance(item, Mapping):
                        raise ValueError(
                            f"Malformed session metadata for series "
                            f"{lancelot_series_id}, page {page}"
                        )
                    session_id = _clean_identifier(item.get("id"))
                    if session_id is None or session_id in seen_ids:
                        continue
                    seen_ids.add(session_id)
                    session_day = _session_date(item)
                    if not start_date <= session_day <= cutoff:
                        continue
                    path = sessions_dir / f"{session_id}.json"
                    if path.is_file():
                        continue
                    metadata = dict(item)
                    metadata["series_id"] = ffbridge.LANCELOT_TO_MIGRATION[
                        lancelot_series_id
                    ]
                    metadata["lancelot_series_id"] = lancelot_series_id
                    _atomic_write_json(metadata, path, skip_if_exists=True)
                    writes += 1

                pagination = payload.get("pagination") or {}
                if not isinstance(pagination, Mapping):
                    raise ValueError(
                        f"Malformed pagination for series {lancelot_series_id}, "
                        f"page {page}"
                    )
                if not pagination.get("has_next_page", False):
                    break
                page += 1
    return writes


def training_session_ids(training_parquet: pathlib.Path) -> set[str]:
    path = pathlib.Path(training_parquet)
    if not path.is_file():
        raise FileNotFoundError(f"Training parquet not found: {path}")
    schema = pl.scan_parquet(path).collect_schema()
    if "session_id" not in schema:
        raise ValueError(f"Training parquet lacks session_id: {path}")
    values = (
        pl.scan_parquet(path)
        .select(pl.col("session_id").cast(pl.String).unique())
        .collect()["session_id"]
        .to_list()
    )
    return {value for raw in values if (value := _clean_identifier(raw)) is not None}


def _ranking_team_ids(ranking: Any, path: pathlib.Path) -> tuple[str, ...]:
    if not isinstance(ranking, list):
        raise ValueError(f"Ranking must be a JSON list: {path}")
    ids: set[str] = set()
    ns_ids: set[str] = set()
    for row in ranking:
        if not isinstance(row, dict):
            raise ValueError(f"Ranking rows must be objects: {path}")
        team = row.get("team")
        team_id = _clean_identifier(team.get("id") if isinstance(team, dict) else None)
        if team_id is not None:
            ids.add(team_id)
            orientation = str(
                row.get("orientation")
                or (team.get("orientation") if isinstance(team, dict) else "")
                or ""
            ).upper()
            if orientation == "NS":
                ns_ids.add(team_id)
    # A team-score response contains the full four-seat lineup, so one endpoint
    # per table is sufficient. In ordinary simultaneous pairs sessions the NS
    # ranking rows provide exactly that covering set.
    return tuple(sorted(ns_ids or ids))


def default_audit_manifest_path(source_dir: pathlib.Path | None = None) -> pathlib.Path:
    return pathlib.Path(source_dir or DEFAULT_SOURCE_DIR).parent / AUDIT_MANIFEST_FILENAME


def _load_audit_manifest(path: pathlib.Path) -> dict[str, tuple[str, ...]]:
    if not path.is_file():
        return {}
    payload = _read_json(path)
    return {
        str(session_id): tuple(str(team_id) for team_id in team_ids)
        for session_id, team_ids in payload["complete_sessions"].items()
    }


def audit_historical_cache(
    source_dir: pathlib.Path = DEFAULT_SOURCE_DIR,
    training_parquet: pathlib.Path | None = None,
    cutoff: date = DEFAULT_CUTOFF,
    *,
    manifest_path: pathlib.Path | None = None,
    metadata: Mapping[str, tuple[date, pathlib.Path, dict[str, Any]]] | None = None,
) -> AuditReport:
    """Compare session metadata with the raw ranking/team-score cache.

    Raw files never change once a session is complete, so ``manifest_path``
    records complete sessions and their team IDs; later audits reuse them
    instead of re-reading every ranking and checking every team-score file.
    """
    source_dir = pathlib.Path(source_dir)
    training_path = training_parquet or source_dir / "ffbridge_training_data_df.parquet"
    covered = training_session_ids(training_path)
    if metadata is None:
        metadata = load_session_metadata(source_dir, cutoff)
    known = _load_audit_manifest(manifest_path) if manifest_path is not None else {}
    audited: list[SessionAudit] = []
    for session_id, (session_date, metadata_path, _) in metadata.items():
        if session_date > cutoff:
            continue
        known_team_ids = known.get(session_id)
        if known_team_ids is not None:
            audited.append(
                SessionAudit(
                    session_id=session_id,
                    session_date=session_date.isoformat(),
                    metadata_path=str(metadata_path),
                    in_training=session_id in covered,
                    ranking_present=True,
                    expected_team_ids=known_team_ids,
                    present_team_ids=known_team_ids,
                    missing_team_ids=(),
                )
            )
            continue
        ranking_path = source_dir / "results" / "sessions" / session_id / "ranking.json"
        ranking_present = ranking_path.is_file()
        team_ids = _ranking_team_ids(_read_json(ranking_path), ranking_path) if ranking_present else ()
        present = tuple(
            team_id
            for team_id in team_ids
            if (
                source_dir
                / "results"
                / "teams"
                / team_id
                / "session"
                / session_id
                / "scores.json"
            ).is_file()
        )
        missing = tuple(sorted(set(team_ids) - set(present)))
        audited.append(
            SessionAudit(
                session_id=session_id,
                session_date=session_date.isoformat(),
                metadata_path=str(metadata_path),
                in_training=session_id in covered,
                ranking_present=ranking_present,
                expected_team_ids=team_ids,
                present_team_ids=present,
                missing_team_ids=missing,
            )
        )
    audited.sort(key=lambda item: (item.session_date, item.session_id))
    if manifest_path is not None:
        complete = {
            session.session_id: session.expected_team_ids
            for session in audited
            if session.complete
        }
        if any(known.get(session_id) != team_ids for session_id, team_ids in complete.items()):
            merged = {**known, **complete}
            _atomic_write_json(
                {
                    "complete_sessions": {
                        session_id: list(team_ids)
                        for session_id, team_ids in sorted(merged.items())
                    }
                },
                manifest_path,
            )
    return AuditReport(
        source_dir=str(source_dir),
        cutoff=cutoff.isoformat(),
        training_session_count=len(covered & set(metadata)),
        cached_session_count=len(audited),
        sessions=tuple(audited),
    )


def _import_ffbridge_lib() -> Any:
    root = pathlib.Path(__file__).resolve().parent
    mlbridge = next(
        (path for path in (root / "mlBridge", root.parent / "mlBridge") if path.is_dir()),
        None,
    )
    if mlbridge is None:
        raise FileNotFoundError("mlBridge not found at ./mlBridge or ../mlBridge")
    if str(mlbridge.parent) not in sys.path:
        sys.path.insert(0, str(mlbridge.parent))
    from mlBridge import mlBridgeFFLib  # type: ignore

    return mlBridgeFFLib


def fetch_missing_artifacts(
    report: AuditReport,
    *,
    timeout: float = 60.0,
    delay: float = 0.1,
    max_attempts: int = 6,
    workers: int = 8,
) -> int:
    """Fetch only audit-reported missing files and write them to the raw cache."""
    ffbridge = _import_ffbridge_lib()
    source_dir = pathlib.Path(report.source_dir)
    writes = 0
    pending_sessions = [
        session
        for session in report.sessions
        if not session.ranking_present or session.missing_team_ids
    ]
    iterator: Iterable[SessionAudit] = pending_sessions
    if pending_sessions:
        from tqdm import tqdm

        iterator = tqdm(pending_sessions, desc="Fetching missing FFBridge artifacts")

    def fetch(call: Any, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(1, max_attempts + 1):
            try:
                return call(*args, **kwargs)
            except requests.HTTPError as exc:
                status = getattr(exc.response, "status_code", None)
                if status == 404 or attempt == max_attempts:
                    raise
                time.sleep(min(30.0, float(2 ** (attempt - 1))))
            except requests.RequestException:
                if attempt == max_attempts:
                    raise
                time.sleep(min(30.0, float(2 ** (attempt - 1))))
        raise AssertionError("unreachable")

    with requests.Session() as http:
        for session in iterator:
            ranking_path = (
                source_dir / "results" / "sessions" / session.session_id / "ranking.json"
            )
            if not session.ranking_present:
                try:
                    ranking = fetch(
                        ffbridge.get_session_ranking,
                        int(session.session_id),
                        timeout=timeout,
                        rate_limit_delay=delay,
                        session=http,
                    )
                except requests.HTTPError as exc:
                    if getattr(exc.response, "status_code", None) == 404:
                        continue
                    raise
                except requests.RequestException as exc:
                    print(
                        f"[quality-builder] skip ranking session {session.session_id}: {exc}",
                        flush=True,
                    )
                    continue
                if not isinstance(ranking, list):
                    raise ValueError(
                        f"Ranking fetch returned non-list for {session.session_id}"
                    )
                _atomic_write_json(ranking, ranking_path, skip_if_exists=True)
                writes += 1
                team_ids = _ranking_team_ids(ranking, ranking_path)
            else:
                team_ids = session.expected_team_ids
            missing_team_ids = []
            for team_id in team_ids:
                score_path = (
                    source_dir
                    / "results"
                    / "teams"
                    / team_id
                    / "session"
                    / session.session_id
                    / "scores.json"
                )
                if score_path.is_file():
                    continue
                missing_team_ids.append(team_id)

            def fetch_team_scores(team_id: str) -> int:
                score_path = (
                    source_dir
                    / "results"
                    / "teams"
                    / team_id
                    / "session"
                    / session.session_id
                    / "scores.json"
                )
                try:
                    scores = fetch(
                        ffbridge.get_team_session_scores,
                        int(team_id),
                        int(session.session_id),
                        timeout=timeout,
                        rate_limit_delay=delay,
                    )
                except requests.HTTPError as exc:
                    if getattr(exc.response, "status_code", None) == 404:
                        return 0
                    raise
                except requests.RequestException as exc:
                    print(
                        f"[quality-builder] skip team {team_id} session {session.session_id}: {exc}",
                        flush=True,
                    )
                    return 0
                if not isinstance(scores, list):
                    raise ValueError(
                        f"Scores fetch returned non-list for session={session.session_id}, "
                        f"team={team_id}"
                    )
                _atomic_write_json(scores, score_path, skip_if_exists=True)
                return 1

            if missing_team_ids:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    writes += sum(executor.map(fetch_team_scores, missing_team_ids))
    return writes


def _require_columns(frame: pl.DataFrame, columns: Iterable[str], context: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{context} lacks required columns: {missing}")


def _clean_id_expr(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.String, strict=False).str.strip_chars()
    without_decimal = value.str.replace(r"\.0$", "")
    without_zeroes = without_decimal.str.strip_chars_start("0")
    normalized = (
        pl.when(without_decimal.str.contains(r"^\d+$") & (without_zeroes == ""))
        .then(pl.lit("0"))
        .otherwise(without_zeroes)
    )
    return (
        pl.when(value.is_null() | value.is_in(["", "None", "null", "NaN"]))
        .then(None)
        .otherwise(normalized)
    )


def _pair_expr(column_a: str, column_b: str) -> pl.Expr:
    first = _clean_id_expr(column_a)
    second = _clean_id_expr(column_b)
    return (
        pl.when(first.is_null() | second.is_null())
        .then(None)
        .otherwise(
            pl.when(first <= second)
            .then(pl.concat_str([first, second], separator="_"))
            .otherwise(pl.concat_str([second, first], separator="_"))
        )
    )


def validate_unique_board_plays(frame: pl.DataFrame) -> None:
    """Reject repeated table-board plays; IDs and all four seats define a play."""
    key = ["session_id", "board_id", *(f"Player_ID_{seat}" for seat in SEATS)]
    _require_columns(frame, key, "Board-quality frame")
    duplicates = (
        frame.group_by(key)
        .len()
        .filter(pl.col("len") > 1)
        .sort("len", descending=True)
    )
    if duplicates.height:
        sample = duplicates.head(3).to_dicts()
        raise ValueError(
            f"Duplicate board-play rows for key {key}; "
            f"{duplicates.height} duplicate key(s), sample={sample}"
        )


def deduplicate_board_plays(frame: pl.DataFrame) -> pl.DataFrame:
    """Collapse repeated endpoint copies, rejecting conflicting quality values."""
    key = ["session_id", "board_id", *(f"Player_ID_{seat}" for seat in SEATS)]
    _require_columns(frame, [*key, *QUALITY_COLUMNS], "Board-quality frame")
    duplicate_keys = frame.group_by(key).len().filter(pl.col("len") > 1)
    if duplicate_keys.is_empty():
        return frame

    conflicts = (
        frame.join(duplicate_keys.select(key), on=key, how="inner")
        .group_by(key)
        .agg(
            *[
                pl.col(column).drop_nulls().n_unique().alias(column)
                for column in QUALITY_COLUMNS
            ]
        )
        .filter(
            pl.any_horizontal(
                [pl.col(column) > 1 for column in QUALITY_COLUMNS]
            )
        )
    )
    if conflicts.height:
        raise NoQualityRowsError(
            "Conflicting duplicate board-play quality values; "
            f"{conflicts.height} key(s), sample={conflicts.head(3).to_dicts()}"
        )
    return frame.unique(subset=key, keep="first", maintain_order=True)


def _dynamic_dd_score_expr(frame: pl.DataFrame) -> pl.Expr:
    expressions: list[pl.Expr] = []
    for level in range(1, 8):
        for suit in "SHDCN":
            for direction in SEATS:
                columns = (
                    f"DDScore_{level}{suit}_{direction}",
                    f"DD_Score_{level}{suit}_{direction}",
                )
                column = next((name for name in columns if name in frame.columns), None)
                if column is not None:
                    expressions.append(
                        pl.when(
                            (pl.col("BidLvl").cast(pl.String) == str(level))
                            & (pl.col("BidSuit") == suit)
                            & (pl.col("Declarer_Direction") == direction)
                        ).then(pl.col(column).cast(pl.Int32, strict=False))
                    )
    if not expressions:
        raise ValueError("No DDScore_{level}{suit}_{direction} columns are available")
    return pl.coalesce(expressions)


def _extract_par_strains(value: Any) -> list[str]:
    """Return canonical strains from training strings or augmented structs."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return _extract_par_strains(json.loads(text))
            except json.JSONDecodeError:
                pass
        values: list[Any] = [part for part in text.split(",") if part.strip()]
    elif isinstance(value, Mapping):
        values = [value]
    elif isinstance(value, pl.Series):
        values = value.to_list()
    elif isinstance(value, Sequence):
        values = list(value)
    else:
        values = [value]

    strains: set[str] = set()
    for item in values:
        if isinstance(item, Mapping):
            strain = str(item.get("Strain") or item.get("strain") or "").upper()
            if strain in {"C", "D", "H", "S", "N"}:
                strains.add(strain)
            continue
        contract = str(item).strip().upper()
        for character in contract:
            if character.isdigit() or character.isspace():
                continue
            if character in {"C", "D", "H", "S", "N"}:
                strains.add(character)
            break
    return sorted(strains)


def _par_strains_expr(frame: pl.DataFrame) -> pl.Expr:
    column = next(
        (name for name in ("ParContracts", "ParContract") if name in frame.columns),
        None,
    )
    if column is None:
        raise ValueError("ParContracts or ParContract is required for Par Suit")
    return pl.col(column).map_elements(
        _extract_par_strains,
        return_dtype=pl.List(pl.String),
    )


def _par_suit_hit(value: Mapping[str, Any]) -> bool:
    suit = str(value.get("BidSuit") or "").upper()
    return suit in (value.get("_Par_Strains") or [])


def _directional_par_contract_score(
    dd_column: str,
    par_column: str,
) -> pl.Expr:
    dd_score = pl.col(dd_column).cast(pl.Int32, strict=False)
    par_score = pl.col(par_column).cast(pl.Int32, strict=False)
    return (
        pl.when(dd_score.is_null() | par_score.is_null())
        .then(None)
        .when(dd_score >= par_score)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(-1, dtype=pl.Int8))
    )


def normalize_quality_frame(
    frame: pl.DataFrame,
    *,
    session_dates: pl.DataFrame | None = None,
    reject_duplicates: bool = True,
) -> pl.DataFrame:
    """Normalize an augmented FFBridge frame to the slim quality schema."""
    renames = {}
    if "DDTricks" in frame.columns and "DD_Tricks" not in frame.columns:
        renames["DDTricks"] = "DD_Tricks"
    if "DDTricks_Diff" in frame.columns and "DD_Tricks_Diff" not in frame.columns:
        renames["DDTricks_Diff"] = "DD_Tricks_Diff"
    if "Par_NS" in frame.columns and "ParScore_NS" not in frame.columns:
        renames["Par_NS"] = "ParScore_NS"
    if "Par_EW" in frame.columns and "ParScore_EW" not in frame.columns:
        renames["Par_EW"] = "ParScore_EW"
    if (
        "Declarer_Pair_Direction" in frame.columns
        and "Pair_Declarer_Direction" not in frame.columns
    ):
        renames["Declarer_Pair_Direction"] = "Pair_Declarer_Direction"
    out = frame.rename(renames)
    _require_columns(
        out,
        [
            "session_id",
            "board_id",
            "Board",
            "ParScore_NS",
            "ParScore_EW",
            "Pair_Declarer_Direction",
            "Declarer_Direction",
            "BidLvl",
            "BidSuit",
            "DD_Tricks_Diff",
            *(f"Player_ID_{seat}" for seat in SEATS),
        ],
        "Augmented FFBridge frame",
    )
    out = out.with_columns(
        *[
            _clean_id_expr(f"Player_ID_{seat}").alias(f"Player_ID_{seat}")
            for seat in SEATS
        ],
        pl.col("session_id").cast(pl.String).alias("session_id"),
        pl.col("board_id").cast(pl.String).alias("board_id"),
        pl.col("Board").cast(pl.Int32, strict=False),
        pl.col("DD_Tricks_Diff").cast(pl.Int8, strict=False),
        pl.when(pl.col("Pair_Declarer_Direction") == "NS")
        .then(pl.col("ParScore_NS"))
        .when(pl.col("Pair_Declarer_Direction") == "EW")
        .then(pl.col("ParScore_EW"))
        .otherwise(None)
        .cast(pl.Int32, strict=False)
        .alias("Par_Declarer"),
        _dynamic_dd_score_expr(out).alias("_DD_Score_Declarer"),
        _par_strains_expr(out).alias("_Par_Strains"),
    ).with_columns(
        pl.when(pl.col("Pair_Declarer_Direction") == "NS")
        .then(pl.col("_DD_Score_Declarer"))
        .when(pl.col("Pair_Declarer_Direction") == "EW")
        .then(-pl.col("_DD_Score_Declarer"))
        .otherwise(None)
        .cast(pl.Int32, strict=False)
        .alias("_DD_Score_NS"),
        pl.struct(["BidSuit", "_Par_Strains"]).map_elements(
            _par_suit_hit,
            return_dtype=pl.Boolean,
        ).alias("Is_Par_Suit"),
    ).with_columns(
        (-pl.col("_DD_Score_NS")).cast(pl.Int32).alias("_DD_Score_EW"),
    ).with_columns(
        _directional_par_contract_score(
            "_DD_Score_NS", "ParScore_NS"
        ).alias("Par_Contract_Score_NS"),
        _directional_par_contract_score(
            "_DD_Score_EW", "ParScore_EW"
        ).alias("Par_Contract_Score_EW"),
        (
            pl.col("Par_Declarer").is_not_null()
            & (pl.col("Par_Declarer") < 0)
        ).alias("Sacrifice_Opportunity"),
        (
            (pl.col("Par_Declarer") == pl.col("_DD_Score_Declarer"))
            & (pl.col("Par_Declarer") < 0)
        ).alias("Is_Sacrifice"),
        _pair_expr("Player_ID_N", "Player_ID_S").alias("Pair_ID_NS"),
        _pair_expr("Player_ID_E", "Player_ID_W").alias("Pair_ID_EW"),
    )
    if session_dates is not None:
        _require_columns(session_dates, ["session_id", "Date"], "Session dates")
        dates = session_dates.select(
            pl.col("session_id").cast(pl.String),
            pl.col("Date").cast(pl.Date),
        ).unique("session_id")
        if "Date" in out.columns:
            out = out.drop("Date")
        out = out.join(dates, on="session_id", how="left", validate="m:1")
    elif "Date" in out.columns:
        out = out.with_columns(pl.col("Date").cast(pl.Date, strict=False))
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Date).alias("Date"))

    optional = ("group_id", "team_id")
    for column in optional:
        if column not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.String).alias(column))
        else:
            out = out.with_columns(pl.col(column).cast(pl.String, strict=False))
    if "Lead" in out.columns:
        # A session that records leads must have been lead-scored.
        _require_columns(
            out, ["DD_Lead_Cost", "Lead_Is_DD_Best"], "Augmented FFBridge frame with Lead"
        )
    out = out.with_columns(
        (
            pl.col(column).cast(dtype)
            if column in out.columns
            else pl.lit(None, dtype=dtype)
        ).alias(column)
        for column, dtype in LEAD_QUALITY_DTYPES.items()
    )
    selected = out.select(*QUALITY_BOARD_COLUMNS)
    identity_columns = [f"Player_ID_{seat}" for seat in SEATS]
    selected = selected.filter(
        pl.any_horizontal(
            [pl.col(column).is_not_null() for column in identity_columns]
        )
    )
    if selected.is_empty():
        raise NoQualityRowsError(
            "Session has no board rows with a mapped player identity"
        )
    if selected["Date"].null_count():
        missing_sessions = selected.filter(pl.col("Date").is_null())[
            "session_id"
        ].unique().head(10).to_list()
        raise ValueError(f"Missing metadata dates for sessions: {missing_sessions}")
    if reject_duplicates:
        selected = deduplicate_board_plays(selected)
        validate_unique_board_plays(selected)
    return selected.sort(["Date", "session_id", "Board", "board_id"])


def session_dates_frame(
    metadata: Mapping[str, tuple[date, pathlib.Path, dict[str, Any]]],
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session_id": list(metadata),
            "Date": [metadata[session_id][0] for session_id in metadata],
        },
        schema={"session_id": pl.String, "Date": pl.Date},
    )


def normalize_training_parquet(
    training_parquet: pathlib.Path,
    session_dates: pl.DataFrame,
    identity_map: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    scan = pl.scan_parquet(training_parquet)
    schema = scan.collect_schema()
    essential = {
        "session_id",
        "board_id",
        "Board",
        "group_id",
        "team_id",
        "Date",
        "ParScore_NS",
        "ParScore_EW",
        "Pair_Declarer_Direction",
        "Declarer_Direction",
        "BidLvl",
        "BidSuit",
        "ParContract",
        "ParContracts",
        "DDTricks",
        "DDTricks_Diff",
        "DD_Tricks",
        "DD_Tricks_Diff",
        *LEAD_QUALITY_DTYPES,
        *(f"Player_ID_{seat}" for seat in SEATS),
    }
    selected = [
        column
        for column in schema
        if column in essential
        or column.startswith("DDScore_")
        or column.startswith("DD_Score_")
    ]
    included_sessions = session_dates["session_id"].cast(pl.String).to_list()
    normalized = normalize_quality_frame(
        scan.filter(pl.col("session_id").cast(pl.String).is_in(included_sessions))
        .select(selected)
        .collect(),
        session_dates=session_dates,
    )
    return apply_identity_map(normalized, identity_map or {})


def default_identity_cache_path(source_dir: pathlib.Path | None = None) -> pathlib.Path:
    return pathlib.Path(source_dir or DEFAULT_SOURCE_DIR).parent / IDENTITY_CACHE_FILENAME


def load_identity_map(
    report: AuditReport,
    cache_path: pathlib.Path | None = None,
) -> dict[str, str]:
    """Load Lancelot-to-Elo aliases from every cached ranking in the audit.

    The merge keeps the one non-self alias per ID whatever the order, so
    ``cache_path`` stores the merged map plus the sessions it covers and
    only rankings of sessions added since are read.
    """
    source_dir = pathlib.Path(report.source_dir)
    wanted = {session.session_id for session in report.sessions if session.ranking_present}
    aliases: dict[str, str] = {}
    covered: set[str] = set()
    if cache_path is not None and cache_path.is_file():
        cached = _read_json(cache_path)
        cached_sessions = {str(session_id) for session_id in cached["sessions"]}
        if cached_sessions <= wanted:
            aliases = {str(key): str(value) for key, value in cached["aliases"].items()}
            covered = cached_sessions
    for session in report.sessions:
        if not session.ranking_present or session.session_id in covered:
            continue
        ranking_path = (
            source_dir
            / "results"
            / "sessions"
            / session.session_id
            / "ranking.json"
        )
        ranking = _read_json(ranking_path)
        if not isinstance(ranking, list):
            raise ValueError(f"Ranking must be a list: {ranking_path}")
        for lancelot_id, stable_id in ranking_identity_map(ranking).items():
            previous = aliases.get(lancelot_id)
            if previous is not None and previous != stable_id:
                if previous == lancelot_id:
                    aliases[lancelot_id] = stable_id
                    continue
                if stable_id == lancelot_id:
                    continue
                raise ValueError(
                    f"Lancelot ID {lancelot_id} maps to both {previous} and "
                    f"{stable_id}"
                )
            aliases[lancelot_id] = stable_id
    if cache_path is not None and covered != wanted:
        _atomic_write_json({"sessions": sorted(wanted), "aliases": aliases}, cache_path)
    return aliases


def apply_identity_map(
    board_quality: pl.DataFrame,
    identity_map: Mapping[str, str],
) -> pl.DataFrame:
    """Convert historical Lancelot seat IDs to current Elo stable IDs."""
    if not identity_map:
        return board_quality
    remapped = board_quality.with_columns(
        *[
            pl.col(f"Player_ID_{seat}")
            .replace_strict(identity_map, default=pl.col(f"Player_ID_{seat}"))
            .alias(f"Player_ID_{seat}")
            for seat in SEATS
        ]
    )
    return remapped.with_columns(
        _pair_expr("Player_ID_N", "Player_ID_S").alias("Pair_ID_NS"),
        _pair_expr("Player_ID_E", "Player_ID_W").alias("Pair_ID_EW"),
    )


@functools.cache
def _deal_check_module() -> Any:
    """postmortem-ffbridge's ffbridge_deal_check (a sibling of this repo in src)."""
    module_dir = pathlib.Path(__file__).resolve().parent.parent / "postmortem-ffbridge"
    if not (module_dir / "ffbridge_deal_check.py").is_file():
        raise FileNotFoundError(f"ffbridge_deal_check.py not found in {module_dir}")
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    import ffbridge_deal_check

    if ffbridge_deal_check.DEAL_MISMATCH_COLUMN != DEAL_MISMATCH_COLUMN:
        raise ValueError(
            f"ffbridge_deal_check names its flag {ffbridge_deal_check.DEAL_MISMATCH_COLUMN!r}, "
            f"expected {DEAL_MISMATCH_COLUMN!r}"
        )
    return ffbridge_deal_check


def add_session_deal_mismatch(board_quality: pl.DataFrame) -> pl.DataFrame:
    """``board_quality`` with Deal_Mismatch (replaced if present), computed per session.

    Uses ffbridge_deal_check.add_deal_mismatch, whose clubs are the connected
    pairs of one session's lineup graph. The quality frame keeps only
    DD_Tricks_Diff (Tricks - DD_Tricks, from the declarer's side), which is
    all the check reads, so it is passed as Tricks against a DD_Tricks of 0.
    No Section_Name: a pair plays in one section, so the graph keeps sections apart.
    """
    _require_columns(
        board_quality,
        ["session_id", "Board", "DD_Tricks_Diff", *(f"Player_ID_{seat}" for seat in SEATS)],
        "Board quality frame",
    )
    deal_check = _deal_check_module()
    if board_quality.is_empty():
        return board_quality.with_columns(pl.lit(False).alias(DEAL_MISMATCH_COLUMN))
    check_input = board_quality.select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"),
        pl.col("session_id").cast(pl.String),
        "Board",
        pl.col("DD_Tricks_Diff").alias("Tricks"),
        pl.lit(0, dtype=pl.Int8).alias("DD_Tricks"),
        *(f"Player_ID_{seat}" for seat in SEATS),
    )
    flagged = (
        pl.concat(
            [
                deal_check.add_deal_mismatch(session).select("_row", DEAL_MISMATCH_COLUMN)
                for session in check_input.partition_by("session_id")
            ],
            how="vertical",
        )
        .sort("_row")
        .get_column(DEAL_MISMATCH_COLUMN)
    )
    if flagged.len() != board_quality.height:
        raise ValueError("Deal check lost rows")
    return board_quality.with_columns(flagged)


def _without_deal_mismatch(board_quality: pl.DataFrame) -> pl.DataFrame:
    """Rows whose club played the official deal; fails if the flag was never computed."""
    _require_columns(board_quality, [DEAL_MISMATCH_COLUMN], "Board quality frame")
    if board_quality[DEAL_MISMATCH_COLUMN].null_count():
        raise ValueError(f"{DEAL_MISMATCH_COLUMN} has nulls")
    return board_quality.filter(~pl.col(DEAL_MISMATCH_COLUMN))


def _rank_desc(column: str, alias: str) -> pl.Expr:
    return pl.col(column).rank(method="min", descending=True).cast(pl.Int32).alias(alias)


# Against the field (Brill Elo parity, 2026-12-17): each table's figure minus the mean of the other tables on the
# same board of the session, from FIELD_MIN_TABLES tables; an entity's figure from FIELD_MIN_BOARDS boards.
FIELD_MIN_TABLES = 3
FIELD_MIN_BOARDS = 30


def attach_dd_scores(board_quality: pl.DataFrame, club_results_path: pathlib.Path | None) -> pl.DataFrame:
    """Add DD_SCORE_COLUMN from the club board-results file (read only), keyed on session, board and the N and E
    player ids; rows it lacks stay null. Without the file the column is all null."""
    out = board_quality.drop(DD_SCORE_COLUMN, strict=False)
    if club_results_path is None or not pathlib.Path(club_results_path).is_file():
        return out.with_columns(pl.lit(None, dtype=pl.Int32).alias(DD_SCORE_COLUMN))
    declarer = pl.col("Declarer_Direction")
    scores = (
        pl.scan_parquet(club_results_path)
        .select(
            pl.col("session_id").cast(pl.String),
            pl.col("Board").cast(pl.Int32),
            pl.col("Player_ID_N").cast(pl.String),
            pl.col("Player_ID_E").cast(pl.String),
            pl.when(declarer == "-").then(0)
            .when(declarer.is_in(["N", "S"])).then(pl.col("DD_Score_Declarer"))
            .when(declarer.is_in(["E", "W"])).then(-pl.col("DD_Score_Declarer"))
            .otherwise(None).cast(pl.Int32).alias(DD_SCORE_COLUMN),
        )
        .unique(["session_id", "Board", "Player_ID_N", "Player_ID_E"], keep="none")
        .collect()
    )
    return out.join(scores, on=["session_id", "Board", "Player_ID_N", "Player_ID_E"], how="left", validate="m:1")


def _with_field_residuals(board_quality: pl.DataFrame) -> pl.DataFrame:
    """Add _decl_field_res (DD_Tricks_Diff minus the other tables' declarers on the board) and _lead_field_res
    (DD_Lead_Cost minus the other tables' leads)."""
    by = ["session_id", "Board"]

    def residual(column: str) -> pl.Expr:
        x = pl.col(column).cast(pl.Float64)
        n = x.count().over(by)
        return pl.when(x.is_not_null() & (n >= FIELD_MIN_TABLES)).then(x - (x.sum().over(by) - x) / (n - 1))

    out = board_quality.with_columns(residual("DD_Tricks_Diff").alias("_decl_field_res"),
                                     residual("DD_Lead_Cost").alias("_lead_field_res"))
    if DD_SCORE_COLUMN not in out.columns:
        return out.with_columns(pl.lit(None, dtype=pl.Float64).alias("_bid_ns"))
    # Matchpoint fraction of the NS double-dummy score against the other tables on the board (ties half).
    dd = pl.col(DD_SCORE_COLUMN).cast(pl.Float64)
    n = dd.count().over(by)
    below = (dd.rank("min").over(by) - 1)
    ties = dd.count().over([*by, DD_SCORE_COLUMN]) - 1
    return out.with_columns(
        pl.when(dd.is_not_null() & (n >= FIELD_MIN_TABLES)).then((below + ties / 2) / (n - 1)).alias("_bid_ns"))


def _field_aggs(columns: Sequence[str]) -> list[pl.Expr]:
    """Field aggregates for the residual columns the appearances carry (callers without them get none)."""
    out = []
    for raw, name in (("_decl_res", "decl_vs_field"), ("_def_res", "def_vs_field"), ("_lead_res", "lead_vs_field"),
                      ("_bid_res", "bid_dd_pct")):
        if raw not in columns:
            continue
        x = pl.col(raw).cast(pl.Float64)
        n = x.count()
        out.append(pl.when(n >= FIELD_MIN_BOARDS).then(x.mean()).alias(name))
        out.append(pl.when(n >= FIELD_MIN_BOARDS).then(1.96 * x.std() / n.sqrt()).alias(f"{name}_hw"))
    return out


def _quality_aggregates(frame: pl.DataFrame | pl.LazyFrame, id_column: str) -> pl.DataFrame:
    frame = frame.lazy()
    return (
        frame.group_by(id_column)
        .agg(
            *_field_aggs(frame.collect_schema().names()),
            pl.len().cast(pl.UInt32).alias("Board_Rows"),
            pl.col("session_id").n_unique().cast(pl.UInt32).alias("Sessions"),
            pl.col("_par_suit_hit").cast(pl.Float64).mean().alias("par_suit_rate"),
            pl.col("_par_contract_score").cast(pl.Float64).mean().alias(
                "par_contract_rate"
            ),
            pl.col("_sacrifice_hit").cast(pl.Float64).mean().alias(
                "sacrifice_rate"
            ),
            pl.col("_dd_tricks_diff").cast(pl.Float64).mean().alias(
                "dd_tricks_diff_avg"
            ),
            pl.col("_dd_tricks_diff")
            .is_not_null()
            .sum()
            .cast(pl.UInt32)
            .alias("dd_tricks_declared"),
            pl.col("_lead_cost").cast(pl.Float64).mean().alias("lead_cost_avg"),
            pl.col("_lead_best").cast(pl.Float64).mean().alias("lead_best_rate"),
            pl.col("_lead_cost").is_not_null().sum().cast(pl.UInt32).alias(
                "leads_scored"
            ),
            pl.col("_sd_lead_cost").cast(pl.Float64).mean().alias(
                "sd_lead_cost_avg"
            ),
        )
        .with_columns(
            _rank_desc("par_suit_rate", "Par_Suit_Rank"),
            _rank_desc("par_contract_rate", "Par_Contract_Rank"),
            _rank_desc("sacrifice_rate", "Sacrifice_Rank"),
            _rank_desc("dd_tricks_diff_avg", "DD_Tricks_Diff_Rank"),
        )
        .sort(id_column)
        .collect(engine="streaming")
    )


def _board_rows_to_aggregate(board_quality: pl.DataFrame, other_ids: Sequence[str]) -> pl.LazyFrame:
    """The boards without their labels and ``other_ids``, with the figures against the field.

    One board gives four rows for players and two for pairs, 30 million for all sessions. As a lazy frame they are
    made and counted block by block; built whole they took 7 GB for some seconds.
    """
    unused = ["board_id", "group_id", "team_id", "Date", *other_ids]
    return _with_field_residuals(_without_deal_mismatch(board_quality.drop(unused, strict=False))).lazy()


def _lead_exprs(on_lead: pl.Expr) -> list[pl.Expr]:
    """Opening-lead scores for appearances where ``on_lead`` holds."""
    return [
        pl.when(on_lead).then(pl.col(source)).otherwise(None).alias(alias)
        for source, alias in (
            ("DD_Lead_Cost", "_lead_cost"),
            ("Lead_Is_DD_Best", "_lead_best"),
            ("SD_Lead_Cost", "_sd_lead_cost"),
        )
    ]


def build_player_sidecar(board_quality: pl.DataFrame) -> pl.DataFrame:
    """Per-player quality metrics; Deal_Mismatch rows count for nothing."""
    board_rows = _board_rows_to_aggregate(board_quality, ["Pair_ID_NS", "Pair_ID_EW"])
    appearances = pl.concat(
        [
            board_rows.select(
                pl.col(f"Player_ID_{seat}").alias("player_id"),
                "session_id",
                pl.when(pl.col("Pair_Declarer_Direction") == ("NS" if seat in "NS" else "EW"))
                .then(pl.col("Is_Par_Suit"))
                .otherwise(None)
                .alias("_par_suit_hit"),
                pl.col(
                    "Par_Contract_Score_NS" if seat in "NS" else "Par_Contract_Score_EW"
                ).alias("_par_contract_score"),
                pl.when(
                    (pl.col("Pair_Declarer_Direction") == ("NS" if seat in "NS" else "EW"))
                    & pl.col("Sacrifice_Opportunity")
                )
                .then(pl.col("Is_Sacrifice"))
                .otherwise(None)
                .alias("_sacrifice_hit"),
                pl.when(pl.col("Declarer_Direction") == seat)
                .then(pl.col("DD_Tricks_Diff"))
                .otherwise(None)
                .alias("_dd_tricks_diff"),
                *_lead_exprs(
                    pl.col("Declarer_Direction") == LEAD_DECLARER_FOR_SEAT[seat]
                ),
                pl.when(pl.col("Declarer_Direction") == seat).then(pl.col("_decl_field_res")).alias("_decl_res"),
                pl.when(pl.col("Pair_Declarer_Direction") == ("EW" if seat in "NS" else "NS"))
                .then(-pl.col("_decl_field_res")).alias("_def_res"),
                pl.when(pl.col("Declarer_Direction") == LEAD_DECLARER_FOR_SEAT[seat])
                .then(pl.col("_lead_field_res")).alias("_lead_res"),
                (pl.col("_bid_ns") if seat in "NS" else 1.0 - pl.col("_bid_ns")).alias("_bid_res"),
            )
            for seat in SEATS
        ],
        how="vertical",
    ).filter(pl.col("player_id").is_not_null())
    return _quality_aggregates(appearances, "player_id")


def build_pair_sidecar(board_quality: pl.DataFrame) -> pl.DataFrame:
    """Per-pair quality metrics; Deal_Mismatch rows count for nothing."""
    board_rows = _board_rows_to_aggregate(board_quality, [f"Player_ID_{seat}" for seat in SEATS])
    appearances = pl.concat(
        [
            board_rows.select(
                pl.col(pair_column).alias("pair_id"),
                "session_id",
                pl.when(pl.col("Pair_Declarer_Direction") == side)
                .then(pl.col("Is_Par_Suit"))
                .otherwise(None)
                .alias("_par_suit_hit"),
                pl.col(f"Par_Contract_Score_{side}").alias(
                    "_par_contract_score"
                ),
                pl.when(
                    (pl.col("Pair_Declarer_Direction") == side)
                    & pl.col("Sacrifice_Opportunity")
                )
                .then(pl.col("Is_Sacrifice"))
                .otherwise(None)
                .alias("_sacrifice_hit"),
                pl.when(pl.col("Pair_Declarer_Direction") == side)
                .then(pl.col("DD_Tricks_Diff"))
                .otherwise(None)
                .alias("_dd_tricks_diff"),
                *_lead_exprs(
                    pl.col("Pair_Declarer_Direction") == ("EW" if side == "NS" else "NS")
                ),
                pl.when(pl.col("Pair_Declarer_Direction") == side).then(pl.col("_decl_field_res")).alias("_decl_res"),
                pl.when(pl.col("Pair_Declarer_Direction") == ("EW" if side == "NS" else "NS"))
                .then(-pl.col("_decl_field_res")).alias("_def_res"),
                pl.when(pl.col("Pair_Declarer_Direction") == ("EW" if side == "NS" else "NS"))
                .then(pl.col("_lead_field_res")).alias("_lead_res"),
                (pl.col("_bid_ns") if side == "NS" else 1.0 - pl.col("_bid_ns")).alias("_bid_res"),
            )
            for pair_column, side in (("Pair_ID_NS", "NS"), ("Pair_ID_EW", "EW"))
        ],
        how="vertical",
    ).filter(pl.col("pair_id").is_not_null())
    return _quality_aggregates(appearances, "pair_id")


def ranking_identity_map(ranking: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map Lancelot person IDs to the migration IDs used by current Elo."""
    mapping: dict[str, str] = {}
    for row in ranking:
        team = row.get("team")
        if not isinstance(team, Mapping):
            continue
        for player_key in ("player1", "player2", "player3", "player4"):
            player = team.get(player_key)
            if not isinstance(player, Mapping):
                continue
            lancelot_id = _clean_identifier(player.get("id"))
            if lancelot_id is None:
                continue
            migration_id = _clean_identifier(player.get("migrationId"))
            stable_id = migration_id or lancelot_id
            previous = mapping.get(lancelot_id)
            if previous is not None and previous != stable_id:
                if previous == lancelot_id:
                    mapping[lancelot_id] = stable_id
                    continue
                if stable_id == lancelot_id:
                    continue
                raise ValueError(
                    f"Lancelot ID {lancelot_id} maps to both {previous} and {stable_id}"
                )
            mapping[lancelot_id] = stable_id
    return mapping


def _historical_player_id(
    player: Mapping[str, Any] | None,
    identity_map: Mapping[str, str],
) -> str | None:
    if not isinstance(player, Mapping):
        return None
    migration_id = _clean_identifier(player.get("migrationId"))
    if migration_id is not None:
        return migration_id
    lancelot_id = _clean_identifier(player.get("id"))
    return identity_map.get(lancelot_id, lancelot_id) if lancelot_id is not None else None


def _quality_safe_frequencies(value: Any) -> list[dict[str, Any]]:
    """Remove ambiguous dual score strings while preserving notes/counts."""
    if not isinstance(value, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        row = dict(item)
        ns_score = str(row.get("nsScore") or "").strip()
        ew_score = str(row.get("ewScore") or "").strip()
        if ns_score and ew_score:
            row["nsScore"] = ""
            row["ewScore"] = ""
        cleaned.append(row)
    return cleaned


# Score-row fields that name the listing rather than the play; two rows equal
# in every other field are copies of one play.
_PLAY_COPY_ID_FIELDS = frozenset(
    {
        "play_id",
        "team_id",
        "lineup_segment_game_homeTeam_id",
        "lineup_segment_game_awayTeam_id",
    }
)


def flatten_team_scores(
    session_id: str,
    scores: Sequence[Mapping[str, Any]],
    identity_map: Mapping[str, str],
) -> tuple[pl.DataFrame, int]:
    """Flatten score JSON using only JSON primitives and Polars construction."""
    rows: list[dict[str, Any]] = []
    unmapped = 0
    seen_play_ids: dict[str, dict[str, Any]] = {}
    seen_play_contents: set[str] = set()
    copies = 0
    no_board_numbers: list[Any] = []
    seat_person = _import_ffbridge_lib().lancelot_seat_person
    for score in scores:
        board = score.get("board")
        lineup = score.get("lineup")
        if board is None and isinstance(lineup, Mapping):
            # FFBridge sends "board": null (no deal, board id or frequencies)
            # for boards it has no deal for, at every table: session 271197
            # boards 29-30, 288686 boards 26-36, 304773 boards 28-33. These
            # plays cannot be checked against a deal (prepare_raw_session
            # drops deal-less rows anyway), so skip them and keep the session.
            no_board_numbers.append(score.get("boardNumber"))
            continue
        if not isinstance(board, Mapping) or not isinstance(lineup, Mapping):
            raise ValueError(f"Malformed score row in session {session_id}")
        play_id = _clean_identifier(score.get("id"))
        board_id = _clean_identifier(board.get("id"))
        if play_id is None or board_id is None:
            raise ValueError(f"Score row lacks id/board.id in session {session_id}")
        players = {
            seat: _historical_player_id(
                lineup.get(
                    {"N": "northPlayer", "E": "eastPlayer", "S": "southPlayer", "W": "westPlayer"}[
                        seat
                    ]
                ),
                identity_map,
            )
            for seat in SEATS
        }
        row: dict[str, Any] = {
            "play_id": play_id,
            "session_id": session_id,
            "board_id": board_id,
            "Board": score.get("boardNumber") or board.get("boardNumber"),
            "Contract": score.get("contract"),
            "Declarer_Direction": str(score.get("declarer") or "").replace("O", "W") or None,
            "Result": score.get("result"),
            "PBN": board.get("deal"),
            "group_id": score.get("groupId") or board.get("groupId"),
            **{f"Player_ID_{seat}": players[seat] for seat in SEATS},
        }
        game = ((lineup.get("segment") or {}).get("game") or {})
        home_team = game.get("homeTeam") or {}
        away_team = game.get("awayTeam") or {}
        row.update(
            {
                "team_id": home_team.get("id"),
                "boardNumber": row["Board"],
                "board_frequencies": _quality_safe_frequencies(
                    board.get("frequencies")
                ),
                "board_deal": board.get("deal"),
                "contract": score.get("contract"),
                "declarer": score.get("declarer"),
                "result": score.get("result"),
                "lead": score.get("lead"),
                "nsScore": score.get("nsScore"),
                "ewScore": score.get("ewScore"),
                "nsNote": score.get("nsNote"),
                "ewNote": score.get("ewNote"),
                "lineup_segment_game_homeTeam_id": home_team.get("id"),
                "lineup_segment_game_homeTeam_section": home_team.get("section"),
                "lineup_segment_game_homeTeam_orientation": home_team.get("orientation"),
                "lineup_segment_game_homeTeam_startTableNumber": home_team.get(
                    "startTableNumber"
                ),
                "lineup_segment_game_awayTeam_id": away_team.get("id"),
                "lineup_segment_game_awayTeam_section": away_team.get("section"),
                "lineup_segment_game_awayTeam_orientation": away_team.get("orientation"),
                "lineup_segment_game_awayTeam_startTableNumber": away_team.get(
                    "startTableNumber"
                ),
            }
        )
        for seat, field in {
            "N": "northPlayer",
            "E": "eastPlayer",
            "S": "southPlayer",
            "W": "westPlayer",
        }.items():
            player = seat_person(lineup.get(field)) or {}
            prefix = f"lineup_{field}_"
            row[f"{prefix}id"] = player.get("id")
            row[f"{prefix}firstName"] = player.get("firstName")
            row[f"{prefix}lastName"] = player.get("lastName")
        contract = str(score.get("contract") or "").upper().replace("NT", "N")
        if contract[:1] in "1234567" and len(contract) >= 2:
            row["BidLvl"] = contract[0]
            row["BidSuit"] = contract[1]
            row["Pair_Declarer_Direction"] = (
                "NS" if row["Declarer_Direction"] in {"N", "S"} else "EW"
            )
        else:
            row["BidLvl"] = None
            row["BidSuit"] = None
            row["Pair_Declarer_Direction"] = None
        dds = board.get("dds")
        if isinstance(dds, Mapping):
            for key, value in dds.items():
                if key in {"ParScore_NS", "ParScore_EW"} or str(key).startswith(
                    ("DDScore_", "DD_", "DDTricks")
                ):
                    row[str(key)] = value
            for direction in SEATS:
                tricks = dds.get(direction)
                if not isinstance(tricks, Mapping):
                    continue
                for raw_suit, value in tricks.items():
                    suit = "N" if str(raw_suit).upper() == "NT" else str(raw_suit).upper()
                    if suit in "SHDCN":
                        row[f"DD_{direction}_{suit}"] = value
        prior = seen_play_ids.get(play_id)
        if prior is not None:
            if prior != row:
                raise ValueError(
                    f"Conflicting duplicate play_id {play_id} in session {session_id}"
                )
            continue
        seen_play_ids[play_id] = row
        # FFBridge sometimes lists one play under several score ids: repeated
        # in every team file (session 105247: each play 31-57 times) or under
        # a pair registered as two teams (session 282857). Such copies match
        # in everything but their own ids. A row with an unknown player cannot
        # be told apart from another table's identical result, so it is kept.
        if all(value is not None for value in players.values()):
            content = json.dumps(
                {k: v for k, v in row.items() if k not in _PLAY_COPY_ID_FIELDS},
                sort_keys=True,
                default=str,
            )
            if content in seen_play_contents:
                copies += 1
                continue
            seen_play_contents.add(content)
        rows.append(row)
        unmapped += sum(value is None for value in players.values())
    if no_board_numbers:
        boards = sorted({str(number) for number in no_board_numbers}, key=lambda b: (len(b), b))
        print(
            f"[ffbridge-quality] session {session_id}: skipped {len(no_board_numbers)} "
            f"score rows with no board from FFBridge (boards {', '.join(boards)})",
            flush=True,
        )
    if not rows:
        raise NoQualityRowsError(
            f"Raw session {session_id} score files contain no board rows"
        )
    if copies:
        print(
            f"[ffbridge-quality] session {session_id}: dropped {copies} repeated "
            f"copies of a play ({len(rows)} plays kept)",
            flush=True,
        )
    return pl.from_dicts(rows, infer_schema_length=None), unmapped


def load_raw_session(
    source_dir: pathlib.Path,
    session: SessionAudit,
) -> tuple[pl.DataFrame, int]:
    if not session.complete:
        raise FileNotFoundError(
            f"Raw session {session.session_id} is incomplete; run audit or --fetch-missing"
        )
    ranking_path = (
        pathlib.Path(source_dir)
        / "results"
        / "sessions"
        / session.session_id
        / "ranking.json"
    )
    ranking = _read_json(ranking_path)
    if not isinstance(ranking, list):
        raise ValueError(f"Ranking must be a list: {ranking_path}")
    identity_map = ranking_identity_map(ranking)
    all_scores: list[Mapping[str, Any]] = []
    for team_id in session.expected_team_ids:
        path = (
            pathlib.Path(source_dir)
            / "results"
            / "teams"
            / team_id
            / "session"
            / session.session_id
            / "scores.json"
        )
        payload = _read_json(path)
        if not isinstance(payload, list):
            raise ValueError(f"Team scores must be a list: {path}")
        all_scores.extend(payload)
    return flatten_team_scores(session.session_id, all_scores, identity_map)


EMBEDDED_DD_COLUMNS = tuple(f"DD_{seat}_{suit}" for seat in SEATS for suit in "SHDCN")
_HCP_RANKS = {"A": 4, "K": 3, "Q": 2, "J": 1}
_AUGMENT_LOCK = threading.RLock()


def _has_quality_dd_scores(frame: pl.DataFrame) -> bool:
    required = {"ParScore_NS", "ParScore_EW", "DDTricks_Diff"}
    has_dd_scores = any(
        column.startswith(("DDScore_", "DD_Score_")) for column in frame.columns
    )
    return required.issubset(frame.columns) and has_dd_scores


def _has_embedded_dd_table(frame: pl.DataFrame) -> bool:
    if any(column not in frame.columns for column in EMBEDDED_DD_COLUMNS):
        return False
    return bool(
        frame.select(
            pl.all_horizontal(
                [pl.col(column).is_not_null() for column in EMBEDDED_DD_COLUMNS]
            ).any()
        ).item()
    )


def _pbn_audit_key(pbn: str) -> int:
    return int.from_bytes(hashlib.sha1(pbn.encode("utf-8")).digest()[:8], "big")


def _select_lancelot_dd_audit_pbns(pbns: Sequence[str], rate: float) -> list[str]:
    unique = sorted({pbn for pbn in pbns if pbn})
    if rate <= 0 or not unique:
        return []
    sample_size = min(len(unique), max(1, int(round(len(unique) * rate))))
    return sorted(unique, key=_pbn_audit_key)[:sample_size]


def _ddss_columns_from_table(table: Any) -> dict[str, int]:
    rows = table.to_list(player_major=True)
    return {
        f"DD_{seat}_{strain}": int(rows[seat_index][strain_index])
        for seat_index, seat in enumerate(SEATS)
        for strain_index, strain in enumerate("SHDCN")
    }


def _unique_embedded_dd_deals(frame: pl.DataFrame) -> pl.DataFrame:
    _require_columns(frame, ["PBN", *EMBEDDED_DD_COLUMNS], "Lancelot DD audit")
    return (
        frame.select("PBN", *EMBEDDED_DD_COLUMNS)
        .filter(
            pl.col("PBN").is_not_null()
            & pl.all_horizontal(
                [pl.col(column).is_not_null() for column in EMBEDDED_DD_COLUMNS]
            )
        )
        .unique(subset=["PBN"], maintain_order=True)
    )


def _ddss_tables_for_pbns(pbns: Sequence[str]) -> list[Any]:
    _ff_lib, augment_lib = _import_mlbridge()
    from endplay.types import Deal
    from mlBridge.dds_ddss import DDSS_AVAILABLE

    if not DDSS_AVAILABLE:
        raise RuntimeError("ddss DLL is required to audit Lancelot DD tables")
    deals = [Deal(pbn) for pbn in pbns]
    with _AUGMENT_LOCK:
        return augment_lib.solve_dd_for_deals(deals)


def _lancelot_dd_sample_mismatches(
    frame: pl.DataFrame, *, rate: float
) -> tuple[int, int, list[str]]:
    """Return (unique_deals, sample_size, mismatch lines)."""
    if rate <= 0:
        return 0, 0, []
    unique = _unique_embedded_dd_deals(frame)
    sample_pbns = _select_lancelot_dd_audit_pbns(unique["PBN"].to_list(), rate)
    if not sample_pbns:
        return unique.height, 0, []
    sample = unique.filter(pl.col("PBN").is_in(sample_pbns))
    tables = _ddss_tables_for_pbns(sample["PBN"].to_list())
    mismatches: list[str] = []
    for rec, table in zip(sample.iter_rows(named=True), tables):
        expected = _ddss_columns_from_table(table)
        diffs = [
            f"{column} Lancelot={int(rec[column])} ddss={expected[column]}"
            for column in EMBEDDED_DD_COLUMNS
            if int(rec[column]) != expected[column]
        ]
        if diffs:
            mismatches.append(f"{rec['PBN']}: {', '.join(diffs)}")
    return unique.height, len(sample_pbns), mismatches


def _replace_embedded_dd_with_ddss(frame: pl.DataFrame) -> pl.DataFrame:
    """Overwrite every unique deal's Lancelot DD table with ddss."""
    pbns = _unique_embedded_dd_deals(frame)["PBN"].to_list()
    if not pbns:
        return frame
    tables = _ddss_tables_for_pbns(pbns)
    corrections = pl.DataFrame(
        [
            {"PBN": pbn, **_ddss_columns_from_table(table)}
            for pbn, table in zip(pbns, tables)
        ]
    )
    work = frame.drop([column for column in EMBEDDED_DD_COLUMNS if column in frame.columns])
    return work.join(corrections, on="PBN", how="left")


def solve_ddss_tables(pbns: Sequence[str]) -> pl.DataFrame:
    """PBN plus the ddss DD table for each deal."""
    tables = _ddss_tables_for_pbns(list(pbns))
    return pl.DataFrame(
        [{"PBN": pbn, **_ddss_columns_from_table(table)} for pbn, table in zip(pbns, tables)],
        schema={"PBN": pl.String, **{column: pl.Int64 for column in EMBEDDED_DD_COLUMNS}},
    )


def _apply_lancelot_dd_audit(
    frame: pl.DataFrame,
    *,
    rate: float = 1.0,
    solved_dd: pl.DataFrame | None = None,
    quiet: bool = False,
) -> tuple[pl.DataFrame, set[str]]:
    """Replace every unique deal's Lancelot DD table with ddss.

    ``rate <= 0`` skips the replacement (tests). Otherwise every unique PBN
    gets its ddss table; Lancelot is never the source of truth. ``solved_dd``
    holds tables already solved with ddss (PBN plus DD columns); only the
    other deals are solved here. Mismatched PBNs solved here are returned so
    the hand-records cache can rewrite DD/Par.
    """
    if rate <= 0:
        return frame, set()
    unique = _unique_embedded_dd_deals(frame)
    if unique.is_empty():
        return frame, set()
    known = (
        solved_dd.select("PBN", *EMBEDDED_DD_COLUMNS).join(
            unique.select("PBN"), on="PBN", how="semi"
        )
        if solved_dd is not None
        else pl.DataFrame(schema={"PBN": pl.String})
    )
    to_solve = unique.join(known.select("PBN"), on="PBN", how="anti")["PBN"].to_list()
    solved = solve_ddss_tables(to_solve) if to_solve else None
    corrections = pl.concat(
        [
            part.select("PBN", *[pl.col(column).cast(pl.Int64) for column in EMBEDDED_DD_COLUMNS])
            for part in (known, solved)
            if part is not None and not part.is_empty()
        ],
        how="vertical",
    ).unique(subset=["PBN"], keep="first")
    expected_by_pbn = {rec["PBN"]: rec for rec in corrections.iter_rows(named=True)}
    solved_pbns = set(to_solve)
    mismatch_pbns: set[str] = set()
    mismatch_lines: list[str] = []
    for rec in unique.iter_rows(named=True):
        expected = expected_by_pbn[rec["PBN"]]
        diffs = [
            f"{column} Lancelot={int(rec[column])} ddss={expected[column]}"
            for column in EMBEDDED_DD_COLUMNS
            if int(rec[column]) != expected[column]
        ]
        if diffs:
            if rec["PBN"] in solved_pbns:
                mismatch_pbns.add(str(rec["PBN"]))
            mismatch_lines.append(f"{rec['PBN']}: {', '.join(diffs)}")
    if not quiet:
        print(
            f"[ffbridge-quality] replaced {unique.height} Lancelot DD tables with ddss "
            f"({len(to_solve)} solved here); {len(mismatch_lines)} disagreed",
            flush=True,
        )
        if mismatch_lines:
            preview = "\n  ".join(mismatch_lines[:8])
            print(f"[ffbridge-quality] Lancelot DD mismatches:\n  {preview}", flush=True)
    work = frame.drop(
        [column for column in EMBEDDED_DD_COLUMNS if column in frame.columns]
    )
    return work.join(corrections, on="PBN", how="left"), mismatch_pbns


def _audit_lancelot_dd_sample(frame: pl.DataFrame, *, rate: float = 0.1) -> int:
    """Compare a sample of Lancelot DD tables to ddss. Raise on mismatch."""
    unique_count, sample_count, mismatches = _lancelot_dd_sample_mismatches(
        frame, rate=rate
    )
    if sample_count:
        print(
            f"[ffbridge-quality] audited {sample_count}/{unique_count} "
            f"Lancelot DD tables against ddss",
            flush=True,
        )
    if mismatches:
        raise LancelotDDMismatchError(
            f"Lancelot DD mismatch on {len(mismatches)}/{sample_count} "
            f"sampled deals:\n  " + "\n  ".join(mismatches)
        )
    return sample_count


def _needs_lancelot_convert(frame: pl.DataFrame) -> bool:
    return "board_deal" in frame.columns or "board_frequencies" in frame.columns


def _hcp_of_cards(cards: str) -> int:
    return sum(_HCP_RANKS.get(rank, 0) for rank in cards)


def _quick_tricks(cards: str) -> float:
    has_a = "A" in cards
    has_k = "K" in cards
    has_q = "Q" in cards
    if has_a and has_k:
        return 2.0
    if has_a and has_q:
        return 1.5
    if has_a:
        return 1.0
    if has_k and has_q:
        return 1.0
    if has_k:
        return 0.5
    return 0.0


def _distribution_points(length: int) -> int:
    return {0: 3, 1: 2, 2: 1}.get(length, 0)


def _hand_features_from_pbn(pbn: str) -> dict[str, Any] | None:
    body = str(pbn).split(":", 1)[-1].strip()
    hands = body.split()
    if len(hands) != 4:
        return None
    features: dict[str, Any] = {"PBN": pbn}
    hcp_ns = 0
    hcp_ew = 0
    qt_ns = 0.0
    qt_ew = 0.0
    dp_ns = 0
    dp_ew = 0
    for seat, hand in zip(SEATS, hands):
        suits = hand.split(".")
        if len(suits) != 4:
            return None
        # PBN suit order is S.H.D.C
        suit_cards = {"S": suits[0], "H": suits[1], "D": suits[2], "C": suits[3]}
        hcp = _hcp_of_cards(hand)
        qt = sum(_quick_tricks(suit_cards[suit]) for suit in "SHDC")
        dp = sum(_distribution_points(len(suit_cards[suit])) for suit in "SHDC")
        features[f"HCP_{seat}"] = hcp
        features[f"QT_{seat}"] = qt
        features[f"DP_{seat}"] = dp
        if seat == "N":
            for suit, cards in suit_cards.items():
                features[f"SL_N_{suit}"] = len(cards)
                features[f"DP_N_{suit}"] = _distribution_points(len(cards))
        if seat in {"N", "S"}:
            hcp_ns += hcp
            qt_ns += qt
            dp_ns += dp
        else:
            hcp_ew += hcp
            qt_ew += qt
            dp_ew += dp
    features["HCP_NS"] = hcp_ns
    features["HCP_EW"] = hcp_ew
    features["QT_NS"] = qt_ns
    features["QT_EW"] = qt_ew
    features["DP_NS"] = dp_ns
    features["DP_EW"] = dp_ew
    features["SL_N_ML_SJ"] = max(
        features["SL_N_S"], features["SL_N_H"], features["SL_N_D"], features["SL_N_C"]
    )
    return features


def _hand_feature_frame(pbns: Sequence[str]) -> pl.DataFrame:
    rows = []
    seen: set[str] = set()
    for pbn in pbns:
        if not pbn or pbn in seen:
            continue
        seen.add(pbn)
        features = _hand_features_from_pbn(pbn)
        if features is not None:
            rows.append(features)
    if not rows:
        return pl.DataFrame({"PBN": []})
    return pl.DataFrame(rows)


def _dd_tricks_expr() -> pl.Expr:
    expr = pl.lit(None, dtype=pl.Int32)
    for direction in SEATS:
        for suit in "SHDCN":
            expr = (
                pl.when(
                    (pl.col("Declarer_Direction") == direction)
                    & (pl.col("BidSuit") == suit)
                )
                .then(pl.col(f"DD_{direction}_{suit}").cast(pl.Int32, strict=False))
                .otherwise(expr)
            )
    return expr


def _path_attributes(path: pathlib.Path) -> int:
    try:
        return int(getattr(path.stat(), "st_file_attributes", 0))
    except OSError:
        return 0


def _native_modules_need_local_stage(path: pathlib.Path) -> bool:
    """Windows blocks unsigned extensions loaded through the OneDrive reparse point."""
    try:
        resolved = str(path.resolve()).lower()
    except OSError:
        resolved = str(path).lower()
    if "onedrive" in resolved:
        return True
    return bool(
        _path_attributes(path)
        & (
            _FILE_ATTRIBUTE_REPARSE_POINT
            | _FILE_ATTRIBUTE_RECALL_ON_OPEN
            | _FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
        )
    )


def _native_stage_site() -> pathlib.Path:
    root = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or "."
    return pathlib.Path(root) / "ffbridge-native" / "site-packages"


def _binary_stamp(paths: Sequence[pathlib.Path]) -> str:
    rows: list[str] = []
    for root in paths:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for file in files:
            if not file.is_file() or file.suffix.lower() not in {".dll", ".pyd"}:
                continue
            stat = file.stat()
            modified = getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))
            rows.append(f"{file.name}:{stat.st_size}:{modified}")
    return "\n".join(rows)


def _stage_native_distributions() -> pathlib.Path | None:
    spec = importlib.util.find_spec("pyarrow")
    if spec is None or not spec.origin:
        return None
    source_site = pathlib.Path(spec.origin).resolve().parent.parent
    package = source_site / "pyarrow"
    if not package.is_dir() or not _native_modules_need_local_stage(package):
        return None
    dest_site = _native_stage_site()
    dest_site.mkdir(parents=True, exist_ok=True)
    sources = [package]
    libs = source_site / "pyarrow.libs"
    if libs.is_dir():
        sources.append(libs)
    stamp_path = dest_site / ".pyarrow.stamp"
    stamp = _binary_stamp(sources)
    if not stamp_path.is_file() or stamp_path.read_text(encoding="utf-8") != stamp:
        print(
            "[quality-builder] staging PyArrow off OneDrive so Windows "
            f"Application Control can load it from {dest_site}",
            flush=True,
        )
        for source in sources:
            dest = dest_site / source.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(source, dest)
        copied_sizes = {
            row.rsplit(":", 2)[0] + ":" + row.rsplit(":", 2)[1]
            for row in _binary_stamp(
                [dest_site / source.name for source in sources]
            ).splitlines()
        }
        source_sizes = {
            row.rsplit(":", 2)[0] + ":" + row.rsplit(":", 2)[1]
            for row in stamp.splitlines()
        }
        if copied_sizes != source_sizes:
            raise RuntimeError(
                f"Staged PyArrow at {dest_site} does not match the installed binaries"
            )
        stamp_path.write_text(stamp, encoding="utf-8")
    staged = str(dest_site)
    if staged not in sys.path:
        sys.path.insert(0, staged)
    return dest_site


def _purge_failed_native_imports() -> None:
    prefixes = ("mlBridge", "pandas", "pyarrow")
    for name in list(sys.modules):
        if name in prefixes or name.startswith(tuple(f"{prefix}." for prefix in prefixes)):
            del sys.modules[name]


def _import_mlbridge() -> tuple[Any, Any]:
    here = pathlib.Path(__file__).resolve().parent
    mlbridge_root = next(
        (path for path in (here / "mlBridge", here.parent / "mlBridge") if path.is_dir()),
        None,
    )
    if mlbridge_root is None:
        raise FileNotFoundError("mlBridge not found at ./mlBridge or ../mlBridge")
    _stage_native_distributions()
    if str(mlbridge_root.parent) not in sys.path:
        sys.path.insert(0, str(mlbridge_root.parent))
    last_error: ImportError | None = None
    for attempt in range(_NATIVE_IMPORT_ATTEMPTS):
        try:
            from mlBridge import mlBridgeFFLib  # type: ignore
            from mlBridge import mlBridgeAugmentLib  # type: ignore

            return mlBridgeFFLib, mlBridgeAugmentLib
        except ImportError as exc:
            last_error = exc
            if "DLL load failed" not in str(exc) or attempt + 1 == _NATIVE_IMPORT_ATTEMPTS:
                raise
            _purge_failed_native_imports()
            time.sleep(2 ** attempt)
    raise last_error  # pragma: no cover


def _par_rows_from_embedded_dd(frame: pl.DataFrame, augment_lib: Any) -> pl.DataFrame:
    """Par from the Lancelot DD table. Does not re-solve the deals."""
    needed = ("PBN", "Dealer", "Vul", *EMBEDDED_DD_COLUMNS)
    _require_columns(frame, needed, "Embedded DD frame")
    unique = (
        frame.select("PBN", "Dealer", "Vul", *EMBEDDED_DD_COLUMNS)
        .filter(
            pl.col("PBN").is_not_null()
            & pl.col("Dealer").is_not_null()
            & pl.col("Vul").is_not_null()
            & pl.all_horizontal(
                [pl.col(column).is_not_null() for column in EMBEDDED_DD_COLUMNS]
            )
        )
        .unique(subset=["PBN", "Dealer", "Vul"], maintain_order=True)
    )
    if unique.is_empty():
        raise NoQualityRowsError("Embedded DD table has no complete PBN/Dealer/Vul rows")
    par_fn = augment_lib.par
    rows: list[dict[str, Any]] = []
    with _AUGMENT_LOCK:
        for rec in unique.iter_rows(named=True):
            table = augment_lib._list_to_ddtable(
                [
                    [int(rec[f"DD_{direction}_{suit}"]) for suit in "SHDCN"]
                    for direction in SEATS
                ]
            )
            parlist = par_fn(
                table,
                augment_lib.VulToEndplayVul_d[rec["Vul"]],
                augment_lib.DealerToEndPlayDealer_d[rec["Dealer"]],
            )
            contracts = [
                {
                    "Level": str(contract.level),
                    "Strain": "SHDCN"[int(contract.denom)],
                    "Doubled": contract.penalty.abbr,
                    "Pair_Direction": (
                        "NS" if contract.declarer.abbr in "NS" else "EW"
                    ),
                    "Result": contract.result,
                }
                for contract in parlist
            ]
            rows.append(
                {
                    "PBN": rec["PBN"],
                    "Dealer": rec["Dealer"],
                    "Vul": rec["Vul"],
                    "ParScore": int(parlist.score),
                    "ParContracts": contracts,
                }
            )
    return pl.DataFrame(rows)


def _with_board_dealer(frame: pl.DataFrame) -> pl.DataFrame:
    if "Dealer" in frame.columns:
        return frame
    board = pl.col("Board").cast(pl.Int64, strict=False)
    return frame.with_columns(
        pl.when(board.is_null() | (board <= 0))
        .then(pl.lit(None, dtype=pl.Utf8))
        .otherwise(board.sub(1).mod(4).replace_strict({0: "N", 1: "E", 2: "S", 3: "W"}))
        .alias("Dealer")
    )


def attach_embedded_dd_metrics(frame: pl.DataFrame) -> pl.DataFrame:
    """Derive quality/Club DD columns from an already-present DD trick table."""
    _require_columns(
        frame,
        [
            "PBN",
            "BidLvl",
            "BidSuit",
            "Declarer_Direction",
            *EMBEDDED_DD_COLUMNS,
        ],
        "Embedded DD frame",
    )
    _, augment_lib = _import_mlbridge()
    out = frame.with_columns(
        pl.col("BidLvl").cast(pl.Int32, strict=False),
        pl.col("BidSuit").cast(pl.String).str.to_uppercase(),
        pl.col("Declarer_Direction")
        .cast(pl.String)
        .str.to_uppercase()
        .replace({"O": "W"}),
    )
    out = _with_board_dealer(out)
    if "Vul" not in out.columns:
        raise ValueError("Vul is required to derive par from the embedded DD table")
    if "Result" in out.columns:
        result = pl.col("Result").cast(pl.Int32, strict=False)
    else:
        result = pl.lit(0, dtype=pl.Int32)
    out = out.with_columns(
        _dd_tricks_expr().alias("DD_Tricks"),
        (pl.col("BidLvl") + 6 + result).alias("Tricks"),
        pl.when(pl.col("Declarer_Direction").is_in(["N", "S"]))
        .then(pl.lit("NS"))
        .when(pl.col("Declarer_Direction").is_in(["E", "W"]))
        .then(pl.lit("EW"))
        .otherwise(None)
        .alias("Pair_Declarer_Direction"),
    ).with_columns(
        (pl.col("Tricks") - pl.col("DD_Tricks"))
        .cast(pl.Int8, strict=False)
        .alias("DDTricks_Diff"),
        (pl.col("Tricks") - pl.col("DD_Tricks"))
        .cast(pl.Int8, strict=False)
        .alias("DD_Tricks_Diff"),
    )
    scores_d = augment_lib.precompute_contract_score_tables()[1]
    if "Vul_NS" not in out.columns:
        out = out.with_columns(
            pl.col("Vul").is_in(["N_S", "Both"]).alias("Vul_NS"),
            pl.col("Vul").is_in(["E_W", "Both"]).alias("Vul_EW"),
        )
    out = out.with_columns(
        pl.struct(
            [
                "BidLvl",
                "BidSuit",
                "DD_Tricks",
                "Declarer_Direction",
                "Vul_NS",
                "Vul_EW",
            ]
        )
        .map_elements(
            lambda rec: scores_d.get(
                (
                    rec["BidLvl"],
                    rec["BidSuit"],
                    rec["DD_Tricks"],
                    rec["Vul_NS"]
                    if rec["Declarer_Direction"] in {"N", "S"}
                    else rec["Vul_EW"],
                )
            ),
            return_dtype=pl.Int32,
        )
        .alias("DD_Score_Declarer")
    )
    score_columns: list[pl.Expr] = []
    contracts = (
        out.select("BidLvl", "BidSuit", "Declarer_Direction")
        .drop_nulls()
        .unique()
        .iter_rows(named=True)
    )
    for rec in contracts:
        level = rec["BidLvl"]
        suit = rec["BidSuit"]
        direction = rec["Declarer_Direction"]
        if level is None or suit not in set("SHDCN") or direction not in SEATS:
            continue
        name = f"DDScore_{int(level)}{suit}_{direction}"
        if name in out.columns:
            continue
        score_columns.append(
            pl.when(
                (pl.col("BidLvl") == level)
                & (pl.col("BidSuit") == suit)
                & (pl.col("Declarer_Direction") == direction)
            )
            .then(pl.col("DD_Score_Declarer"))
            .otherwise(None)
            .alias(name)
        )
    if score_columns:
        out = out.with_columns(*score_columns)
    par_rows = _par_rows_from_embedded_dd(out, augment_lib)
    if "ParScore" in out.columns:
        out = out.drop("ParScore")
    out = out.join(par_rows, on=["PBN", "Dealer", "Vul"], how="left")
    out = out.with_columns(
        pl.col("ParScore").alias("ParScore_NS"),
        (-pl.col("ParScore")).alias("ParScore_EW"),
    )
    if "Score_NS" in out.columns and "Score_Declarer" not in out.columns:
        out = out.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("Score_NS"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(-pl.col("Score_NS"))
            .otherwise(None)
            .alias("Score_Declarer")
        )
    if "Pct_NS" in out.columns and "Declarer_Pct" not in out.columns:
        out = out.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("Pct_NS"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("Pct_EW") if "Pct_EW" in out.columns else (1 - pl.col("Pct_NS")))
            .otherwise(None)
            .alias("Declarer_Pct")
        )
    hands = _hand_feature_frame(out["PBN"].drop_nulls().unique().to_list())
    if hands.height:
        overlap = [column for column in hands.columns if column != "PBN" and column in out.columns]
        if overlap:
            out = out.drop(overlap)
        out = out.join(hands, on="PBN", how="left")
    return out


def _convert_and_reattach(prepared: pl.DataFrame) -> pl.DataFrame:
    ff_lib, _augment_lib = _import_mlbridge()
    converted = ff_lib.convert_ffdf_lancelot_to_mldf(prepared)
    if converted.height != prepared.height:
        raise ValueError(
            f"mlBridge conversion changed row count from {prepared.height} "
            f"to {converted.height}"
        )
    overlays = []
    for column in (
        "session_id",
        "group_id",
        "team_id",
        "board_id",
        "Date",
        "BidLvl",
        "BidSuit",
        "Declarer_Direction",
        "Result",
        *EMBEDDED_DD_COLUMNS,
        *(f"Player_ID_{seat}" for seat in SEATS),
    ):
        if column in prepared.columns:
            overlays.append(prepared[column].alias(column))
    if overlays:
        converted = converted.with_columns(*overlays)
    return converted


def _validate_converted_suits(frame: pl.DataFrame) -> None:
    if "BidSuit" not in frame.columns:
        return
    invalid_suits = sorted(
        set(
            frame["BidSuit"]
            .drop_nulls()
            .cast(pl.String)
            .str.to_uppercase()
            .to_list()
        )
        - {"C", "D", "H", "S", "N"}
    )
    if invalid_suits:
        raise NoQualityRowsError(
            f"Raw session has unsupported contract denominations: {invalid_suits}"
        )


_HRS_DD_COLUMNS = tuple(f"DD_{seat}_{suit}" for seat in "NESW" for suit in "CDHSN")
_HRS_PROB_COLUMNS = tuple(
    f"Probs_{pair}_{declarer}_{strain}_{taken}"
    for pair in ("NS", "EW")
    for declarer in "NESW"
    for strain in "CDHSN"
    for taken in range(14)
)
_HRS_PAR_CONTRACTS = pl.List(
    pl.Struct(
        {
            "Level": pl.String,
            "Strain": pl.String,
            "Doubled": pl.String,
            "Pair_Direction": pl.String,
            "Result": pl.Int16,
        }
    )
)


def _official_hrs_schema() -> dict[str, pl.DataType]:
    """ACBL hand-records cache: DD, Par, SD probs. No EV."""
    return {
        "PBN": pl.String,
        "Dealer": pl.String,
        "Vul": pl.String,
        **{column: pl.UInt8 for column in _HRS_DD_COLUMNS},
        "ParScore": pl.Int16,
        "ParNumber": pl.Int8,
        "ParContracts": _HRS_PAR_CONTRACTS,
        "Probs_Trials": pl.Int64,
        **{column: pl.Float32 for column in _HRS_PROB_COLUMNS},
    }


def _official_hrs_cache(frame: pl.DataFrame) -> pl.DataFrame:
    schema = _official_hrs_schema()
    extras = [column for column in frame.columns if column not in schema]
    if extras:
        frame = frame.drop(extras)
    additions = [
        pl.lit(None, dtype=dtype).alias(column)
        for column, dtype in schema.items()
        if column not in frame.columns
    ]
    if additions:
        frame = frame.with_columns(*additions)
    casts = []
    for column, dtype in schema.items():
        if frame.schema[column] != dtype:
            casts.append(pl.col(column).cast(dtype, strict=False))
    if casts:
        frame = frame.with_columns(*casts)
    return _dedupe_hrs_cache_keys(frame.select(list(schema)))


def _dedupe_hrs_cache_keys(cache: pl.DataFrame) -> pl.DataFrame:
    """Keep PBN+Dealer+Vul rows; drop null-key leftovers once a real key exists."""
    if cache.is_empty() or "Dealer" not in cache.columns:
        return cache
    keyed = cache.filter(pl.col("Dealer").is_not_null() & pl.col("Vul").is_not_null())
    if keyed.is_empty():
        return cache
    orphans = cache.filter(
        pl.col("Dealer").is_null() | pl.col("Vul").is_null()
    ).join(keyed.select("PBN").unique(), on="PBN", how="anti")
    if orphans.is_empty():
        return keyed
    return pl.concat([keyed, orphans], how="vertical")


def default_hrs_cache_path(source_dir: pathlib.Path | None = None) -> pathlib.Path:
    root = pathlib.Path(source_dir or DEFAULT_SOURCE_DIR).parent
    return root / HRS_CACHE_FILENAME


def load_hrs_cache(path: pathlib.Path) -> pl.DataFrame | None:
    if not pathlib.Path(path).is_file():
        return None
    return _official_hrs_cache(pl.read_parquet(path))


def save_hrs_cache(frame: pl.DataFrame, path: pathlib.Path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    _official_hrs_cache(frame).write_parquet(temporary)
    temporary.replace(path)


def repair_hrs_cache_dd_with_ddss(
    cache_path: pathlib.Path,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    batch_size: int = 1000,
) -> dict[str, int]:
    """Compare every cached DD table to ddss and rewrite mismatches plus Par."""
    from tqdm import tqdm

    started = datetime.now()
    print(
        f"[ffbridge-quality] DD repair start {started.isoformat(timespec='seconds')}",
        flush=True,
    )
    cache = load_hrs_cache(cache_path)
    if cache is None or cache.is_empty():
        print("[ffbridge-quality] DD repair: no cache", flush=True)
        return {"cache_deals": 0, "mismatched_deals": 0, "rewritten": 0}
    unique = (
        cache.filter(
            pl.col("PBN").is_not_null()
            & pl.all_horizontal(
                [pl.col(column).is_not_null() for column in EMBEDDED_DD_COLUMNS]
            )
        )
        .unique(subset=["PBN"], maintain_order=True)
    )
    if limit is not None:
        unique = unique.head(limit)
    pbns = unique["PBN"].to_list()
    by_pbn = {rec["PBN"]: rec for rec in unique.iter_rows(named=True)}
    mismatch_pbns: list[str] = []
    corrections: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(pbns), batch_size), desc="ddss DD repair"):
        chunk = pbns[start : start + batch_size]
        tables = _ddss_tables_for_pbns(chunk)
        for pbn, table in zip(chunk, tables):
            expected = _ddss_columns_from_table(table)
            rec = by_pbn[pbn]
            if any(
                int(rec[column]) != expected[column] for column in EMBEDDED_DD_COLUMNS
            ):
                mismatch_pbns.append(pbn)
                corrections.append({"PBN": pbn, **expected})
    stats = {
        "cache_deals": len(pbns),
        "mismatched_deals": len(mismatch_pbns),
        "rewritten": 0,
    }
    print(
        f"[ffbridge-quality] DD repair compared {len(pbns)} deals; "
        f"{len(mismatch_pbns)} disagreed with ddss",
        flush=True,
    )
    if corrections and not dry_run:
        corr = pl.DataFrame(corrections)
        keep = cache.filter(~pl.col("PBN").is_in(mismatch_pbns))
        fix = (
            cache.filter(pl.col("PBN").is_in(mismatch_pbns))
            .drop([column for column in EMBEDDED_DD_COLUMNS if column in cache.columns])
            .join(corr, on="PBN", how="left")
        )
        _, augment_lib = _import_mlbridge()
        par = _par_rows_from_embedded_dd(fix, augment_lib)
        drop_par = [
            column
            for column in ("ParScore", "ParNumber", "ParContracts")
            if column in fix.columns
        ]
        if drop_par:
            fix = fix.drop(drop_par)
        fix = fix.join(par, on=["PBN", "Dealer", "Vul"], how="left")
        cache = _official_hrs_cache(pl.concat([keep, fix], how="diagonal"))
        save_hrs_cache(cache, cache_path)
        stats["rewritten"] = len(mismatch_pbns)
    ended = datetime.now()
    elapsed = (ended - started).total_seconds()
    print(
        f"[ffbridge-quality] DD repair end {ended.isoformat(timespec='seconds')} "
        f"(elapsed {elapsed:.1f}s)",
        flush=True,
    )
    return stats


def _unique_deal_join_columns(frame: pl.DataFrame) -> list[str]:
    keep = ["PBN", "Dealer", "Vul"]
    for column in frame.columns:
        if _EV_SUMMARY_RE.match(column) or _EV_PAIR_MAX_RE.match(column):
            keep.append(column)
        elif column.startswith("CT_"):
            keep.append(column)
    return list(dict.fromkeys(keep))


def _join_ev_score_declarer(frame: pl.DataFrame) -> pl.DataFrame:
    """Pick the played-contract EV summary without a 280-way when/then."""
    ev_columns = [column for column in frame.columns if _EV_SUMMARY_RE.match(column)]
    if not ev_columns or "PBN" not in frame.columns:
        return frame.with_columns(_ev_score_declarer_expr(frame).alias("EV_Score_Declarer"))
    long = (
        frame.select(["PBN", *ev_columns])
        .unique(subset=["PBN"], maintain_order=True)
        .unpivot(
            index="PBN",
            on=ev_columns,
            variable_name="_ev_col",
            value_name="EV_Score_Declarer",
        )
        .with_columns(pl.col("_ev_col").str.split("_").alias("_parts"))
        .with_columns(
            pl.col("_parts").list.get(1).alias("Pair_Declarer_Direction"),
            pl.col("_parts").list.get(2).alias("Declarer_Direction"),
            pl.col("_parts").list.get(3).alias("BidSuit"),
            pl.col("_parts").list.get(4).cast(pl.Int32).alias("_ev_level"),
            (pl.col("_parts").list.get(5) == "V").alias("Vul_Declarer"),
        )
        .drop("_ev_col", "_parts")
    )
    work = frame
    if "EV_Score_Declarer" in work.columns:
        work = work.drop("EV_Score_Declarer")
    if "Vul_Declarer" not in work.columns:
        return work.with_columns(_ev_score_declarer_expr(work).alias("EV_Score_Declarer"))
    work = work.with_columns(
        pl.col("BidLvl").cast(pl.Int32, strict=False).alias("_ev_level")
    )
    work = work.join(
        long,
        on=[
            "PBN",
            "Pair_Declarer_Direction",
            "Declarer_Direction",
            "BidSuit",
            "_ev_level",
            "Vul_Declarer",
        ],
        how="left",
    )
    return work.drop("_ev_level")


def _ev_score_declarer_expr(frame: pl.DataFrame) -> pl.Expr:
    expr = pl.lit(None, dtype=pl.Float32)
    for pair in ("NS", "EW"):
        for declarer in pair:
            for strain in "SHDCN":
                for level in range(1, 8):
                    for vul_token, vul_flag in (("V", True), ("NV", False)):
                        column = f"EV_{pair}_{declarer}_{strain}_{level}_{vul_token}"
                        if column not in frame.columns:
                            continue
                        expr = (
                            pl.when(
                                (pl.col("Pair_Declarer_Direction") == pair)
                                & (pl.col("Declarer_Direction") == declarer)
                                & (pl.col("BidSuit") == strain)
                                & (pl.col("BidLvl").cast(pl.Int32, strict=False) == level)
                                & (pl.col("Vul_Declarer") == vul_flag)
                            )
                            .then(pl.col(column).cast(pl.Float32, strict=False))
                            .otherwise(expr)
                        )
    return expr


def _ev_max_declarer_expr() -> pl.Expr:
    return (
        pl.when((pl.col("Pair_Declarer_Direction") == "NS") & pl.col("Vul_NS"))
        .then(pl.col("EV_NS_V_Max"))
        .when((pl.col("Pair_Declarer_Direction") == "NS") & ~pl.col("Vul_NS"))
        .then(pl.col("EV_NS_NV_Max"))
        .when((pl.col("Pair_Declarer_Direction") == "EW") & pl.col("Vul_EW"))
        .then(pl.col("EV_EW_V_Max"))
        .when((pl.col("Pair_Declarer_Direction") == "EW") & ~pl.col("Vul_EW"))
        .then(pl.col("EV_EW_NV_Max"))
        .otherwise(None)
    )


def _matchpoint_against_field(
    frame: pl.DataFrame,
    *,
    value_col: str,
    field_col: str,
    pair: str,
) -> pl.DataFrame:
    """Matchpoint `value_col` against the board's actual `field_col` scores."""
    if value_col not in frame.columns or field_col not in frame.columns:
        return frame
    unique_cols = ["session_id", "Board"]
    if "section_name" in frame.columns:
        unique_cols.insert(1, "section_name")
    missing = [column for column in unique_cols if column not in frame.columns]
    if missing:
        return frame
    mp_col = f"MP_{value_col}"
    pct_col = f"{value_col}_Pct"
    field_scores = (
        frame.select([*unique_cols, field_col])
        .unique()
        .group_by(unique_cols)
        .agg(pl.col(field_col).alias("_field_scores"))
    )
    lookup = (
        frame.select([*unique_cols, value_col])
        .unique()
        .join(field_scores, on=unique_cols, how="left")
        .explode("_field_scores", empty_as_null=True)
        .group_by([*unique_cols, value_col])
        .agg(
            (pl.col("_field_scores") < pl.col(value_col))
            .sum()
            .cast(pl.Float32)
            .alias("beats"),
            (pl.col("_field_scores") == pl.col(value_col))
            .sum()
            .cast(pl.Float32)
            .alias("ties"),
            pl.col("_field_scores").count().alias("total_comparisons"),
        )
        .with_columns(
            (pl.col("beats") + pl.col("ties") * 0.5).alias(mp_col),
            (
                (pl.col("beats") + pl.col("ties") * 0.5)
                / pl.when(pl.col("total_comparisons") >= 1)
                .then(pl.col("total_comparisons"))
                .otherwise(pl.lit(1))
            )
            .cast(pl.Float32)
            .alias(pct_col),
        )
        .select([*unique_cols, value_col, mp_col, pct_col])
    )
    return frame.join(lookup, on=[*unique_cols, value_col], how="left")


def _attach_contract_types(frame: pl.DataFrame) -> pl.DataFrame:
    if any(column.startswith("CT_") for column in frame.columns):
        return frame
    if any(column not in frame.columns for column in EMBEDDED_DD_COLUMNS):
        return frame
    _ff_lib, augment_lib = _import_mlbridge()
    return augment_lib.add_contract_types(frame)


def _empty_hrs_cache() -> pl.DataFrame:
    return pl.DataFrame(schema=_official_hrs_schema())


def _latest_cache(
    cache: pl.DataFrame | None,
    cache_file_path: pathlib.Path | None,
) -> pl.DataFrame:
    if cache_file_path is not None:
        disk = load_hrs_cache(cache_file_path)
        if disk is not None:
            return disk
    if cache is None or cache.is_empty():
        return _empty_hrs_cache()
    return _official_hrs_cache(cache)


def _cached_sd_pbns(cache: pl.DataFrame | None) -> set[str]:
    if cache is None or cache.is_empty() or "Probs_Trials" not in cache.columns:
        return set()
    return {
        pbn
        for pbn in cache.filter(pl.col("Probs_Trials").is_not_null())["PBN"].to_list()
        if pbn
    }


def _missing_dd_par_deals(
    unique: pl.DataFrame,
    cache: pl.DataFrame,
    force_pbns: set[str] | None = None,
) -> pl.DataFrame:
    keys = ["PBN", "Dealer", "Vul"]
    if cache.is_empty() or "DD_N_C" not in cache.columns:
        return unique
    have = cache.filter(
        pl.col("DD_N_C").is_not_null() & pl.col("ParScore").is_not_null()
    )
    if force_pbns:
        have = have.filter(~pl.col("PBN").is_in(list(force_pbns)))
    return unique.join(have.select(*keys), on=keys, how="anti")


def _stale_dd_par_deals(unique: pl.DataFrame, cache: pl.DataFrame) -> pl.DataFrame:
    """Rows whose cached DD table no longer matches the frame (ddss) table."""
    keys = ["PBN", "Dealer", "Vul"]
    if cache.is_empty() or unique.is_empty() or "DD_N_C" not in cache.columns:
        return unique.head(0)
    dd_cols = [
        column
        for column in _HRS_DD_COLUMNS
        if column in unique.columns and column in cache.columns
    ]
    if not dd_cols:
        return unique.head(0)
    right = cache.select(*keys, *dd_cols).rename(
        {column: f"{column}__cache" for column in dd_cols}
    )
    joined = unique.join(right, on=keys, how="inner")
    stale_keys = joined.filter(
        pl.any_horizontal(
            [
                pl.col(column).cast(pl.Int16, strict=False)
                != pl.col(f"{column}__cache").cast(pl.Int16, strict=False)
                for column in dd_cols
            ]
        )
    ).select(*keys)
    if stale_keys.is_empty():
        return unique.head(0)
    return unique.join(stale_keys, on=keys, how="semi")


def _dd_par_deals_to_upsert(
    unique: pl.DataFrame,
    cache: pl.DataFrame,
    force_pbns: set[str] | None = None,
) -> pl.DataFrame:
    missing = _missing_dd_par_deals(unique, cache, force_pbns=force_pbns)
    stale = _stale_dd_par_deals(unique, cache)
    if stale.is_empty():
        return missing
    if missing.is_empty():
        return stale
    return pl.concat([missing, stale], how="vertical").unique(
        subset=["PBN", "Dealer", "Vul"], maintain_order=True
    )


def _upsert_dd_par_into_cache(
    unique: pl.DataFrame,
    cache: pl.DataFrame,
    augment_lib: Any,
    force_pbns: set[str] | None = None,
) -> tuple[pl.DataFrame, int]:
    """Fill ACBL cache DD/Par from unique deals. Uses the frame's DD table."""
    needed = ("PBN", "Dealer", "Vul", *_HRS_DD_COLUMNS)
    if any(column not in unique.columns for column in needed):
        return cache, 0
    complete = unique.filter(
        pl.col("PBN").is_not_null()
        & pl.col("Dealer").is_not_null()
        & pl.col("Vul").is_not_null()
        & pl.all_horizontal(
            [pl.col(column).is_not_null() for column in _HRS_DD_COLUMNS]
        )
    ).unique(subset=["PBN", "Dealer", "Vul"], maintain_order=True)
    todo = _dd_par_deals_to_upsert(complete, cache, force_pbns=force_pbns)
    if todo.is_empty():
        return cache, 0
    par = _par_rows_from_embedded_dd(todo, augment_lib)
    incoming = (
        todo.select("PBN", "Dealer", "Vul", *_HRS_DD_COLUMNS)
        .join(par, on=["PBN", "Dealer", "Vul"], how="left")
        .with_columns(
            pl.col("ParContracts").list.len().cast(pl.Int8).alias("ParNumber"),
            *[pl.col(column).cast(pl.UInt8, strict=False) for column in _HRS_DD_COLUMNS],
            pl.col("ParScore").cast(pl.Int16, strict=False),
            pl.col("ParContracts").cast(_HRS_PAR_CONTRACTS, strict=False),
        )
    )
    augment_logger = logging.getLogger("mlBridge.mlBridgeAugmentLib")
    previous_level = augment_logger.level
    augment_logger.setLevel(logging.WARNING)
    try:
        updated = _dedupe_hrs_cache_keys(
            augment_lib.update_hand_records_cache(cache, incoming)
        )
    finally:
        augment_logger.setLevel(previous_level)
    return updated, todo.height


def _drop_intermediate_ev(frame: pl.DataFrame) -> pl.DataFrame:
    drop = [
        column
        for column in frame.columns
        if column.startswith("EV_")
        and not _EV_SUMMARY_RE.match(column)
        and not _EV_PAIR_MAX_RE.match(column)
    ]
    return frame.drop(drop) if drop else frame


def _attach_pair_ev_max(frame: pl.DataFrame) -> pl.DataFrame:
    """Pair/vulnerability max EV. Avoids identify_best_contracts_by_ev (minutes)."""
    exprs: list[pl.Expr] = []
    for pair in ("NS", "EW"):
        for vul in ("V", "NV"):
            columns = [
                column
                for column in frame.columns
                if _EV_SUMMARY_RE.match(column)
                and column.startswith(f"EV_{pair}_")
                and column.endswith(f"_{vul}")
            ]
            if columns:
                exprs.append(pl.max_horizontal(pl.col(columns)).alias(f"EV_{pair}_{vul}_Max"))
    if not exprs:
        return frame
    return frame.with_columns(*exprs)


def _compute_ev_from_probs(
    unique: pl.DataFrame,
    cache: pl.DataFrame,
    augment_lib: Any,
) -> pl.DataFrame:
    """Derive EV from cached SD probs. EV is not stored in the hand-records cache."""
    prob_columns = ["PBN"] + [
        column for column in cache.columns if column.startswith("Probs_")
    ]
    probs = (
        cache.select(prob_columns)
        .join(unique.select("PBN"), on="PBN", how="semi")
        .unique(subset=["PBN"], maintain_order=True)
    )
    unique_aug = unique.join(probs, on="PBN", how="left")
    _scores_d, _scores, scores_df = augment_lib.precompute_contract_score_tables()
    unique_aug = augment_lib.add_single_dummy_expected_values(unique_aug, scores_df)
    unique_aug = _drop_intermediate_ev(unique_aug)
    return _attach_pair_ev_max(unique_aug)


def _estimate_sd_into_cache(
    todo: pl.DataFrame,
    cache: pl.DataFrame,
    augment_lib: Any,
    *,
    sd_productions: int,
    max_sd_adds: int | None,
) -> pl.DataFrame:
    if cache.is_empty() or "Probs_Trials" not in cache.columns:
        cache = _empty_hrs_cache()
    started = time.time()
    augment_logger = logging.getLogger("mlBridge.mlBridgeAugmentLib")
    previous_level = augment_logger.level
    augment_logger.setLevel(logging.WARNING)
    try:
        _sd_dfs, sd_df = augment_lib.estimate_sd_trick_distributions_for_df(
            todo,
            cache,
            sd_productions,
            max_sd_adds,
            None,
            None,
        )
    finally:
        augment_logger.setLevel(previous_level)
    if sd_df is not None and not sd_df.is_empty():
        cache = augment_lib.update_hand_records_cache(cache, sd_df)
    elapsed = time.time() - started
    print(
        f"[ffbridge-quality] SD solved {todo.height} deals in {elapsed:.1f}s",
        flush=True,
    )
    return cache


def _unique_deal_frame(frame: pl.DataFrame) -> pl.DataFrame:
    columns = ["PBN", "Dealer", "Vul", "Board"]
    columns.extend(
        column for column in _HRS_DD_COLUMNS if column in frame.columns
    )
    return frame.select(columns).unique(
        subset=["PBN", "Dealer", "Vul"], maintain_order=True
    )


def _attach_sd_ev_from_unique_deals(
    frame: pl.DataFrame,
    *,
    hrs_cache_df: pl.DataFrame | None,
    cache_file_path: pathlib.Path | None,
    sd_productions: int,
    max_sd_adds: int | None,
    force_dd_pbns: set[str] | None = None,
    quiet: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """ACBL cache (DD/Par/SD probs) on unique deals, then derive EV and join."""
    if max_sd_adds == 0:
        return frame, hrs_cache_df
    _require_columns(frame, ["PBN", "Dealer", "Vul"], "Unique-deal SD")
    unique = _unique_deal_frame(frame)
    unique_pbn = unique.unique(subset=["PBN"], maintain_order=True)
    needed = {pbn for pbn in unique_pbn["PBN"].to_list() if pbn}
    missing_sd = needed - _cached_sd_pbns(hrs_cache_df)
    missing_dd = (
        _dd_par_deals_to_upsert(unique, hrs_cache_df, force_pbns=force_dd_pbns)
        if hrs_cache_df is not None
        else unique
    )
    if not quiet or missing_sd or missing_dd.height:
        print(
            f"[ffbridge-quality] unique deals {len(needed)}; "
            f"SD cache hits {len(needed) - len(missing_sd)}; "
            f"DD/Par missing {missing_dd.height}; "
            f"SD missing {len(missing_sd)}",
            flush=True,
        )
    _ff_lib, augment_lib = _import_mlbridge()
    if missing_sd or missing_dd.height:
        with _AUGMENT_LOCK:
            hrs_cache_df = _latest_cache(hrs_cache_df, cache_file_path)
            hrs_cache_df, dd_added = _upsert_dd_par_into_cache(
                unique, hrs_cache_df, augment_lib, force_pbns=force_dd_pbns
            )
            missing_sd = needed - _cached_sd_pbns(hrs_cache_df)
            if missing_sd:
                todo = unique_pbn.filter(pl.col("PBN").is_in(sorted(missing_sd)))
                if max_sd_adds is not None:
                    todo = todo.head(max_sd_adds)
                hrs_cache_df = _estimate_sd_into_cache(
                    todo,
                    hrs_cache_df,
                    augment_lib,
                    sd_productions=sd_productions,
                    max_sd_adds=max_sd_adds,
                )
            if cache_file_path is not None and (dd_added or missing_sd):
                save_hrs_cache(hrs_cache_df, cache_file_path)
    if hrs_cache_df is None or hrs_cache_df.is_empty():
        return frame, hrs_cache_df
    unique_aug = _compute_ev_from_probs(unique_pbn, hrs_cache_df, augment_lib)
    join_columns = [
        column
        for column in _unique_deal_join_columns(unique_aug)
        if column in unique_aug.columns
    ]
    slim = unique_aug.select(
        [column for column in join_columns if column not in {"Dealer", "Vul"}]
    )
    overlap = [
        column
        for column in slim.columns
        if column != "PBN" and column in frame.columns
    ]
    if overlap:
        frame = frame.drop(overlap)
    return frame.join(slim, on="PBN", how="left"), hrs_cache_df


def _attach_board_ev_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Contract-dependent EV and matchpoints after unique-deal SD is joined."""
    if "Pair_Declarer_Direction" not in frame.columns:
        return frame
    if "Vul_NS" not in frame.columns and "Vul" in frame.columns:
        frame = frame.with_columns(
            pl.col("Vul").is_in(["N_S", "Both"]).alias("Vul_NS"),
            pl.col("Vul").is_in(["E_W", "Both"]).alias("Vul_EW"),
        )
    if "Vul_Declarer" not in frame.columns and "Vul_NS" in frame.columns:
        frame = frame.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("Vul_NS"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("Vul_EW"))
            .otherwise(None)
            .alias("Vul_Declarer")
        )
    if any(_EV_SUMMARY_RE.match(column) for column in frame.columns):
        if "PBN" in frame.columns:
            frame = _join_ev_score_declarer(frame)
        else:
            frame = frame.with_columns(
                _ev_score_declarer_expr(frame).alias("EV_Score_Declarer")
            )
        frame = frame.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("EV_Score_Declarer"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(-pl.col("EV_Score_Declarer"))
            .otherwise(None)
            .alias("EV_Score_NS"),
            pl.when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("EV_Score_Declarer"))
            .when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(-pl.col("EV_Score_Declarer"))
            .otherwise(None)
            .alias("EV_Score_EW"),
        )
    if all(
        column in frame.columns
        for column in ("EV_NS_V_Max", "EV_NS_NV_Max", "EV_EW_V_Max", "EV_EW_NV_Max")
    ):
        frame = frame.with_columns(_ev_max_declarer_expr().alias("EV_Max_Declarer"))
        frame = frame.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("EV_Max_Declarer"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(-pl.col("EV_Max_Declarer"))
            .otherwise(None)
            .alias("EV_Max_NS"),
            pl.when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("EV_Max_Declarer"))
            .when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(-pl.col("EV_Max_Declarer"))
            .otherwise(None)
            .alias("EV_Max_EW"),
        )
    if "Score_NS" in frame.columns and "EV_Score_NS" in frame.columns:
        frame = _matchpoint_against_field(
            frame, value_col="EV_Score_NS", field_col="Score_NS", pair="NS"
        )
        frame = _matchpoint_against_field(
            frame, value_col="EV_Score_EW", field_col="Score_EW", pair="EW"
        )
        frame = frame.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("EV_Score_NS_Pct"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("EV_Score_EW_Pct"))
            .otherwise(None)
            .alias("MP_EV_Pct_Declarer")
        )
    if "Score_NS" in frame.columns and "EV_Max_NS" in frame.columns:
        frame = _matchpoint_against_field(
            frame, value_col="EV_Max_NS", field_col="Score_NS", pair="NS"
        )
        frame = _matchpoint_against_field(
            frame, value_col="EV_Max_EW", field_col="Score_EW", pair="EW"
        )
        frame = frame.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("EV_Max_NS_Pct"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(pl.col("EV_Max_EW_Pct"))
            .otherwise(None)
            .alias("MP_EV_Max_Pct_Declarer")
        )
    return _attach_dd_matchpoints(frame)


def _attach_dd_matchpoints(frame: pl.DataFrame) -> pl.DataFrame:
    """Matchpoint DD tricks at the actual contract against the board field.

    ``MP_DD_Pct_Declarer`` is the matchpoint percentage the declaring side
    would earn by taking ``DD_Tricks`` in the table's contract.
    """
    if "DD_Score_Declarer" not in frame.columns:
        return frame
    pair_col = None
    if "Pair_Declarer_Direction" in frame.columns:
        pair_col = "Pair_Declarer_Direction"
    elif "Declarer_Pair_Direction" in frame.columns:
        pair_col = "Declarer_Pair_Direction"
    elif "Declarer_Direction" in frame.columns:
        frame = frame.with_columns(
            pl.when(pl.col("Declarer_Direction").is_in(["N", "S"]))
            .then(pl.lit("NS"))
            .when(pl.col("Declarer_Direction").is_in(["E", "W"]))
            .then(pl.lit("EW"))
            .otherwise(None)
            .alias("Pair_Declarer_Direction")
        )
        pair_col = "Pair_Declarer_Direction"
    if pair_col is None:
        return frame
    if "Score_NS" not in frame.columns:
        if "Score_Declarer" not in frame.columns:
            return frame
        frame = frame.with_columns(
            pl.when(pl.col(pair_col) == "NS")
            .then(pl.col("Score_Declarer"))
            .when(pl.col(pair_col) == "EW")
            .then(-pl.col("Score_Declarer"))
            .otherwise(None)
            .alias("Score_NS")
        )
    if "Score_EW" not in frame.columns and "Score_NS" in frame.columns:
        frame = frame.with_columns((-pl.col("Score_NS")).alias("Score_EW"))
    frame = frame.with_columns(
        pl.when(pl.col(pair_col) == "NS")
        .then(pl.col("DD_Score_Declarer"))
        .when(pl.col(pair_col) == "EW")
        .then(-pl.col("DD_Score_Declarer"))
        .otherwise(None)
        .alias("DD_Score_NS"),
        pl.when(pl.col(pair_col) == "EW")
        .then(pl.col("DD_Score_Declarer"))
        .when(pl.col(pair_col) == "NS")
        .then(-pl.col("DD_Score_Declarer"))
        .otherwise(None)
        .alias("DD_Score_EW"),
    )
    drop_cols = [
        col
        for col in (
            "MP_DD_Pct_Declarer",
            "DD_Score_NS_Pct",
            "DD_Score_EW_Pct",
            "MP_DD_Score_NS",
            "MP_DD_Score_EW",
        )
        if col in frame.columns
    ]
    if drop_cols:
        frame = frame.drop(drop_cols)
    frame = _matchpoint_against_field(
        frame, value_col="DD_Score_NS", field_col="Score_NS", pair="NS"
    )
    frame = _matchpoint_against_field(
        frame, value_col="DD_Score_EW", field_col="Score_EW", pair="EW"
    )
    return frame.with_columns(
        pl.when(pl.col(pair_col) == "NS")
        .then(pl.col("DD_Score_NS_Pct"))
        .when(pl.col(pair_col) == "EW")
        .then(pl.col("DD_Score_EW_Pct"))
        .otherwise(None)
        .alias("MP_DD_Pct_Declarer")
    )


def _resolve_hrs_cache(
    hrs_cache: list[pl.DataFrame | None] | None,
    cache_file_path: pathlib.Path | None,
) -> pl.DataFrame | None:
    if hrs_cache:
        return hrs_cache[0]
    if cache_file_path is not None:
        return load_hrs_cache(cache_file_path)
    return None


def _full_mlbridge_augment(converted: pl.DataFrame, sd_lead: Any = None, suitc: Any = None) -> pl.DataFrame:
    _ff_lib, augment_lib = _import_mlbridge()
    augment_logger = logging.getLogger("mlBridge.mlBridgeAugmentLib")
    previous_level = augment_logger.level
    augment_logger.setLevel(logging.WARNING)
    try:
        try:
            with _AUGMENT_LOCK:
                augmented, _ = augment_lib.AllAugmentations(
                    converted,
                    None,
                    sd_productions=SD_PRODUCTIONS,
                    max_sd_adds=None,
                    output_progress=False,
                    incorporate_elo_ratings=False,
                    sd_lead=sd_lead,
                    suitc=suitc,
                ).perform_all_augmentations()
        except pl.exceptions.InvalidOperationError as exc:
            raise NoQualityRowsError(
                f"Unsupported declarer/contract values: {exc}"
            ) from exc
    finally:
        augment_logger.setLevel(previous_level)
    return augmented


def augment_raw_session(
    raw: pl.DataFrame,
    *,
    hrs_cache: list[pl.DataFrame | None] | None = None,
    cache_file_path: pathlib.Path | None = None,
    sd_productions: int = SD_PRODUCTIONS,
    max_sd_adds: int | None = None,
    dd_audit_rate: float = 1.0,
    sd_lead: Any = None,
    suitc: Any = None,
) -> pl.DataFrame:
    """Augment a session the ACBL way: cache DD/Par/SD probs, derive EV, join.

    The hand-records cache stores only deal facts (DD, Par, SD probabilities).
    ddss is the source of truth for DD/Par. Lancelot's embedded table is
    compared and discarded. EV is computed from cached Probs on unique deals
    and joined onto the board rows.
    """
    if _has_quality_dd_scores(raw):
        return raw
    return augment_prepared_session(
        prepare_raw_session(raw),
        hrs_cache=hrs_cache,
        cache_file_path=cache_file_path,
        sd_productions=sd_productions,
        max_sd_adds=max_sd_adds,
        dd_audit_rate=dd_audit_rate,
        sd_lead=sd_lead,
        suitc=suitc,
    )


def prepare_raw_session(raw: pl.DataFrame) -> pl.DataFrame:
    """Rows with a deal and contract, converted to mlBridge columns."""
    _require_columns(raw, ["PBN", "Contract"], "Raw score frame")
    prepared = raw.filter(
        pl.col("PBN").is_not_null()
        & (pl.col("PBN").cast(pl.String).str.strip_chars() != "")
        & pl.col("Contract").is_not_null()
        & (pl.col("Contract").cast(pl.String).str.strip_chars() != "")
    )
    if prepared.is_empty():
        raise NoQualityRowsError(
            "Raw session has no board rows with both a PBN deal and contract"
        )
    work = (
        _convert_and_reattach(prepared)
        if _needs_lancelot_convert(prepared)
        else prepared
    )
    # Lancelot writes contract "-" when the bridgemates did not report it;
    # session 130853 has only scores on every row, nothing to rate.
    if work["Contract"].is_null().all():
        raise NoQualityRowsError("Raw session has no board rows with a recorded contract")
    _validate_converted_suits(work)
    return work


def session_deals(work: pl.DataFrame) -> pl.DataFrame | None:
    """PBN, Dealer, Vul, and the Lancelot DD table of each unique deal.

    None when the session has no embedded DD table and needs the full
    mlBridge augmentation instead.
    """
    if not _has_embedded_dd_table(work) or "Vul" not in work.columns:
        return None
    return (
        _with_board_dealer(work)
        .select("PBN", "Dealer", "Vul", *EMBEDDED_DD_COLUMNS)
        .filter(
            pl.col("PBN").is_not_null()
            & pl.col("Dealer").is_not_null()
            & pl.col("Vul").is_not_null()
            & pl.all_horizontal([pl.col(column).is_not_null() for column in EMBEDDED_DD_COLUMNS])
        )
        .unique(subset=["PBN", "Dealer", "Vul"], maintain_order=True)
    )


def augment_prepared_session(
    work: pl.DataFrame,
    *,
    hrs_cache: list[pl.DataFrame | None] | None = None,
    cache_file_path: pathlib.Path | None = None,
    sd_productions: int = SD_PRODUCTIONS,
    max_sd_adds: int | None = None,
    dd_audit_rate: float = 1.0,
    solved_dd: pl.DataFrame | None = None,
    quiet: bool = False,
    sd_lead: Any = None,
    suitc: Any = None,
) -> pl.DataFrame:
    """``sd_lead`` (make_sd_lead_cache) adds the single-dummy lead score;
    ``suitc`` (make_suitc_cache) adds the SC_* SuitC columns."""
    if _has_embedded_dd_table(work):
        work, force_dd_pbns = _apply_lancelot_dd_audit(
            work, rate=dd_audit_rate, solved_dd=solved_dd, quiet=quiet
        )
        work = attach_embedded_dd_metrics(work)
        work = _attach_contract_types(work)
        cache = _resolve_hrs_cache(hrs_cache, cache_file_path)
        work, cache = _attach_sd_ev_from_unique_deals(
            work,
            hrs_cache_df=cache,
            cache_file_path=cache_file_path,
            sd_productions=sd_productions,
            max_sd_adds=max_sd_adds,
            force_dd_pbns=force_dd_pbns or None,
            quiet=quiet,
        )
        if hrs_cache is not None:
            hrs_cache[0] = cache
        if "Score_EW" not in work.columns and "Score_NS" in work.columns:
            work = work.with_columns((-pl.col("Score_NS")).alias("Score_EW"))
        work = _attach_lead_scores(_attach_board_ev_columns(work), sd_lead)
        return _attach_suitc(work, suitc)
    return _full_mlbridge_augment(work, sd_lead, suitc)


_SUITC_LOCK = threading.Lock()


def make_suitc_cache(directory: pathlib.Path | None = None) -> Any:
    """mlBridgeSuitCLib.SuitCCache (default: the shared SUITC_CACHE_DIR)."""
    _import_mlbridge()
    from mlBridge import mlBridgeSuitCLib
    return mlBridgeSuitCLib.SuitCCache(directory)


def _attach_suitc(frame: pl.DataFrame, suitc: Any) -> pl.DataFrame:
    """SC_* deal columns plus SC_Guess_Declarer / DD_Tricks_Diff_SC (embedded-DD path)."""
    if suitc is None or "SC_ET_NS" in frame.columns:
        return frame
    from mlBridge import mlBridgeSuitCLib
    with _SUITC_LOCK:  # the cache object is shared by the stage 2 threads
        frame = mlBridgeSuitCLib.add_suitc_features(frame, suitc, show_progress=False)
    diff = "DD_Tricks_Diff" if "DD_Tricks_Diff" in frame.columns else "DDTricks_Diff"
    return mlBridgeSuitCLib.add_suitc_declarer_columns(frame, diff)


def make_sd_lead_cache(samples: int, directory: pathlib.Path) -> Any:
    """mlBridge SDLeadCache (contract mode) kept in ``directory``."""
    _ff_lib, augment_lib = _import_mlbridge()
    return augment_lib.SDLeadCache(samples, "contract", directory)


def _attach_lead_scores(frame: pl.DataFrame, sd_lead: Any = None) -> pl.DataFrame:
    """DD_Lead_Cost / Lead_Is_DD_Best, plus SD_Lead_* when ``sd_lead`` is given.

    The full mlBridge path adds them in FinalContractAugmenter; this covers
    sessions augmented from Lancelot's embedded DD table.
    """
    if "Lead" not in frame.columns:
        return frame
    _ff_lib, augment_lib = _import_mlbridge()
    with _AUGMENT_LOCK:  # ddss is not safe to call from several threads at once
        if "DD_Lead_Cost" not in frame.columns:
            frame = augment_lib.add_dd_lead_cost(frame)
        if sd_lead is not None and "SD_Lead_Cost" not in frame.columns:
            frame = augment_lib.add_sd_lead_score(frame, sd_lead)
    return frame


SessionHook = Callable[[SessionAudit, pl.DataFrame], None]
INCOMPLETE_SESSION_REASON = "Incomplete raw cache after fetch (missing ranking or team scores)"
_WORKER_STATE: dict[str, Any] = {}


def _unsupported_reason(exc: Exception) -> str | None:
    """Reason a session is recorded as unusable, or None to re-raise."""
    if isinstance(exc, NoQualityRowsError):
        return str(exc)
    if isinstance(exc, KeyError):
        return f"Unsupported double-dummy lookup: {exc}" if "DD_" in str(exc) else None
    if isinstance(exc, ValueError) and str(exc).startswith("Malformed score row in session "):
        return str(exc)
    return None


def known_unusable_sessions(output_dir: pathlib.Path) -> dict[str, str]:
    """Sessions an earlier build found unusable from their (immutable) raw data.

    Incomplete sessions are left out: a later fetch can complete them.
    """
    metadata_path = pathlib.Path(output_dir) / METADATA_FILENAME
    if not metadata_path.is_file():
        return {}
    payload = _read_json(metadata_path)
    return {
        str(item["session_id"]): str(item["reason"])
        for item in payload.get("unsupported_sessions") or []
        if item.get("session_id") and item.get("reason") != INCOMPLETE_SESSION_REASON
    }


def _init_session_worker(
    source_dir: str,
    fragment_dir: str,
    session_dates: pl.DataFrame,
    hook: SessionHook | None,
    sd_lead_samples: int = 0,
    sd_lead_dir: str | None = None,
    suitc_workers: int = 0,
) -> None:
    """``sd_lead_samples`` > 0 adds the SD lead score from the cache in
    ``sd_lead_dir``; ``suitc_workers`` > 0 adds the SuitC columns (running at
    most that many SuitC programs for uncached holdings)."""
    if sd_lead_samples > 0 and sd_lead_dir is None:
        raise ValueError("SD lead samples given without an SD lead cache directory")
    _import_mlbridge()
    logging.getLogger("mlBridge.mlBridgeAugmentLib").setLevel(logging.WARNING)
    suitc = None
    if suitc_workers > 0:
        suitc = make_suitc_cache()
        suitc.workers = suitc_workers
        logging.getLogger("mlBridge.mlBridgeSuitCLib").setLevel(logging.WARNING)
    _WORKER_STATE.update(
        source_dir=pathlib.Path(source_dir),
        fragment_dir=pathlib.Path(fragment_dir),
        session_dates=session_dates,
        hook=hook,
        sd_lead=(
            make_sd_lead_cache(sd_lead_samples, pathlib.Path(sd_lead_dir))
            if sd_lead_samples > 0 and sd_lead_dir is not None
            else None
        ),
        suitc=suitc,
    )


def _prepare_session_task(
    session: SessionAudit,
) -> tuple[str, pl.DataFrame | None, bool, pl.DataFrame | None, int, str | None]:
    """Load one session; return (id, work frame, already augmented, deals, unmapped, reason)."""
    try:
        raw, unmapped = load_raw_session(_WORKER_STATE["source_dir"], session)
        if _has_quality_dd_scores(raw):
            return session.session_id, raw, True, None, unmapped, None
        work = prepare_raw_session(raw)
        return session.session_id, work, False, session_deals(work), unmapped, None
    except Exception as exc:
        reason = _unsupported_reason(exc)
        if reason is None:
            raise
        return session.session_id, None, False, None, 0, reason


def _finish_session_task(
    session: SessionAudit,
    work: pl.DataFrame,
    already_augmented: bool,
    cache_slice: pl.DataFrame | None,
    solved_dd: pl.DataFrame | None,
) -> tuple[str, pl.DataFrame | None, str | None]:
    """Augment one prepared session, write its fragment, run the hook."""
    try:
        sd_lead = _WORKER_STATE.get("sd_lead")
        augmented = (
            work
            if already_augmented
            else augment_prepared_session(
                work,
                hrs_cache=[cache_slice],
                solved_dd=solved_dd,
                quiet=True,
                sd_lead=sd_lead,
                suitc=_WORKER_STATE.get("suitc"),
            )
        )
        if sd_lead is not None:
            sd_lead.flush()  # keep newly solved lead positions
        fragment = normalize_quality_frame(
            augmented,
            session_dates=_WORKER_STATE["session_dates"],
            reject_duplicates=True,
        )
    except Exception as exc:
        reason = _unsupported_reason(exc)
        if reason is None:
            raise
        return session.session_id, None, reason
    _atomic_write_parquet(
        fragment, _WORKER_STATE["fragment_dir"] / f"{session.session_id}.parquet"
    )
    hook = _WORKER_STATE["hook"]
    if hook is not None:
        hook(session, augmented)
    return session.session_id, fragment, None


def _estimate_sd_task(todo: pl.DataFrame, sd_productions: int) -> pl.DataFrame:
    _ff_lib, augment_lib = _import_mlbridge()
    _sd_dfs, sd_df = augment_lib.estimate_sd_trick_distributions_for_df(
        todo, _empty_hrs_cache(), sd_productions, None, None, None
    )
    return sd_df


def backfill_sd_trials(
    cache_path: pathlib.Path,
    *,
    sd_productions: int = SD_PRODUCTIONS,
    workers: int = 4,
    batch_deals: int = 2000,
    limit: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Re-solve single dummy for cached deals with fewer than ``sd_productions`` samples.

    New deals are solved at SD_PRODUCTIONS by the daily build; this upgrades
    deals cached before that. The cache is saved after every batch, so an
    interrupted run resumes where it stopped. Do not run it beside
    ffbridge_all.bat: both rewrite the same cache file.
    """
    from concurrent.futures import ProcessPoolExecutor

    from tqdm import tqdm

    if workers < 1 or batch_deals < 1:
        raise ValueError("workers and batch_deals must be at least 1")
    cache_path = pathlib.Path(cache_path)
    cache = load_hrs_cache(cache_path)
    if cache is None:
        raise FileNotFoundError(f"hand-records cache not found: {cache_path}")
    todo = (
        cache.filter(
            pl.col("Probs_Trials").is_null() | (pl.col("Probs_Trials") < sd_productions)
        )
        .select("PBN", "Dealer", "Vul")
        .unique(subset=["PBN"], maintain_order=True)
    )
    if limit is not None:
        todo = todo.head(limit)
    _ff_lib, augment_lib = _import_mlbridge()
    summary: dict[str, Any] = {"deals": todo.height, "sd_productions": sd_productions}
    if todo.is_empty():
        return summary
    # Each worker loads its own ddss; split the cores between them.
    previous_threads = os.environ.get("DDSS_MAX_THREADS")
    os.environ["DDSS_MAX_THREADS"] = str(max(1, (os.cpu_count() or workers) // workers))
    started = time.perf_counter()
    progress = tqdm(total=todo.height, desc="SD backfill", unit="deal", disable=not show_progress)
    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for start in range(0, todo.height, batch_deals):
                batch = todo.slice(start, batch_deals)
                part_rows = -(-batch.height // workers)
                futures = [
                    executor.submit(_estimate_sd_task, batch.slice(offset, part_rows), sd_productions)
                    for offset in range(0, batch.height, part_rows)
                ]
                parts = [future.result() for future in futures]
                parts = [part for part in parts if part is not None and not part.is_empty()]
                if parts:
                    cache = augment_lib.update_hand_records_cache(
                        cache, pl.concat(parts, how="vertical_relaxed")
                    )
                    save_hrs_cache(cache, cache_path)
                progress.update(batch.height)
    finally:
        progress.close()
        if previous_threads is None:
            os.environ.pop("DDSS_MAX_THREADS", None)
        else:
            os.environ["DDSS_MAX_THREADS"] = previous_threads
    summary["elapsed_s"] = round(time.perf_counter() - started, 1)
    summary["remaining_below"] = int(
        cache.filter(
            pl.col("Probs_Trials").is_null() | (pl.col("Probs_Trials") < sd_productions)
        )["PBN"].n_unique()
    )
    return summary


class _InlineExecutor:
    """Runs tasks in this process; same submit() surface as a process pool."""

    def __init__(self, initializer: Callable[..., None], initargs: tuple[Any, ...]) -> None:
        initializer(*initargs)

    def submit(self, fn: Callable[..., Any], *args: Any) -> Any:
        from concurrent.futures import Future

        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self) -> None:
        pass


def _read_current_fragment(
    path: pathlib.Path, need_sd_lead: bool = False
) -> pl.DataFrame | None:
    """A reusable fragment, or None to rebuild it. With ``need_sd_lead``, one
    whose scored leads have no SD_Lead_Cost (built without the option) is rebuilt."""
    if not path.is_file() or not _fragment_schema_is_current(path):
        return None
    fragment = pl.read_parquet(path, columns=list(QUALITY_BOARD_COLUMNS)).select(
        *QUALITY_BOARD_COLUMNS
    )
    if (
        need_sd_lead
        and fragment["DD_Lead_Cost"].is_not_null().any()
        and fragment["SD_Lead_Cost"].is_null().all()
    ):
        return None
    return fragment


def _solve_chunk_deals(
    deals: pl.DataFrame,
    cache: pl.DataFrame,
    executor: Any,
    *,
    workers: int,
    sd_productions: int,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """ddss DD, Par, and SD for every deal of a chunk, solved once in batches.

    Returns the updated cache, the ddss tables (PBN plus DD), and timings.
    """
    _ff_lib, augment_lib = _import_mlbridge()
    stats: dict[str, float] = {}
    pbns = deals["PBN"].unique(maintain_order=True).to_list()
    started = time.perf_counter()
    solved_dd = solve_ddss_tables(pbns)
    stats["ddss_s"] = time.perf_counter() - started
    lancelot = deals.select("PBN", *EMBEDDED_DD_COLUMNS).unique(subset=["PBN"])
    stats["lancelot_mismatches"] = float(
        lancelot.join(solved_dd, on="PBN", suffix="__ddss")
        .filter(
            pl.any_horizontal(
                [
                    pl.col(column).cast(pl.Int64) != pl.col(f"{column}__ddss")
                    for column in EMBEDDED_DD_COLUMNS
                ]
            )
        )
        .height
    )
    dd_frame = deals.drop(*EMBEDDED_DD_COLUMNS).join(solved_dd, on="PBN", how="left")
    started = time.perf_counter()
    cache, dd_added = _upsert_dd_par_into_cache(dd_frame, cache, augment_lib)
    stats["par_s"] = time.perf_counter() - started
    stats["dd_par_rows"] = float(dd_added)
    missing_sd = set(pbns) - _cached_sd_pbns(cache)
    stats["sd_deals"] = float(len(missing_sd))
    started = time.perf_counter()
    if missing_sd:
        todo = (
            dd_frame.filter(pl.col("PBN").is_in(sorted(missing_sd)))
            .select("PBN", "Dealer", "Vul")
            .unique(subset=["PBN"], maintain_order=True)
        )
        part_rows = max(200, -(-todo.height // max(1, workers)))
        futures = [
            executor.submit(_estimate_sd_task, todo.slice(start, part_rows), sd_productions)
            for start in range(0, todo.height, part_rows)
        ]
        sd_parts = [future.result() for future in futures]
        sd_parts = [part for part in sd_parts if part is not None and not part.is_empty()]
        if sd_parts:
            cache = augment_lib.update_hand_records_cache(
                cache, pl.concat(sd_parts, how="vertical_relaxed")
            )
    stats["sd_s"] = time.perf_counter() - started
    return cache, solved_dd, stats


def build_historical_fragments(
    report: AuditReport,
    output_dir: pathlib.Path,
    session_dates: pl.DataFrame,
    *,
    show_progress: bool = True,
    known_unsupported: Mapping[str, str] | None = None,
    workers: int = 1,
    chunk_sessions: int = 128,
    sd_productions: int = SD_PRODUCTIONS,
    session_hook: SessionHook | None = None,
    sd_lead_samples: int = 0,
    sd_lead_dir: pathlib.Path | None = None,
    suitc: bool = False,
) -> tuple[list[pl.DataFrame], int, list[dict[str, str]]]:
    """Quality fragments for every complete session outside the training parquet.

    Existing fragments are reused and ``known_unsupported`` sessions are not
    reloaded. The rest go in chunks: workers load and convert each session,
    every new deal of the chunk is solved once (ddss DD, Par, SD) and the
    hand-records cache is saved once, then workers augment the sessions from
    a slice of the cache, write fragments, and call ``session_hook`` with the
    augmented frame. The hook must be picklable when ``workers > 1``.

    ``sd_lead_samples`` > 0 adds the SD lead score (positions cached in
    ``sd_lead_dir``); fragments built without it are rebuilt. ``suitc`` adds
    the SuitC columns to the augmented frame the hook gets (Club fragments);
    quality fragments do not store them, so it never forces a rebuild.
    """
    if sd_lead_samples > 0 and sd_lead_dir is None:
        raise ValueError("SD lead samples need an SD lead cache directory")
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from tqdm import tqdm

    known_unsupported = known_unsupported or {}
    source_dir = pathlib.Path(report.source_dir)
    candidates = [
        session for session in report.sessions if not session.in_training and session.complete
    ]
    fragment_dir = pathlib.Path(output_dir) / FRAGMENT_DIRNAME
    fragment_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        existing = list(
            pool.map(
                functools.partial(_read_current_fragment, need_sd_lead=sd_lead_samples > 0),
                [fragment_dir / f"{session.session_id}.parquet" for session in candidates],
            )
        )
    fragments = [fragment for fragment in existing if fragment is not None]
    unsupported: list[dict[str, str]] = []
    todo: list[SessionAudit] = []
    for session, fragment in zip(candidates, existing):
        if fragment is not None:
            continue
        reason = known_unsupported.get(session.session_id)
        if reason is not None:
            unsupported.append({"session_id": session.session_id, "reason": reason})
        else:
            todo.append(session)
    print(
        f"[quality-builder] {len(fragments)} fragments reused "
        f"({time.perf_counter() - started:.1f}s); {len(unsupported)} known unusable "
        f"sessions skipped; {len(todo)} sessions to build",
        flush=True,
    )
    total_unmapped = 0
    if not todo:
        return fragments, total_unmapped, unsupported

    _import_mlbridge()
    cache_path = default_hrs_cache_path(source_dir)
    cache = load_hrs_cache(cache_path)
    if cache is None:
        cache = _empty_hrs_cache()
    initargs = (
        str(source_dir),
        str(fragment_dir),
        session_dates,
        session_hook,
        sd_lead_samples,
        str(sd_lead_dir) if sd_lead_dir is not None else None,
        # Each worker's SuitC runs for uncached holdings share the cores.
        max(1, (os.cpu_count() or workers) // workers) if suitc else 0,
    )
    previous_threads = os.environ.get("POLARS_MAX_THREADS")
    if workers > 1:
        os.environ["POLARS_MAX_THREADS"] = str(max(2, (os.cpu_count() or workers) // workers))
        executor: Any = ProcessPoolExecutor(
            max_workers=workers, initializer=_init_session_worker, initargs=initargs
        )
    else:
        executor = _InlineExecutor(_init_session_worker, initargs)
    progress = tqdm(
        total=len(todo),
        desc="Normalizing historical FFBridge sessions",
        disable=not show_progress,
    )
    chunks = [todo[start : start + chunk_sessions] for start in range(0, len(todo), chunk_sessions)]
    try:
        for index, chunk in enumerate(chunks, start=1):
            chunk_started = time.perf_counter()
            prepared: dict[str, tuple[pl.DataFrame, bool, pl.DataFrame | None]] = {}
            by_id = {session.session_id: session for session in chunk}
            for future in as_completed([executor.submit(_prepare_session_task, s) for s in chunk]):
                session_id, work, already, deals, unmapped, reason = future.result()
                if reason is not None:
                    unsupported.append({"session_id": session_id, "reason": reason})
                    progress.update(1)
                    continue
                prepared[session_id] = (work, already, deals)
                total_unmapped += unmapped
            prepare_s = time.perf_counter() - chunk_started

            deal_frames = [deals for _, _, deals in prepared.values() if deals is not None]
            solved_dd: pl.DataFrame | None = None
            stats: dict[str, float] = {}
            if deal_frames:
                cache, solved_dd, stats = _solve_chunk_deals(
                    pl.concat(deal_frames, how="vertical_relaxed").unique(
                        subset=["PBN", "Dealer", "Vul"], maintain_order=True
                    ),
                    cache,
                    executor,
                    workers=workers,
                    sd_productions=sd_productions,
                )
                save_hrs_cache(cache, cache_path)

            augment_started = time.perf_counter()
            futures = []
            for session_id, (work, already, deals) in prepared.items():
                cache_slice = session_dd = None
                if deals is not None and solved_dd is not None:
                    keys = deals.select("PBN").unique()
                    cache_slice = cache.join(keys, on="PBN", how="semi")
                    session_dd = solved_dd.join(keys, on="PBN", how="semi")
                futures.append(
                    executor.submit(
                        _finish_session_task,
                        by_id[session_id],
                        work,
                        already,
                        cache_slice,
                        session_dd,
                    )
                )
            prepared.clear()
            for future in as_completed(futures):
                session_id, fragment, reason = future.result()
                if reason is not None:
                    unsupported.append({"session_id": session_id, "reason": reason})
                else:
                    fragments.append(fragment)
                progress.update(1)
            print(
                f"[quality-builder] chunk {index}/{len(chunks)}: {len(chunk)} sessions in "
                f"{time.perf_counter() - chunk_started:.1f}s (prepare {prepare_s:.1f}s, "
                f"ddss {stats.get('ddss_s', 0):.1f}s, par {stats.get('par_s', 0):.1f}s for "
                f"{int(stats.get('dd_par_rows', 0))} new keys, SD {stats.get('sd_s', 0):.1f}s for "
                f"{int(stats.get('sd_deals', 0))} deals, augment "
                f"{time.perf_counter() - augment_started:.1f}s); "
                f"{int(stats.get('lancelot_mismatches', 0))} Lancelot DD tables disagreed with ddss",
                flush=True,
            )
    finally:
        progress.close()
        executor.shutdown()
        if workers > 1:
            if previous_threads is None:
                os.environ.pop("POLARS_MAX_THREADS", None)
            else:
                os.environ["POLARS_MAX_THREADS"] = previous_threads
    return fragments, total_unmapped, unsupported


def write_quality_artifacts(
    board_quality: pl.DataFrame,
    output_dir: pathlib.Path,
    *,
    cutoff: date,
    source_dir: pathlib.Path,
    audit: AuditReport,
    unmapped_seat_count: int | None = None,
    unsupported_sessions: Sequence[Mapping[str, str]] = (),
    sd_lead_samples: int = 0,
    club_results_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Write sidecars first and metadata last as the atomic completion marker.

    ``club_results_path``: the club board-results file DD_SCORE_COLUMN is joined from (read only); None or missing
    leaves the column null and bid_dd_pct empty.

    ``sd_lead_samples`` (0 = off) is recorded so --if-stale rebuilds when it changes."""
    validate_unique_board_plays(board_quality)
    started = time.perf_counter()
    board_quality = add_session_deal_mismatch(board_quality)
    board_quality = attach_dd_scores(board_quality, club_results_path)
    deal_mismatch_rows = int(board_quality[DEAL_MISMATCH_COLUMN].sum())
    print(
        f"[quality-builder] deal check: {deal_mismatch_rows} of {board_quality.height} rows "
        f"in {board_quality.filter(pl.col(DEAL_MISMATCH_COLUMN))['session_id'].n_unique()} "
        f"sessions don't match the official deal ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    player_quality = build_player_sidecar(board_quality)
    pair_quality = build_pair_sidecar(board_quality)
    output_dir = pathlib.Path(output_dir)
    board_path = output_dir / BOARD_FILENAME
    player_path = output_dir / PLAYER_FILENAME
    pair_path = output_dir / PAIR_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    _atomic_write_parquet(board_quality, board_path)
    _atomic_write_parquet(player_quality, player_path)
    _atomic_write_parquet(pair_quality, pair_path)
    authoritative_unmapped = sum(
        board_quality[f"Player_ID_{seat}"].null_count() for seat in SEATS
    )
    # Raw unmapped seats can exceed output nulls: identity mapping fills some
    # IDs, and rows with no usable identity are dropped before this write.
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": str(pathlib.Path(source_dir)),
        "cutoff": cutoff.isoformat(),
        "board_rows": board_quality.height,
        "deal_mismatch_rows": deal_mismatch_rows,
        "player_rows": player_quality.height,
        "pair_rows": pair_quality.height,
        "unmapped_seat_count": authoritative_unmapped,
        "raw_unmapped_seat_count": unmapped_seat_count,
        "unsupported_session_count": len(unsupported_sessions),
        "unsupported_sessions": [dict(item) for item in unsupported_sessions],
        "sd_lead_samples": sd_lead_samples,
        "dd_score_rows": int(board_quality[DD_SCORE_COLUMN].is_not_null().sum()),
        "dd_score_source": str(club_results_path) if club_results_path else None,
        "metric_definitions": QUALITY_METRIC_DEFINITIONS,
        "audit_summary": audit.to_dict()["summary"],
        "files": {
            "board": board_path.name,
            "player": player_path.name,
            "pair": pair_path.name,
        },
    }
    _atomic_write_json(metadata, metadata_path)
    return metadata


def resolve_output_dir(explicit: pathlib.Path | None) -> pathlib.Path:
    if explicit is not None:
        return pathlib.Path(explicit)
    cache_root = os.environ.get("FFBRIDGE_CACHE_DIR", "").strip()
    if not cache_root:
        raise ValueError(
            "--output-dir is required when FFBRIDGE_CACHE_DIR is not set"
        )
    return pathlib.Path(cache_root) / "quality_cache"

