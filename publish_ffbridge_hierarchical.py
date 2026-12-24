"""Publish the production FFBridge hierarchical archive to a target directory.

Copies only what the postmortem service reads: the latest-revision
boards/results fragment for every manifest session, a manifest filtered to
those revisions, and metadata.json. Domain shards, compacted datasets,
superseded revisions, SQLite files and logs are builder artifacts and are
not published. metadata.json is written last so readers never see a layout
version without its fragments.

The postmortem service saves games to the destination too. Its copy of a game
stays when the source lacks the game, or when the copy is newer and holds no
less than the source's: a copy of one club never hides the source's copy of
all clubs. Copies that stay first get the columns the source's metadata.json
names; a copy that can't get them stops the publish before anything changes.
A game that the service saves meanwhile is kept: the list is read again until
it holds what it should. --dry-run lists all this and changes nothing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from datetime import datetime
from typing import Any

import polars as pl
from tqdm import tqdm


EXPECTED_LAYOUT_VERSION = 4
PATH_COLUMNS = ("boards_path", "results_path")
CLUB_COLUMNS = ("Section_Name", "Player_ID_N", "Player_ID_E", "Player_ID_S", "Player_ID_W")
LIST_ATTEMPTS = 5
# A save of the service that had read the old list writes it back within this time.
SETTLE_SECONDS = 2.0


def _latest(manifest: pl.DataFrame) -> pl.DataFrame:
    return (
        manifest.sort(["session_id", "archived_at", "revision"])
        .unique(subset=["session_id"], keep="last", maintain_order=True)
        .sort(["Date", "session_id"])
    )


def _same(source: pathlib.Path, destination: pathlib.Path) -> bool:
    if not destination.is_file():
        return False
    source_stat = source.stat()
    destination_stat = destination.stat()
    return (
        source_stat.st_size == destination_stat.st_size
        and destination_stat.st_mtime >= source_stat.st_mtime - 2
    )


def _copy(source: pathlib.Path, destination: pathlib.Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return source.stat().st_size


@functools.cache
def _postmortem_module() -> Any:
    """postmortem-ffbridge's ffbridge_postmortem_normalized (a sibling of this repo in src)."""
    module_dir = pathlib.Path(__file__).resolve().parent.parent / "postmortem-ffbridge"
    if not (module_dir / "ffbridge_postmortem_normalized.py").is_file():
        raise FileNotFoundError(f"ffbridge_postmortem_normalized.py not found in {module_dir}")
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    import ffbridge_postmortem_normalized

    return ffbridge_postmortem_normalized


def _missing_columns(root: pathlib.Path, row: dict[str, Any], mapping: dict[str, Any]) -> list[str]:
    """The layout's columns that a copy's files lack."""
    stored = {
        table: {
            name: {None, *(field.name for field in getattr(dtype, "fields", ()))}
            for name, dtype in pl.read_parquet_schema(root / row[f"{table}_path"]).items()
        }
        for table in ("boards", "results")
    }
    return sorted(
        column
        for column, entry in mapping.items()
        if entry["field"] not in stored[entry["table"]].get(entry["storage_column"], ())
    )


def _club_players(root: pathlib.Path, row: dict[str, Any], mapping: dict[str, Any]) -> list[set[str]]:
    """The players of each club in one copy (clubs as ffbridge_deal_check groups them)."""
    normalized = _postmortem_module()
    expressions = [normalized._mapped_expr(mapping, column) for column in CLUB_COLUMNS]
    frame = pl.read_parquet(root / row["results_path"]).select(expressions)
    players = (
        frame.with_columns(normalized.deal_check.club_ids(frame))
        .unpivot(on=CLUB_COLUMNS[1:], index="_club", value_name="player")
        .drop_nulls(["_club", "player"])
        .group_by("_club")
        .agg(pl.col("player").cast(pl.String).unique())
    )
    return [set(value) for value in players["player"].to_list()]


def _holds_less(
    copy: tuple[pathlib.Path, dict[str, Any]],
    other: tuple[pathlib.Path, dict[str, Any]],
    mapping: dict[str, Any],
) -> str | None:
    """Why ``copy`` holds less of the game than ``other``, or None."""
    rows, other_rows = copy[1]["result_rows"], other[1]["result_rows"]
    if rows < other_rows:
        return f"{rows:,} of {other_rows:,} rows"
    players = set().union(*_club_players(*copy, mapping))
    clubs = _club_players(*other, mapping)
    lacking = sum(1 for club in clubs if not club & players)
    return f"lacks {lacking} of {len(clubs)} clubs" if lacking else None


def _clubs_only_in(
    copy: tuple[pathlib.Path, dict[str, Any]],
    others: list[tuple[pathlib.Path, dict[str, Any]]],
    mapping: dict[str, Any],
) -> int:
    """How many clubs of ``copy`` have no player in ``others``."""
    players = set().union(*(club for other in others for club in _club_players(*other, mapping)))
    return sum(1 for club in _club_players(*copy, mapping) if not club & players)


def _kept_copies(
    source: pathlib.Path,
    source_latest: pl.DataFrame,
    destination: pathlib.Path,
    mapping: dict[str, Any],
    source_revisions: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    """(the service's copies that stay, {session: why its copy is replaced though newer},
    {session: clubs that only a replaced copy holds})."""
    path = destination / "manifest.parquet"
    if not path.is_file():
        return [], {}, {}
    ours = {row["session_id"]: row for row in source_latest.iter_rows(named=True)}
    kept: dict[str, dict[str, Any]] = {}
    smaller: dict[str, str] = {}
    replaced: dict[str, list[dict[str, Any]]] = {}
    copies = pl.read_parquet(path).cast(source_latest.schema).sort(["session_id", "archived_at", "revision"])
    for row in copies.iter_rows(named=True):
        session_id = row["session_id"]
        own = ours.get(session_id)
        if own is not None and (
            row["revision"] == own["revision"] or row["archived_at"] <= own["archived_at"]
        ):
            present = f"layout_version={EXPECTED_LAYOUT_VERSION}" in row["results_path"]
            if row["revision"] not in source_revisions and present and (destination / row["results_path"]).is_file():
                replaced.setdefault(session_id, []).append(row)
            continue
        if f"layout_version={EXPECTED_LAYOUT_VERSION}" not in row["results_path"]:
            raise ValueError(
                f"Session {session_id} is only in {destination}, and not in layout "
                f"v{EXPECTED_LAYOUT_VERSION}; archive it in the source first (stage 4) "
                f"or remove it from {path}"
            )
        missing = [row[column] for column in PATH_COLUMNS if not (destination / row[column]).is_file()]
        if missing:
            raise FileNotFoundError(f"Manifest fragments missing under {destination}: {missing}")
        best = (destination, kept[session_id]) if session_id in kept else (source, own)
        why = _holds_less((destination, row), best, mapping) if best[1] is not None else None
        if why is None:
            kept[session_id] = row
        else:
            smaller[session_id] = why
            replaced.setdefault(session_id, []).append(row)
    hidden = {}
    for session_id, rows in replaced.items():
        stays = (destination, kept[session_id]) if session_id in kept else (source, ours[session_id])
        if clubs := max(_clubs_only_in((destination, row), [stays], mapping) for row in rows):
            hidden[session_id] = clubs
    return list(kept.values()), {key: why for key, why in smaller.items() if key not in kept}, hidden


def _with_layout_columns(
    destination: pathlib.Path,
    kept: list[dict[str, Any]],
    mapping: dict[str, Any],
    work: pathlib.Path,
) -> list[dict[str, Any]]:
    """``kept`` with every column of the layout; new files are written to ``work`` only.

    metadata.json names one set of columns for the whole archive, and a game that
    lacks one of them can't be opened. Deal_Mismatch can be computed from the
    stored results; a copy that lacks any other column stops the publish.
    """
    normalized = _postmortem_module()
    lacking = {row["session_id"]: _missing_columns(destination, row, mapping) for row in kept}
    computable = [normalized.deal_check.DEAL_MISMATCH_COLUMN]
    refused = {key: columns for key, columns in lacking.items() if columns not in ([], computable)}
    if refused:
        listed = "; ".join(f"session {key} lacks {columns[:5]}" for key, columns in list(refused.items())[:10])
        raise ValueError(
            f"{len(refused)} games that only {destination} holds lack columns of the source's "
            f"metadata.json, and nobody could open them after a publish. Its games stay as they are. "
            f"Archive them in the source first (stage 4) or migrate them. {listed}"
        )
    rows = []
    for row in kept:
        if lacking[row["session_id"]]:
            for column in PATH_COLUMNS:
                _copy(destination / row[column], work / row[column])
            # archived_at stays the time of the results, so a later build of the source replaces them.
            upgraded, _ = normalized._add_deal_mismatch_fragment(str(work), row, mapping)
            row = {**upgraded, "archived_at": row["archived_at"]}
        rows.append(row)
    return rows


def _copy_all(pairs: list[tuple[pathlib.Path, pathlib.Path]], workers: int) -> int:
    copied_bytes = 0
    with tqdm(total=len(pairs), desc="Publishing fragments", unit="file") as progress:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_copy, s, d) for s, d in pairs]
            for future in concurrent.futures.as_completed(futures):
                copied_bytes += future.result()
                progress.update()
    return copied_bytes


def _list_bytes(destination: pathlib.Path) -> bytes | None:
    path = destination / "manifest.parquet"
    return path.read_bytes() if path.is_file() else None


def publish(source: pathlib.Path, destination: pathlib.Path, workers: int, dry_run: bool = False) -> dict:
    metadata_path = source / "metadata.json"
    manifest_path = source / "manifest.parquet"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("layout_version") != EXPECTED_LAYOUT_VERSION:
        raise ValueError(
            f"{metadata_path} is layout version {metadata.get('layout_version')!r}; "
            f"expected {EXPECTED_LAYOUT_VERSION}. Run the layout migration first."
        )
    mapping = metadata["column_mapping"]
    source_list = pl.read_parquet(manifest_path)
    source_latest = _latest(source_list)
    source_revisions = set(source_list["revision"].to_list())
    if source_latest.is_empty():
        raise ValueError(f"Empty manifest: {manifest_path}")
    with tempfile.TemporaryDirectory(prefix="publish-ffbridge-") as work_name:
        work = pathlib.Path(work_name)
        upgraded: list[dict[str, Any]] = []

        def look() -> tuple[pl.DataFrame, list[dict[str, Any]], dict[str, str], dict[str, int]]:
            """The list to publish, given what the destination holds now."""
            kept, smaller, hidden = _kept_copies(source, source_latest, destination, mapping, source_revisions)
            kept = _with_layout_columns(destination, kept, mapping, work)
            known = {row["results_path"] for row in upgraded}
            upgraded.extend(
                row for row in kept
                if row["results_path"] not in known and (work / row["results_path"]).is_file()
            )
            latest = pl.concat(
                [
                    source_latest.filter(~pl.col("session_id").is_in([row["session_id"] for row in kept])),
                    pl.DataFrame(kept, schema=source_latest.schema),
                ]
            ).sort(["Date", "session_id"])
            return latest, kept, smaller, hidden

        latest, kept, smaller, hidden = look()
        published = source_latest.filter(~pl.col("session_id").is_in([row["session_id"] for row in kept]))
        pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
        missing: list[str] = []
        for row in published.iter_rows(named=True):
            for column in PATH_COLUMNS:
                relative = str(row[column])
                if f"layout_version={EXPECTED_LAYOUT_VERSION}" not in relative:
                    raise ValueError(f"Fragment is not layout v{EXPECTED_LAYOUT_VERSION}: {relative}")
                if not (source / relative).is_file():
                    missing.append(relative)
                pairs.append((source / relative, destination / relative))
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} manifest fragments missing under {source}; first: {missing[:3]}"
            )
        pending = [(s, d) for s, d in pairs if not _same(s, d)]
        if dry_run:
            copied_bytes = sum(s.stat().st_size for s, _ in pending)
        else:
            copied_bytes = _copy_all(pending, workers)
            for _ in range(LIST_ATTEMPTS):
                # The service may have saved a game since the last look: look again.
                seen = _list_bytes(destination)
                latest, kept, now_smaller, now_hidden = look()
                smaller, hidden = {**smaller, **now_smaller}, {**hidden, **now_hidden}
                _copy_all([(work / row[c], destination / row[c]) for row in upgraded for c in PATH_COLUMNS], workers)
                destination.mkdir(parents=True, exist_ok=True)
                temporary = destination / f".manifest.parquet.{os.getpid()}.tmp"
                try:
                    latest.write_parquet(temporary, compression="zstd")
                    if _list_bytes(destination) != seen:
                        continue
                    os.replace(temporary, destination / "manifest.parquet")
                finally:
                    temporary.unlink(missing_ok=True)
                _copy(metadata_path, destination / "metadata.json")
                time.sleep(SETTLE_SECONDS)
                latest, kept, *_ = look()
                stored = pl.read_parquet(destination / "manifest.parquet").cast(source_latest.schema)
                if _latest(stored).equals(latest):
                    break
            else:
                raise RuntimeError(f"Games were saved in {destination} all the time; run the publish again")
        return {
            "dry_run": dry_run,
            "sessions": latest.height,
            "destination_copies_kept": sorted(row["session_id"] for row in kept),
            "kept_copies_given_new_columns": sorted(row["session_id"] for row in upgraded),
            "newer_but_smaller_copies_replaced": smaller,
            "clubs_only_in_a_replaced_copy": hidden,
            "fragments_total": len(pairs),
            "fragments_copied": len(pending),
            "gb_copied": round(copied_bytes / 1e9, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="List what would be done; change nothing.")
    args = parser.parse_args()
    started = datetime.now()
    clock = time.perf_counter()
    print(f"[publish-hierarchical] start {started:%Y-%m-%d %H:%M:%S} "
          f"{args.source} -> {args.destination}", flush=True)
    try:
        print(json.dumps(publish(args.source, args.destination, args.workers, args.dry_run), indent=2))
        return 0
    finally:
        print(f"[publish-hierarchical] end {datetime.now():%Y-%m-%d %H:%M:%S} "
              f"(elapsed {time.perf_counter() - clock:.1f}s)", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
