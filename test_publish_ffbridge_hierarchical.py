import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import polars as pl

import publish_ffbridge_hierarchical as publisher

SEATS = ("N", "E", "S", "W")
RESULT_COLUMNS = ("Board", "_result_row_id", "Section_Name", "Tricks", "DD_Tricks", *(f"Player_ID_{s}" for s in SEATS), "session_id")
# The archive on the live site when a new column came: the layout file names Deal_Mismatch, older copies lack it.
OLD_MAPPING = {
    **{name: {"table": "results", "storage_column": name, "field": None} for name in RESULT_COLUMNS},
    "PBN": {"table": "boards", "storage_column": "deal", "field": "PBN"},
}
MAPPING = {**OLD_MAPPING, "Deal_Mismatch": {"table": "results", "storage_column": "Deal_Mismatch", "field": None}}


def _club(name: str, tables: int = 1) -> list[tuple[str, ...]]:
    """One lineup (N, E, S, W) per table of a club; the pairs meet each other, so they are one club."""
    return [(f"{name}n0", f"{name}e{t}", f"{name}s0", f"{name}w{t}") for t in range(tables)]


def _row(
    session_id: str, revision: str, archived_at: str, layout: int = publisher.EXPECTED_LAYOUT_VERSION,
    lineups: list[tuple[str, ...]] | None = None, columns: tuple[str, ...] = tuple(MAPPING),
) -> dict:
    relative = f"fragments/year=2026/session_id={session_id}/layout_version={layout}/revision={revision}"
    lineups = lineups or _club("a")
    return {
        "session_id": session_id,
        "revision": revision,
        "Date": date(2026, 10, 1),
        "year": 2026,
        "series_id": None,
        "archived_at": archived_at,
        "board_rows": 1,
        "result_rows": len(lineups),
        "boards_path": f"{relative}/boards.parquet",
        "results_path": f"{relative}/results.parquet",
        "_lineups": lineups,
        "_columns": columns,
    }


def _write_archive(root: Path, rows: list[dict], mapping: dict = MAPPING) -> None:
    manifest = []
    for row in rows:
        row = dict(row)
        lineups, columns = row.pop("_lineups"), row.pop("_columns")
        manifest.append(row)
        folder = (root / row["results_path"]).parent
        folder.mkdir(parents=True, exist_ok=True)
        results = pl.DataFrame(
            {
                "session_id": row["session_id"], "Board": 1, "Section_Name": "A", "Tricks": 9, "DD_Tricks": 9, "Deal_Mismatch": False,
                **{f"Player_ID_{seat}": [lineup[i] for lineup in lineups] for i, seat in enumerate(SEATS)},
            }
        ).with_row_index("_result_row_id")
        results.select(c for c in results.columns if c in columns).write_parquet(root / row["results_path"])
        pl.DataFrame({"session_id": [row["session_id"]], "Board": [1], "deal": [{"PBN": "N:..."}]}).write_parquet(root / row["boards_path"])
    pl.DataFrame(manifest, schema_overrides={"series_id": pl.String}).write_parquet(root / "manifest.parquet")
    (root / "metadata.json").write_text(
        json.dumps({"layout_version": publisher.EXPECTED_LAYOUT_VERSION, "column_mapping": mapping}), encoding="utf-8"
    )


def _files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


class PublishTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.destination = Path(folder.name) / "source", Path(folder.name) / "destination"
        self.addCleanup(setattr, publisher, "SETTLE_SECONDS", publisher.SETTLE_SECONDS)
        publisher.SETTLE_SECONDS = 0

    def publish(self, **options):
        return publisher.publish(self.source, self.destination, workers=1, **options)

    def published(self) -> dict[str, str]:
        manifest = pl.read_parquet(self.destination / "manifest.parquet")
        self.assertEqual(manifest["session_id"].n_unique(), manifest.height)
        return dict(manifest.select("session_id", "revision").rows())

    def open(self, session_id: str, columns: tuple[str, ...] = ("PBN", "Tricks", "Deal_Mismatch")) -> pl.DataFrame:
        """As the postmortem service opens a game."""
        return publisher._postmortem_module().normalized_player_report(
            self.destination, session_id=session_id, player_ids=[], columns=columns, only_player_rows=False
        )


class PublishKeepsDestinationSessionsTests(PublishTests):
    def test_sessions_the_service_added_survive_a_publish(self):
        _write_archive(self.source, [_row("1", "a", "2026-09-30T00:00:00+00:00")])
        _write_archive(
            self.destination,
            [_row("1", "old", "2026-09-01T00:00:00+00:00"), _row("394099", "live", "2026-10-17T00:00:00+00:00")],
        )

        summary = self.publish()

        self.assertEqual(self.published(), {"1": "a", "394099": "live"})
        self.assertEqual(summary["sessions"], 2)
        self.assertEqual(summary["destination_copies_kept"], ["394099"])

    def test_destination_row_without_its_fragment_fails(self):
        _write_archive(self.source, [_row("1", "a", "2026-09-30T00:00:00+00:00")])
        orphan = _row("394099", "live", "2026-10-17T00:00:00+00:00")
        _write_archive(self.destination, [orphan])
        (self.destination / orphan["results_path"]).unlink()

        with self.assertRaises(FileNotFoundError):
            self.publish()

    def test_destination_only_session_on_old_layout_fails(self):
        _write_archive(self.source, [_row("1", "a", "2026-09-30T00:00:00+00:00")])
        old = _row("394099", "live", "2026-10-17T00:00:00+00:00", layout=publisher.EXPECTED_LAYOUT_VERSION - 1)
        _write_archive(self.destination, [old])

        with self.assertRaisesRegex(ValueError, "394099"):
            self.publish()


class PublishAfterANewColumnTests(PublishTests):
    def write(self, columns=tuple(OLD_MAPPING)):
        _write_archive(self.source, [_row("1", "a", "2026-12-11T00:00:00+00:00")])
        _write_archive(
            self.destination,
            [
                _row("1", "old", "2026-11-03T00:00:00+00:00", columns=columns),
                _row("2", "live", "2026-11-12T00:00:00+00:00", columns=columns, lineups=_club("b", 3)),
            ],
            mapping=OLD_MAPPING,
        )

    def test_a_game_only_the_destination_has_still_opens(self):
        self.write()
        before = self.open("2", ("PBN", "Tricks", "Player_ID_N"))

        summary = self.publish()

        after = self.open("2", ("PBN", "Tricks", "Player_ID_N", "Deal_Mismatch"))
        self.assertTrue(after.drop("Deal_Mismatch").equals(before))
        self.assertEqual(after["Deal_Mismatch"].to_list(), [False] * 3)
        self.assertEqual(self.open("1").height, 1)
        self.assertEqual(summary["kept_copies_given_new_columns"], ["2"])
        archived = pl.read_parquet(self.destination / "manifest.parquet").filter(pl.col("session_id") == "2")["archived_at"][0]
        self.assertEqual(archived, "2026-11-12T00:00:00+00:00")

        again = self.publish()

        self.assertEqual((again["destination_copies_kept"], again["kept_copies_given_new_columns"]), (["2"], []))
        self.assertEqual(self.open("2").height, 3)

    def test_a_column_that_cannot_be_computed_stops_the_publish_before_any_change(self):
        self.write(columns=tuple(name for name in OLD_MAPPING if name != "DD_Tricks"))
        before = _files(self.destination)

        with self.assertRaisesRegex(ValueError, "session 2 lacks .*DD_Tricks"):
            self.publish()

        self.assertEqual(_files(self.destination), before)


class PublishFullerCopyTests(PublishTests):
    ours = [*_club("a", 3), *_club("b", 2)]

    def write(self, *copies: list[tuple[str, ...]], source: bool = True):
        _write_archive(self.source, [_row("1" if source else "9", "ours", "2026-12-11T00:00:00+00:00", lineups=self.ours)])
        _write_archive(
            self.destination,
            [_row("1", f"page{i}", f"2026-12-{20 + i}T00:00:00+00:00", lineups=copy) for i, copy in enumerate(copies)],
        )

    def test_a_newer_copy_of_one_club_is_replaced(self):
        self.write(_club("a", 3))
        summary = self.publish()
        self.assertEqual(self.published(), {"1": "ours"})
        self.assertEqual(summary["newer_but_smaller_copies_replaced"], {"1": "3 of 5 rows"})
        self.assertEqual(self.open("1").height, 5)

    def test_a_newer_copy_with_more_rows_but_without_a_club_is_replaced(self):
        self.write(_club("a", 7))
        summary = self.publish()
        self.assertEqual(self.published(), {"1": "ours"})
        self.assertEqual(summary["newer_but_smaller_copies_replaced"], {"1": "lacks 1 of 2 clubs"})

    def test_a_newer_copy_that_holds_no_less_stays(self):
        self.write([*self.ours, *_club("c")])
        summary = self.publish()
        self.assertEqual(self.published(), {"1": "page0"})
        self.assertEqual(summary["newer_but_smaller_copies_replaced"], {})

    def test_of_two_copies_that_only_the_destination_has_the_fuller_stays(self):
        self.write(self.ours, _club("b", 2), source=False)
        self.publish()
        self.assertEqual(self.published(), {"9": "ours", "1": "page0"})

    def test_a_dry_run_lists_the_same_and_changes_nothing(self):
        self.write(_club("a", 3))
        before = _files(self.destination)
        listed = self.publish(dry_run=True)
        self.assertEqual(_files(self.destination), before)
        done = self.publish()
        self.assertTrue(listed.pop("dry_run"))
        self.assertFalse(done.pop("dry_run"))
        self.assertEqual(listed, done)

    def test_a_game_saved_while_the_files_are_copied_is_kept(self):
        self.write(_club("a", 3))
        copy_all = publisher._copy_all

        def copy_and_save(pairs, workers):
            copied = copy_all(pairs, workers)
            if not list(self.destination.glob("fragments/*/session_id=5")):
                rows = [_row("1", "page0", "2026-12-20T00:00:00+00:00", lineups=_club("a", 3)), _row("5", "new", "2026-12-23T00:00:00+00:00")]
                _write_archive(self.destination, rows)
            return copied

        publisher._copy_all = copy_and_save
        self.addCleanup(setattr, publisher, "_copy_all", copy_all)
        self.publish()
        self.assertEqual(self.published(), {"1": "ours", "5": "new"})

    def test_a_club_that_only_the_replaced_copy_holds_is_named(self):
        for archived in ("2026-12-20T00:00:00+00:00", "2026-12-01T00:00:00+00:00"):
            with self.subTest(archived=archived):
                self.write(_club("late", 2))
                _write_archive(self.destination, [_row("1", "page0", archived, lineups=_club("late", 2))])
                listed = self.publish(dry_run=True)["clubs_only_in_a_replaced_copy"]
                self.assertEqual((listed, self.publish()["clubs_only_in_a_replaced_copy"]), ({"1": 1}, {"1": 1}))
                self.assertEqual(self.published(), {"1": "ours"})

    def test_a_replaced_copy_whose_club_we_hold_is_not_named(self):
        self.write(_club("a", 3))
        self.assertEqual(self.publish()["clubs_only_in_a_replaced_copy"], {})


class PublishWhileTheServiceSavesTests(PublishTests):
    """The service adds a game to the list with its own code, while the publish runs."""

    def setUp(self):
        super().setUp()
        _write_archive(self.source, [_row("1", "ours", "2026-12-11T00:00:00+00:00")])
        self.old = _row("1", "old", "2026-11-03T00:00:00+00:00", columns=tuple(OLD_MAPPING))
        self.new = _row("5", "new", "2026-12-23T00:00:00+00:00", columns=tuple(OLD_MAPPING), lineups=_club("b", 2))
        _write_archive(self.destination, [self.old, self.new], mapping=OLD_MAPPING)
        _write_archive(self.destination, [self.old], mapping=OLD_MAPPING)  # the files of game 5 are there, its row is not

    def save(self):
        publisher._postmortem_module().commit_hierarchical_records([self.new], self.destination)

    def replace(self, name, function):
        self.addCleanup(setattr, publisher, name, getattr(publisher, name))
        setattr(publisher, name, function)

    def assert_both_open(self):
        self.assertEqual(set(self.published()), {"1", "5"})
        self.assertEqual((self.open("1").height, self.open("5").height), (1, 2))

    def test_a_game_saved_after_the_last_look_is_kept(self):
        look, looks = publisher._kept_copies, []

        def look_and_save(*args):
            found = look(*args)
            looks.append(1)
            if len(looks) == 2:
                self.save()
            return found

        self.replace("_kept_copies", look_and_save)
        self.publish()
        self.assert_both_open()

    def test_a_save_that_writes_the_old_list_back_is_repaired(self):
        module, crossed = publisher._postmortem_module(), []
        old_list = module.read_hierarchical_manifest(self.destination)
        copy = publisher._copy

        def copy_and_cross(source, destination):
            size = copy(source, destination)
            if destination == self.destination / "metadata.json" and not crossed:
                crossed.append(1)
                read = module.read_hierarchical_manifest
                module.read_hierarchical_manifest = lambda _: old_list
                try:
                    self.save()
                finally:
                    module.read_hierarchical_manifest = read
            return size

        self.replace("_copy", copy_and_cross)
        self.publish()
        self.assertTrue(crossed)
        self.assert_both_open()


if __name__ == "__main__":
    unittest.main()
