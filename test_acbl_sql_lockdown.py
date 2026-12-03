"""Audit 2026-12-03 S1: caller SQL on the ACBL Elo connection cannot read files or turn the lock off."""

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa

import acbl_api_server as server


class AcblSqlLockdownTests(unittest.TestCase):
    def setUp(self) -> None:
        server._reset_duckdb_connection()

    def tearDown(self) -> None:
        server._reset_duckdb_connection()

    def test_registered_tables_query_and_files_are_refused(self) -> None:
        con = server._get_db_connection()
        con.register("_full", pa.table({"a": [1, 2, 3]}))
        con.execute("CREATE TEMP VIEW self AS SELECT * FROM _full")
        self.assertEqual(con.sql("SELECT SUM(a) FROM self").fetchall()[0][0], 6)
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "secret.txt"
            secret.write_text("private", encoding="utf-8")
            for probe in (
                f"SELECT (SELECT content FROM read_text('{secret}')) FROM self",
                f"SELECT (SELECT COUNT(*) FROM glob('{tmp}/*')) FROM self",
                f"SELECT (SELECT COUNT(*) FROM read_csv('{secret}')) FROM self",
                "SET enable_external_access=true",
            ):
                with self.subTest(probe=probe[:40]):
                    with self.assertRaises(Exception):
                        con.sql(probe).fetchall()
        con.execute("DROP VIEW IF EXISTS self")
        con.unregister("_full")


if __name__ == "__main__":
    unittest.main()
