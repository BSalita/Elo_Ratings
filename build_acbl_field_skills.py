"""Build the ACBL field-skill sidecars (field_skills.py) next to the ACBL Elo files.

For each event type and for players and pairs, one row per entity and session with n / sum / sum of squares of each
figure (bid, decl, def, lead). The API sums the sessions a leaderboard view keeps, so the figures follow the filters
without a pass over the board table at request time (a club pass needs more memory than the API's DuckDB budget).

Run where the Elo files are built (it needs tens of GB of memory for club), after acbl_elo_ratings_create.py:

  python build_acbl_field_skills.py <dir with acbl_{club,tournament}_elo_ratings.parquet> [--temp D:/duckdb-tmp]
"""
from __future__ import annotations

import argparse
import pathlib
import time
from datetime import datetime

import duckdb

import field_skills

COLS = ["session_id", "Board", "Player_ID_N", "Player_ID_E", "Player_ID_S", "Player_ID_W", "Declarer_Direction",
        "Declarer_Pair_Direction", "DD_Score_NS", "DD_Tricks_Diff", "DD_Lead_Cost"]


def main() -> None:
    t0 = datetime.now()
    print(f"start {t0:%Y-%m-%d %H:%M:%S}", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=pathlib.Path)
    ap.add_argument("--temp", default=None, help="DuckDB spill folder (keep it off C:)")
    ap.add_argument("--memory-gb", type=int, default=120)
    ap.add_argument("--skip-existing", action="store_true", help="keep sidecars that are already written")
    a = ap.parse_args()
    for venue in ("club", "tournament"):
        src = a.data_dir / f"acbl_{venue}_elo_ratings.parquet"
        con = duckdb.connect(config={"memory_limit": f"{a.memory_gb}GB", "preserve_insertion_order": False,
                                     **({"temp_directory": a.temp} if a.temp else {})})
        names = {r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{src.as_posix()}')").fetchall()}
        cols = [c for c in COLS if c in names]
        con.execute(f"CREATE VIEW self AS SELECT {', '.join(cols)} FROM read_parquet('{src.as_posix()}')")
        for rating_type in ("Players", "Pairs"):
            t = time.perf_counter()
            out = field_skills.sidecar_path(a.data_dir, venue, rating_type)
            if a.skip_existing and out.exists():
                print(f"{venue} {rating_type}: kept {out.name}", flush=True)
                continue
            sql = field_skills.acbl_field_sql(rating_type, "DD_Lead_Cost" in cols, by_session=True)
            con.execute(f"COPY ({sql}) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out.as_posix()}')").fetchall()[0][0]
            print(f"{venue} {rating_type}: {rows:,} rows, {out.stat().st_size / 1e6:.0f} MB, "
                  f"{time.perf_counter() - t:.0f}s", flush=True)
        con.close()
    t1 = datetime.now()
    print(f"end {t1:%Y-%m-%d %H:%M:%S}, elapsed {t1 - t0}")


if __name__ == "__main__":
    main()
