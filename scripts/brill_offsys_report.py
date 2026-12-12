"""Off-system calls in the Brill dailies: per-entrant table, per-rule effects, robot check.

    BRILL_ELO_CACHE_DIR=... python scripts/brill_offsys_report.py [--min-games 10] [--player "Kelan"]

Reads the Brill Elo dataset (with Auction, schema 3), flags boards as the app does and
prints: the leaderboard's off-system columns for entrants with min-games events, the
pooled effect per rule (humans and robots apart), and one player's flagged boards.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from datetime import datetime

import polars as pl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import brill_deviations  # noqa: E402
import elo_brill  # noqa: E402

pl.Config.set_tbl_rows(200)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(140)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-games", type=int, default=10)
    parser.add_argument("--player", default="Kelan")
    args = parser.parse_args()
    t0 = time.time()
    print(f"Start: {datetime.now():%Y-%m-%d %H:%M:%S}  cache: {elo_brill.CACHE_DIR}")

    data = elo_brill.load_dataset()
    boards, sessions = data["boards"], data["sessions"]
    table = elo_brill.leaderboard(boards, sessions, elo_brill.elo_scale(sessions), min_games=1)
    cols = ["Elo_Rank", "Player_Name", "Type", "Games", "Elo", "Boards_Bid", "OffSys_Boards", "OffSys_Per_100",
            "OffSys_Pct", "OffSys_Pct_Effect", "OffSys_Pct_Effect_HW", "OffSys_IMP_Effect", "OffSys_IMP_Effect_HW",
            "OffSys_Bid_IMP_Effect", "OffSys_Par_IMP_Effect"]
    shown = table.filter(pl.col("Games") >= args.min_games).sort("Elo_Rank").select(cols)
    print(f"\n== Entrants with {args.min_games}+ events (Elo rank order) ==")
    print(shown)

    bid = boards.filter(pl.col("Is_Bid_By_Entrant"))
    print("\n== Rate by type ==")
    print(bid.group_by("Player_Type").agg(
        pl.len().alias("boards"), pl.col("Is_OffSys").sum().alias("flagged"),
        (pl.col("Is_OffSys").mean() * 100).round(2).alias("per_100")))

    # Per rule, pooled: flagged boards' Pct_NS and Bid_IMP_NS minus the same player's clean-board mean.
    clean = bid.filter(~pl.col("Is_OffSys")).group_by("Player_ID").agg(
        pl.col("Pct_NS").mean().alias("_pct0"), pl.col("IMP_NS").mean().alias("_imp0"),
        pl.col("Bid_IMP_NS").mean().alias("_bid0"))
    flagged = bid.filter(pl.col("Is_OffSys")).join(clean, on="Player_ID", how="left").with_columns(
        pl.col("OffSys_Rules").str.split("; ").list.first().alias("Rule"))
    per_rule = flagged.group_by("Rule", "Player_Type").agg(
        pl.len().alias("boards"),
        pl.col("Pct_NS").mean().round(1).alias("pct"),
        (pl.col("Pct_NS") - pl.col("_pct0")).mean().round(1).alias("pct_effect"),
        (pl.col("IMP_NS") - pl.col("_imp0")).mean().round(2).alias("imp_effect"),
        (pl.col("Bid_IMP_NS") - pl.col("_bid0")).mean().round(2).alias("bid_imp_effect"),
    ).sort("Player_Type", "boards", descending=[False, True])
    print("\n== By rule (first rule on the board) ==")
    print(per_rule)
    print("\n== All flagged boards pooled, by type ==")
    print(flagged.group_by("Player_Type").agg(
        pl.len().alias("boards"), pl.col("Pct_NS").mean().round(1).alias("pct"),
        (pl.col("Pct_NS") - pl.col("_pct0")).mean().round(1).alias("pct_effect"),
        (pl.col("IMP_NS") - pl.col("_imp0")).mean().round(2).alias("imp_effect"),
        (pl.col("Bid_IMP_NS") - pl.col("_bid0")).mean().round(2).alias("bid_imp_effect"),
        (pl.col("Pct_NS") >= 50).mean().round(2).alias("share_at_50_or_better")))

    needle = args.player.casefold()
    who = table.filter(pl.col("Player_Name").str.to_lowercase().str.contains(needle, literal=True))
    for row in who.iter_rows(named=True):
        print(f"\n== {row['Player_Name']} ({row['Player_ID']}) ==")
        print({c: row[c] for c in cols})
        print(elo_brill.player_offsys_boards(boards, row["Player_ID"]).select(
            "Date", "Event", "Board", "Rule", "Why", "Auction", "Contract", "Score_NS", "Pct_NS", "IMP_NS",
            "Bid_IMP_NS", "IMPs_vs_Par"))
    print(f"\nEnd: {datetime.now():%Y-%m-%d %H:%M:%S}  elapsed: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
