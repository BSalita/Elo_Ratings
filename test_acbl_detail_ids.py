"""Player and pair detail find a player whether the parquet stores ids as integers or strings."""

import datetime
import unittest

import polars as pl

import acbl_api_server as api

RATING = "Current Rating (End of Session)"


def _frame(id_dtype) -> pl.DataFrame:
    row = {
        "Date": [datetime.date(2026, 1, 1)] * 2,
        "session_id": ["s1", "s2"],
        "Pct_NS": [0.55, 0.45],
        "Elo_R_NS": [1500.0, 1501.0],
        "Elo_R_EW": [1500.0, 1499.0],
        "Elo_R_NS_Before": [1490.0, 1491.0],
        "Elo_R_EW_Before": [1490.0, 1491.0],
    }
    for offset, seat in enumerate("NESW"):
        row[f"Player_ID_{seat}"] = pl.Series([2663279 + offset, 1 + offset]).cast(id_dtype)
        row[f"Player_Name_{seat}"] = [f"P{seat}", f"Q{seat}"]
        row[f"Elo_R_{seat}"] = [1500.0, 1510.0]
        row[f"Elo_R_{seat}_Before"] = [1490.0, 1500.0]
    return pl.DataFrame(row)


class DetailIdTypeTests(unittest.TestCase):
    def test_integer_and_string_ids(self) -> None:
        for dtype in (pl.Int32, pl.Int64, pl.Utf8):
            df = _frame(dtype)
            player = api._build_player_detail(df, "2663279", RATING, "club")
            self.assertEqual(player.height, 1, dtype)
            self.assertEqual(player["Seat"].to_list(), ["N"])
            self.assertEqual(api._build_pair_detail(df, "2663279-2663281", RATING, "club").height, 1, dtype)
            self.assertEqual(api._build_pair_detail(df, "2663282-2663280", RATING, "club").height, 1, dtype)
            self.assertEqual(api._build_player_detail(df, "9999999", RATING, "club").height, 0, dtype)


if __name__ == "__main__":
    unittest.main()
