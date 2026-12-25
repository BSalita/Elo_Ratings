"""One player's or pair's boards: the request takes these rows out of the full frame first, so it never
copies the whole board table (7 to 14 GB for a moment on the club frame)."""

import datetime
import unittest
from unittest.mock import patch

import polars as pl

import acbl_api_server as api

N_BOARDS = 400
ME, PARTNER, OTHER = 9000001, 9000002, 9000003


def _frame() -> pl.DataFrame:
    """Boards of strangers, and four with ME: two as North with PARTNER, one as East and one as South."""
    seats = {seat: [10 * board + offset for board in range(N_BOARDS)] for offset, seat in enumerate("NESW")}
    seats["N"][3], seats["S"][3] = ME, PARTNER
    seats["N"][4], seats["S"][4] = ME, PARTNER
    seats["E"][7], seats["W"][7] = ME, OTHER
    seats["S"][9], seats["N"][9] = ME, OTHER
    columns: dict = {
        "Date": [datetime.datetime(2026, 1, 1) + datetime.timedelta(days=board) for board in range(N_BOARDS)],
        "session_id": list(range(N_BOARDS)),
        "event_id": [1_000_000 + board for board in range(N_BOARDS)],
        "Board": [1] * N_BOARDS,
        "Pct_NS": [0.6] * N_BOARDS,
        "is_virtual_game": [False] * N_BOARDS,
        "strata_bucket": ["open"] * N_BOARDS,
        "Elo_R_NS": [1500.0] * N_BOARDS,
        "Elo_R_EW": [1500.0] * N_BOARDS,
    }
    for seat, ids in seats.items():
        columns[f"Player_ID_{seat}"] = ids
        columns[f"Player_Name_{seat}"] = [f"Player {number}" for number in ids]
        columns[f"Elo_R_{seat}"] = [1500.0] * N_BOARDS
    return pl.DataFrame(columns)


class DetailMemoryTests(unittest.TestCase):
    def _detail(self, **who) -> tuple[list[dict], int]:
        """The rows of the answer, and how many boards the request took out of the full frame."""
        frame, taken = _frame(), []
        valid_percentages = api._filter_valid_percentages_acbl

        def spy(df: pl.DataFrame) -> pl.DataFrame:
            taken.append(df.height)
            return valid_percentages(df)

        with patch.object(api, "_load_full_frame", lambda name: frame), \
                patch.object(api, "load_elo_ratings_schema_map", lambda name: frame.schema), \
                patch.object(api, "_attach_detail_awards", lambda detail, **kwargs: detail), \
                patch.object(api, "_award_note", lambda name: {}), \
                patch.object(api, "_filter_valid_percentages_acbl", spy):
            answer = api.acbl_detail(
                club_or_tournament="club", elo_rating_type="Current Rating (End of Session)", date_from=who.pop("date_from", None),
                online_filter="All", strata="All", platinum_events=False,
                **{"player_id": None, "pair_ids": None, "rating_type": "Players", **who},
            )
        return answer["rows"], taken[0]

    def test_a_player(self) -> None:
        rows, taken = self._detail(player_id=str(ME))
        self.assertEqual([(row["Session"], row["Seat"], row["Pct"]) for row in rows],
                         [(9, "S", 60.0), (7, "E", 40.0), (4, "N", 60.0), (3, "N", 60.0)])
        self.assertEqual(taken, 4)

    def test_a_player_from_a_date(self) -> None:
        rows, taken = self._detail(player_id=str(ME), date_from="2026-01-06")
        self.assertEqual([row["Session"] for row in rows], [9, 7])
        self.assertEqual(taken, 2)

    def test_a_pair_named_in_either_order(self) -> None:
        for pair in (f"{ME}-{PARTNER}", f"{PARTNER}-{ME}"):
            rows, taken = self._detail(rating_type="Pairs", pair_ids=pair)
            self.assertEqual([(row["Session"], row["Side"]) for row in rows], [(4, "NS"), (3, "NS")])
            self.assertLessEqual(taken, 4)

    def test_a_row_names_the_game_by_both_numbers_and_the_service_says_which_is_which(self) -> None:
        rows, _ = self._detail(player_id=str(ME), date_from="2026-01-09")
        self.assertEqual([(row["Session"], row["Event_ID"]) for row in rows], [(9, 1_000_009)])
        self.assertIn("``Event_ID`` the number of its results", api.acbl_detail.__doc__)
        self.assertIn("want its ``event_id``", api.acbl_sql.__doc__)

    def test_nobody(self) -> None:
        for unknown in ("9999999", "J123456"):
            self.assertEqual(self._detail(player_id=unknown), ([], 0))

    def test_a_pair_that_never_played_together(self) -> None:
        self.assertEqual(self._detail(rating_type="Pairs", pair_ids=f"{PARTNER}-{OTHER}")[0], [])
        with self.assertRaises(api.HTTPException) as refused:
            self._detail(rating_type="Pairs", pair_ids=str(ME))
        self.assertEqual(refused.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
