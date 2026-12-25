from __future__ import annotations

import random
import unittest
from difflib import SequenceMatcher
from unittest.mock import Mock, patch

import polars as pl

import elo_filter_common
import ffbridge_api_server
import ffbridge_report_service as reports
from ffbridge_report_service import (
    filter_results,
    report_rank_window,
    resolve_series_id,
)
from elo_ffbridge_common import dedupe_session_pair_results
from elo_filter_common import (
    acbl_date_from_for_range,
    filter_acbl_leaderboard,
    filter_ffbridge_leaderboard,
    normalize_acbl_date_range,
    stored_id_from_person,
)


class SharedFilterTests(unittest.TestCase):
    def test_acbl_date_range_aliases_current_year(self) -> None:
        self.assertEqual(normalize_acbl_date_range("current year"), "Last 1 year")
        self.assertEqual(
            normalize_acbl_date_range("Current FFBridge year"), "Last 1 year"
        )
        self.assertEqual(normalize_acbl_date_range("All time"), "All time")
        self.assertIsNone(acbl_date_from_for_range("All time"))
        self.assertRegex(acbl_date_from_for_range("current year") or "", r"^\d{4}-\d{2}-\d{2}$")

    def test_identity_lookup_ranks_full_population(self) -> None:
        self.assertEqual(report_rank_window(250, 40000), 250)
        self.assertEqual(
            report_rank_window(250, 40000, player_number="9500754"),
            40000,
        )
        self.assertEqual(
            report_rank_window(5, 40000, player_name="SALITA"),
            40000,
        )
        self.assertEqual(
            report_rank_window(5000, 2000, player_number="9500754"),
            5000,
        )

    def test_acbl_filters_name_number_and_masterpoints(self) -> None:
        source = pl.DataFrame(
            {
                "Player_Name": ["Alice Alpha", "Alice Beta", "Bob"],
                "Player_ID": ["123", "456", "789"],
                "MasterPoints": [75.0, 150.0, 75.0],
            }
        )
        actual = filter_acbl_leaderboard(
            source,
            rating_type="Players",
            player_name="Alce Alpa",
            player_number="123",
            masterpoints_range="50-100",
        )
        self.assertEqual(actual["Player_ID"].to_list(), ["123"])

    def test_pair_number_matches_whole_member_id(self) -> None:
        source = pl.DataFrame(
            {
                "Pair_Name": ["A / B", "C / D"],
                "Pair_ID": ["12-345", "123-45"],
            }
        )
        actual = filter_ffbridge_leaderboard(
            source,
            rating_type="Pairs",
            player_number="12",
        )
        self.assertEqual(actual["Pair_ID"].to_list(), ["12-345"])

    def test_ffbridge_number_matches_license_or_lancelot_alias(self) -> None:
        source = pl.DataFrame(
            {
                "Player_Name": ["Robert SALITA", "Other"],
                "Player_ID": ["597539", "111"],
            }
        )
        with patch(
            "elo_filter_common.stored_ffbridge_player_ids",
            return_value=["597539"],
        ):
            actual = filter_ffbridge_leaderboard(
                source,
                rating_type="Players",
                player_number="9500754",
            )
        self.assertEqual(actual["Player_ID"].to_list(), ["597539"])

    def test_ffbridge_pair_number_matches_classic_alias(self) -> None:
        source = pl.DataFrame(
            {
                "Pair_Name": ["Robert / Partner", "Other / Pair"],
                "Pair_ID": ["597539-111", "222-333"],
            }
        )
        with patch(
            "elo_filter_common.stored_ffbridge_player_ids",
            return_value=["597539"],
        ):
            actual = filter_ffbridge_leaderboard(
                source,
                rating_type="Pairs",
                player_number="9500754",
            )
        self.assertEqual(actual["Pair_ID"].to_list(), ["597539-111"])

    def test_stored_id_uses_classic_when_lancelot_id_collides(self) -> None:
        stored = stored_id_from_person(
            {
                "classic_person_id": "220380",
                "lancelot_person_id": "88780",
                "license_number": "2528307",
            },
            "2528307",
        )
        self.assertEqual(stored, "220380")

    def test_duplicate_lancelot_teams_keep_the_better_rank(self) -> None:
        results = [
            {
                "player1_id": "180844",
                "player2_id": "220380",
                "team_id": "14917595",
                "National_Scratch_Rank": 55,
            },
            {
                "player1_id": "220380",
                "player2_id": "180844",
                "team_id": "14883842",
                "National_Scratch_Rank": 54,
            },
            {
                "player1_id": "1",
                "player2_id": "2",
                "team_id": "9",
                "National_Scratch_Rank": 1,
            },
        ]
        kept = dedupe_session_pair_results(results)
        self.assertEqual(len(kept), 2)
        brami = next(row for row in kept if row["player1_id"] in {"180844", "220380"})
        self.assertEqual(brami["National_Scratch_Rank"], 54)
        self.assertEqual(brami["team_id"], "14883842")

    def test_a_name_search_finds_the_same_names_without_comparing_every_letter(self) -> None:
        chance = random.Random(5)
        syllables = ("an", "ber", "chris", "da", "el", "han", "jo", "lee", "mar", "ne", "son", "to", "vi", "é", "O'")
        names = [" ".join("".join(chance.choices(syllables, k=chance.randint(1, 4))) for _ in range(chance.randint(1, 5)))
                 for _ in range(1500)]
        people = pl.DataFrame({"Player_Name": names}).unique()
        compared = []

        def counted(*args):
            compared.append(args)
            return SequenceMatcher(*args)

        for query in ("jo", "johan", "marson dane", "O'elberson", "chrishan vito lee", "xyz", "é", " "):
            scores = {name: elo_filter_common.fuzzy_text_score(name, query) for name in people["Player_Name"]}
            for threshold in (0.72, 0.5, 2 / 3, 0.8, 1.0):  # 2 / 3 and 0.8 are reached exactly by some names
                with self.subTest(query=query, threshold=threshold), patch.object(elo_filter_common, "SequenceMatcher", counted):
                    found = elo_filter_common.filter_fuzzy_text(people, column="Player_Name", query=query, threshold=threshold)
                self.assertEqual(set(found["Player_Name"]), {name for name, score in scores.items() if score >= threshold or query == " "})
        compared.clear()
        with patch.object(elo_filter_common, "SequenceMatcher", counted):
            elo_filter_common.filter_fuzzy_text(people, column="Player_Name", query="xyz")
        whole_names_and_words = sum(1 + len(elo_filter_common.normalize_fuzzy_text(name).split()) for name in people["Player_Name"])
        self.assertLess(len(compared), whole_names_and_words / 2)

    def test_ffbridge_tournament_and_club_filters_are_fuzzy(self) -> None:
        source = pl.DataFrame(
            {
                "series_id": [386, 3],
                "club_name": ["Bridge Club Levallois Perret", "Other Club"],
            }
        )
        actual = filter_results(
            source,
            series_id="Octpus",
            club="Levalois Peret",
        )
        self.assertEqual(resolve_series_id("Octpus"), 386)
        self.assertEqual(actual.height, 1)

    CLUBS = ["Bridge Club De Grenoble", "BRIDGE CLUB DE GRENOBLÉ", "Bridge Club De Grasse", "Bridge Club De Granville",
             "Grenoble Nord Bridge", "Bridge Club De Grenoble Sud", "Aix Set"]

    def _clubs(self, query: str, **filters) -> set[str]:
        source = pl.DataFrame({"club_name": self.CLUBS, "series_id": [3, 3, 386, 386, 386, 386, 386]})
        return set(filter_results(source, club=query, **filters)["club_name"])

    def test_a_clubs_own_name_brings_no_other_club(self) -> None:
        self.assertEqual(self._clubs("Bridge Club De Grenoble"), set(self.CLUBS[:2]))
        self.assertEqual(self._clubs("bridge club de grasse"), {"Bridge Club De Grasse"})

    def test_a_part_of_the_name_brings_every_club_with_it(self) -> None:
        self.assertEqual(self._clubs("grenoble"), {name for name in self.CLUBS if "gren" in name.lower()})

    def test_a_typing_mistake_brings_the_most_similar_club(self) -> None:
        self.assertEqual(self._clubs("Bridge Club De Grase"), {"Bridge Club De Grasse"})
        self.assertEqual(self._clubs("Tennis Paris"), set())
        self.assertEqual(self._clubs("Bridge Club De Gap"), set())  # a club that is not in the list

    def test_a_club_without_games_in_the_series_is_not_replaced(self) -> None:
        self.assertEqual(self._clubs("Bridge Club De Grenoble", series_id=386), set())

    def test_the_answer_says_which_clubs_were_taken(self) -> None:
        source = pl.DataFrame({"club_name": self.CLUBS})
        self.assertEqual(reports.club_note(source, "Bridge Club De Grase"),
                         {"match": "similar", "count": 1, "clubs": ["Bridge Club De Grasse"]})
        self.assertEqual(reports.club_note(source, "grenoble", most=1),
                         {"match": "part", "count": 4, "clubs": ["BRIDGE CLUB DE GRENOBLÉ"]})
        self.assertIsNone(reports.club_note(source, None))

    def test_ffbridge_numeric_club_filters_on_club_code(self) -> None:
        source = pl.DataFrame(
            {
                "club_code": ["5802079", "05802079", "5802080"],
                "club_name": ["Bridge Club Levallois Perret"] * 2 + ["Other Club"],
            }
        )
        self.assertEqual(filter_results(source, club="5802079").height, 2)
        self.assertEqual(filter_results(source, club="05802079").height, 2)
        with self.assertRaisesRegex(ValueError, "club_code"):
            filter_results(source.drop("club_code"), club="5802079")

    def test_tournament_name_filters_apply_to_result_rows(self) -> None:
        source = pl.DataFrame(
            {
                "tournament_name": [
                    "Simultané Octopus - 12 Janvier",
                    "Rondes de France",
                ],
                "club_name": [
                    "Bridge Club Levallois Perret",
                    "Bridge Club Levallois Perret",
                ],
            }
        )
        contains = filter_results(
            source,
            tournament_contains="simultane octopus",
            club="Levalois Peret",
        )
        exact = filter_results(
            source,
            tournament="Rondes de France",
        )
        self.assertEqual(contains.height, 1)
        self.assertEqual(exact["tournament_name"].to_list(), ["Rondes de France"])


class FirstPartyApiBoundaryTests(unittest.TestCase):
    @patch("ffbridge_api_server.reports.dataset_info")
    def test_ffbridge_health_is_liveness_only(self, dataset_info: Mock) -> None:
        response = ffbridge_api_server.health()
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["api_version"], ffbridge_api_server.app.version)
        dataset_info.assert_not_called()

    @patch("ffbridge_api_server.reports.dataset_info")
    def test_ffbridge_dataset_info_exposes_best_effort_link_policy(
        self,
        dataset_info: Mock,
    ) -> None:
        dataset_info.return_value = {
            "dataset_schema_version": 11,
            "dataset_cache_key": "elo_full_v11_test",
            "results_link_policy": "best_effort",
            "quality_metric_definitions": {"filter_scope": "test"},
        }
        response = ffbridge_api_server.dataset_info(api_backend=None)
        self.assertEqual(response["results_link_policy"], "best_effort")
        self.assertEqual(
            response["quality_metric_definitions"], {"filter_scope": "test"}
        )

    @patch("ffbridge_api_server.reports.run_leaderboard_report")
    def test_ffbridge_api_delegates_to_shared_report_service(
        self,
        run_report: Mock,
    ) -> None:
        run_report.return_value = {"rows": []}
        ffbridge_api_server.leaderboard_report(
            rating_type="Pairs",
            score="Handicap",
            top_n=100,
            min_games=4,
            prior_sessions=50,
            api_backend="classic",
            series_id="10",
            tournament_name=None,
            tournament=None,
            tournament_contains=None,
            club="Octopus Club",
            player_name="Alice",
            player_number="123",
            date_range="Current FFBridge year",
            date_from=None,
            date_to=None,
        )
        self.assertEqual(run_report.call_args.kwargs["rating"], "Pairs")
        self.assertEqual(run_report.call_args.kwargs["series_id"], "10")
        self.assertEqual(run_report.call_args.kwargs["player_number"], "123")


class PlayerHistorySqlApiTests(unittest.TestCase):
    def test_sql_body_treats_blank_player_id_as_field_wide(self) -> None:
        omitted = ffbridge_api_server.PlayerHistorySqlBody(sql="SELECT 1")
        blank = ffbridge_api_server.PlayerHistorySqlBody(sql="SELECT 1", player_id="")
        null = ffbridge_api_server.PlayerHistorySqlBody(sql="SELECT 1", player_id=None)
        self.assertIsNone(omitted.player_id)
        self.assertIsNone(blank.player_id)
        self.assertIsNone(null.player_id)
        with self.assertRaises(Exception):
            ffbridge_api_server.PlayerHistorySqlBody(sql="SELECT 1", player_id="abc")

    def test_sql_route_accepts_omitted_blank_and_null_player_id(self) -> None:
        stub = {"player_id": "", "rows": [{"pair_name": "A – B"}], "score": "Scratch"}
        with patch.object(
            ffbridge_api_server.reports,
            "run_player_history_sql",
            return_value=stub,
        ) as run:
            for raw in (
                {"sql": "SELECT pair_name FROM self LIMIT 1"},
                {"sql": "SELECT pair_name FROM self LIMIT 1", "player_id": ""},
                {"sql": "SELECT pair_name FROM self LIMIT 1", "player_id": None},
            ):
                body = ffbridge_api_server.PlayerHistorySqlBody.model_validate(raw)
                result = ffbridge_api_server.player_history_sql(body)
                self.assertEqual(result["rows"][0]["pair_name"], "A – B")
        self.assertEqual(run.call_count, 3)
        for call in run.call_args_list:
            self.assertIsNone(call.kwargs["player_id"])


if __name__ == "__main__":
    unittest.main()
