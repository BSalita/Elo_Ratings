"""The ACBL page itself, run by Streamlit's test runner: what it asks the service for."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import polars as pl
from streamlit.testing.v1 import AppTest

import acbl_api_server
import streamlit_app_acbl_elo_ratings as app


def _page() -> None:
    import streamlit_app_acbl_elo_ratings

    streamlit_app_acbl_elo_ratings.main()


class AcblPageTests(unittest.TestCase):
    """The service is replaced by a stand-in that notes the questions and answers with one row."""

    def setUp(self) -> None:
        self.asked: list[dict] = []
        self.rows = [{"Player_Elo_Rank": 1153, "Player_ID": "1234567", "Player_Name": "Ann Example", "MasterPoints": 612}]

        def answer(**question):
            self.asked.append(question)
            return pl.DataFrame(self.rows), {"rows": self.rows, "pool": {"mean": 0.0, "sd": 1.0, "players": 57365}}

        for patched in (patch.object(app, "_fetch_remote_report_table", answer),
                        patch.dict("os.environ", {"ACBL_API_BASE_URL": "http://127.0.0.1:1"})):
            patched.start()
            self.addCleanup(patched.stop)

    def _open(self, **link) -> AppTest:
        page = AppTest.from_function(_page, default_timeout=120)
        for name, value in link.items():
            page.query_params[name] = value
        page.run()
        self.assertEqual([error.value for error in page.exception], [])
        return page

    def test_the_service_looks_for_a_player_among_all(self) -> None:
        page = self._open()
        self.assertEqual(len(self.asked), 1)
        page.text_input(key="acbl_player_query").set_value("1234567").run()
        self.assertEqual(self.asked[-1].get("player_number"), "1234567")
        self.assertIsNone(self.asked[-1]["min_skill_z"])  # a player below the skill gate is found, too
        note = next(box.value for box in page.info if "match" in box.value)
        self.assertIn("among all 57,365 players", note)
        self.assertIn("The ranks here count all of them", note)
        page.text_input(key="acbl_player_query").set_value("Ann Exampel").run()
        self.assertEqual((self.asked[-1]["player_name"], self.asked[-1]["player_number"]), ("Ann Exampel", ""))
        # The list is still there when the search is cleared.
        page.text_input(key="acbl_player_query").set_value("").run()
        self.assertEqual(len(self.asked), 3)

    def test_the_service_picks_the_masterpoint_range_behind_the_gate(self) -> None:
        page = self._open()
        page.selectbox(key="acbl_masterpoints").set_value("500-750").run()
        self.assertEqual(self.asked[-1].get("masterpoints_range"), "500-750")
        self.assertEqual(self.asked[-1]["min_skill_z"], 0.7)

    def test_a_search_without_a_match_says_what_to_change(self) -> None:
        self.rows = []
        page = self._open(player_number="7654321")
        self.assertEqual(self.asked[-1].get("player_number"), "7654321")
        self.assertTrue(any("No match among all 57,365 players" in box.value for box in page.info))

    def test_each_event_type_has_its_own_skill_gate(self) -> None:
        page = self._open()
        self.assertEqual(self.asked[-1]["min_skill_z"], 0.7)
        page.radio(key="event_type").set_value("Tournament").run()
        self.assertEqual(self.asked[-1]["min_skill_z"], 0.0)
        page.slider(key="acbl_min_skill_z_tournament").set_value(0.4).run()
        page.radio(key="event_type").set_value("Club").run()
        self.assertEqual(self.asked[-1]["min_skill_z"], 0.7)
        page.radio(key="event_type").set_value("Tournament").run()
        self.assertEqual(self.asked[-1]["min_skill_z"], 0.4)

    def test_every_offered_rating_is_in_the_files(self) -> None:
        for rating_type in ("Players", "Pairs"):
            page = self._open(rating=rating_type)
            offered = page.selectbox(key="elo_rating_type").options
            self.assertEqual(len(offered), 4)
            for rating in offered:
                self.assertTrue(acbl_api_server.get_elo_column_names(rating)["pair_ns"].startswith("Elo_R_NS"))

    def test_a_query_answer_without_all_rows_says_so(self) -> None:
        page = self._open()
        page.session_state["show_sql_query"] = page.session_state["enable_custom_queries"] = True
        page.run()
        for truncated in (False, True):
            with patch.object(app, "_fetch_remote_sql", return_value=(pl.DataFrame({"n": [1]}), "SELECT", truncated)):
                page.text_input(key="sql_query_text_input").set_value(f"SELECT {int(truncated)} AS n FROM self").run()
            self.assertEqual([error.value for error in page.exception], [])
            self.assertEqual(any("has more rows" in box.value for box in page.warning), truncated)

    def test_the_link_opens_the_same_gate(self) -> None:
        for event, gate in (("Club", 0.7), ("Club", 0.0), ("Tournament", 0.7), ("Tournament", 0.0)):
            page = self._open(event=event)
            kind = event.lower()
            page.slider(key=f"acbl_min_skill_z_{kind}").set_value(gate).run()
            link = {name: value[0] if isinstance(value, list) else value for name, value in page.query_params.items()}
            self._open(**{"event": event, **link})
            self.assertEqual((event, self.asked[-1]["min_skill_z"]), (event, gate))


class SearchRequestTests(unittest.TestCase):
    def test_the_search_goes_to_the_service(self) -> None:
        question = dict(
            club_or_tournament="Club", rating_type="Players", top_n=250, min_sessions=30, rating_method="Latest",
            moving_avg_days=10, elo_rating_type="Current Rating (End of Session)", date_from=None, online_filter="All",
            prior_sessions=50,
        )
        with patch.object(app, "_acbl_api_base_url", return_value="http://127.0.0.1:1"), \
             patch.object(app.requests, "get") as get:
            get.return_value.json.return_value = {"rows": []}
            app._fetch_remote_report_table(**question)
            self.assertNotIn("masterpoints_range", get.call_args.kwargs["params"])
            app._fetch_remote_report_table(**question, player_name="ann", player_number="", masterpoints_range="0-5")
        params = get.call_args.kwargs["params"]
        self.assertEqual((params["player_name"], params["masterpoints_range"]), ("ann", "0-5"))
        self.assertNotIn("player_number", params)
        self.assertNotEqual(app._acbl_report_fetch_signature(**question),
                            app._acbl_report_fetch_signature(**question, player_name="ann"))


if __name__ == "__main__":
    unittest.main()
