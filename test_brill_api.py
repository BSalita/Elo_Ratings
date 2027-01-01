"""Brill Elo API routes (brill_api) on a small synthetic dataset: the same answers elo_brill gives the page."""

from __future__ import annotations

import inspect
import json
import unittest
from unittest import mock

import polars as pl
from fastapi import HTTPException

import brill_api
import elo_brill
from test_elo_brill import _board_rows


def _dataset() -> dict:
    """Two MP events and one IMP event; ann's 1NT on board 1 of each event is her only off-system call."""
    first = _board_rows({"H:ann": [420, 100, 200], "H:bob": [-50, 100, -100], "R:bot": [170, -100, 50]},
                        declarers=["S", "W", "E"], types={"R:bot": elo_brill.ROBOT})
    second = _board_rows({"H:ann": [100, -50, 200], "H:bob": [420, 100, -100], "R:bot": [170, 100, 50]},
                         tournament_id="t2", event_time="2026-11-05T11:00:00+00:00",
                         declarers=["S", "W", "E"], types={"R:bot": elo_brill.ROBOT})
    third = _board_rows({"H:ann": [100, 50, 200], "H:bob": [-50, 100, 110], "R:bot": [170, 100, 50]},
                        tournament_id="t3abcdef99", event_time="2026-11-10T11:00:00+00:00",
                        declarers=["S", "W", "E"], types={"R:bot": elo_brill.ROBOT})
    second = second.with_columns(pl.lit("Daily MP — 2026-11-05").alias("Event"))
    third = third.with_columns(pl.lit("Daily IMP — 2026-11-10").alias("Event"), pl.lit("Daily IMP").alias("Event_Type"),
                               pl.lit("IMP").alias("Scoring"))
    boards = pl.concat([first, second, third], how="vertical")
    # Flag the 1NT for ann only.
    boards = boards.with_columns(
        (pl.col("Is_OffSys") & (pl.col("Player_ID") == "H:ann")).alias("Is_OffSys"),
        pl.when(pl.col("Player_ID") == "H:ann").then(pl.col("OffSys_Rules")).otherwise(None).alias("OffSys_Rules"),
        pl.lit("SA").alias("Lead"), pl.lit(7, dtype=pl.Int32).alias("Tricks"), pl.lit("1NS=").alias("ParContracts"),
    )
    sessions = elo_brill.rate_sessions(elo_brill.session_table(boards))
    return {"boards": boards, "sessions": sessions, "scale": elo_brill.elo_scale(sessions, min_games=1),
            "metadata": {"built_at": "2026-11-11T00:00:00+00:00", "checked_at": "2026-11-11T00:00:00+00:00",
                         "tournaments": 3, "first_date": "2026-11-01", "last_date": "2026-11-10"}}


class BrillApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _dataset()
        cls.patches = [
            mock.patch.object(brill_api, "_built_at", lambda: cls.data["metadata"]["built_at"]),
            mock.patch.object(brill_api, "_load", lambda: cls.data),
        ]
        for patch in cls.patches:
            patch.start()
        brill_api._cache.update(built_at=None, dataset=None)

    @classmethod
    def tearDownClass(cls) -> None:
        for patch in cls.patches:
            patch.stop()
        brill_api._cache.update(built_at=None, dataset=None)
        brill_api._cache["selections"].clear()

    def call(self, method: str, path: str, status: int = 200, body: dict | None = None, **params) -> dict:
        """The route's answer (or error detail) as JSON, with FastAPI's Query defaults and validation."""
        route = next(r for r in brill_api.router.routes if r.path == path and method in r.methods)
        kwargs = {}
        for name, parameter in inspect.signature(route.endpoint).parameters.items():
            if name == "body":
                kwargs[name] = brill_api.BrillSqlBody(**body)
                continue
            query = parameter.default
            value = params.get(name, query.default)
            if isinstance(value, str) and parameter.annotation in (bool, "bool"):
                value = value == "true"
            if isinstance(value, str) and parameter.annotation in (int, "int"):
                value = int(value)
            pattern = next((m.pattern for m in query.metadata if getattr(m, "pattern", None)), None)
            if pattern and value is not None and not __import__("re").match(pattern, value):
                kwargs = None
                break
            kwargs[name] = value
        try:
            if kwargs is None:
                raise HTTPException(status_code=422, detail="pattern")
            answer, code = route.endpoint(**kwargs), 200
        except HTTPException as exc:
            answer, code = {"detail": exc.detail}, exc.status_code
        self.assertEqual(code, status, answer)
        return json.loads(json.dumps(answer))

    def get(self, path: str, status: int = 200, **params) -> dict:
        return self.call("GET", path, status, **params)

    def post(self, sql: str, status: int = 200, **params) -> dict:
        return self.call("POST", "/brill/sql", status, body={"sql": sql}, **params)

    def test_dataset_info_lists_the_series(self) -> None:
        info = self.get("/brill/dataset-info")
        self.assertEqual(info["events"], 3)
        self.assertEqual((info["humans"], info["robots"]), (2, 1))
        self.assertEqual(info["event_series"][0]["event"], "Daily MP")
        self.assertIn("Off-system calls", info["rankings"])

    def test_leaderboard_matches_elo_brill(self) -> None:
        answer = self.get("/brill/leaderboard", min_games=1, exclude_psych="false")
        boards, sessions = elo_brill.rated_selection(self.data["boards"])
        expected = elo_brill.leaderboard(boards, sessions, self.data["scale"], min_games=1)
        self.assertEqual([row["Player_Name"] for row in answer["rows"]], expected["Player_Name"].to_list())
        self.assertEqual([row["Elo"] for row in answer["rows"]], expected["Elo"].to_list())
        self.assertEqual(answer["players_ranked"], 3)
        self.assertIsNone(answer["psych_excluded"])
        self.assertEqual([row["Elo_HW"] for row in answer["rows"]], expected["Elo_HW"].to_list())
        self.assertIn("Elo_HW", answer["definitions"])
        self.assertIn("ACBL_Elo_Est", answer["rows"][0])
        self.assertNotIn("Declarer_vs_Field", answer["rows"][0])        # only the ranking's columns by default

    def test_exclude_psych_moves_only_the_flagged_entrant(self) -> None:
        plain = {r["Player_Name"]: r for r in self.get("/brill/leaderboard", min_games=1, exclude_psych="false")["rows"]}
        clean = self.get("/brill/leaderboard", min_games=1)
        self.assertEqual(clean["psych_excluded"], {"boards": 3, "entrants": 1})
        clean_rows = {r["Player_Name"]: r for r in clean["rows"]}
        self.assertEqual(plain["bob"]["Elo_Raw"], clean_rows["bob"]["Elo_Raw"])
        self.assertNotEqual(plain["ann"]["Elo_Raw"], clean_rows["ann"]["Elo_Raw"])
        self.assertEqual({name: row["Boards"] for name, row in plain.items()},
                         {name: row["Boards"] for name, row in clean_rows.items()})

    def test_the_board_left_counts_as_lost_unless_told_otherwise(self) -> None:
        """bob stopped after the first board of the second event."""
        boards = self.data["boards"].filter(
            (pl.col("Player_ID") != "H:bob") | (pl.col("tournament_id") != "t2") | (pl.col("Board") == 1))
        left = {**self.data, "boards": boards, "sessions": elo_brill.rate_sessions(elo_brill.session_table(boards))}
        with mock.patch.object(brill_api, "_built_at", lambda: "left"), mock.patch.object(brill_api, "_load", lambda: left):
            lost = self.get("/brill/leaderboard", min_games=1)
            plain = self.get("/brill/leaderboard", min_games=1, board_left_lost="false")
            self.assertEqual((lost["filters"]["board_left_lost"], plain["filters"]["board_left_lost"]), (True, False))
            self.assertEqual((lost["board_left_counted"], plain["board_left_counted"]), ({"events": 1, "entrants": 1}, None))
            a, b = ({row["Player_Name"]: row for row in answer["rows"]} for answer in (lost, plain))
            self.assertEqual({name: row["Events_Left"] for name, row in a.items()}, {"ann": 0, "bob": 1, "bot": 0})
            self.assertLess(a["bob"]["Elo_Raw"], b["bob"]["Elo_Raw"])
            self.assertEqual(a["bob"]["Boards"], b["bob"]["Boards"])
            self.assertIn("Events_Left", lost["definitions"])
            for ranking in elo_brill.RANKINGS:                                     # in every ranking, not only Elo
                answer = self.get("/brill/leaderboard", min_games=1, ranking=ranking)
                self.assertEqual({r["Player_Name"]: r["Events_Left"] for r in answer["rows"]}, {"ann": 0, "bob": 1, "bot": 0})
                self.assertIn("Events_Left", answer["definitions"])
            for flag, answer in ((True, lost), (False, plain)):                    # both as the page computes them
                rated = elo_brill.rated_selection(boards, exclude_psych=True, board_left_lost=flag)
                expected = elo_brill.leaderboard(*rated, self.data["scale"], min_games=1)
                self.assertEqual([row["Elo"] for row in answer["rows"]], expected["Elo"].to_list())
            for path, what in (("/brill/player", {"player": "bob"}), ("/brill/event", {"tournament": "t2"})):
                self.assertNotEqual(self.get(path, **what), self.get(path, board_left_lost="false", **what))
            history = self.get("/brill/player", player="bob")["history"]
            self.assertEqual([(row["Boards"], row["Boards_In_Event"]) for row in history], [(3, 3), (1, 3), (3, 3)])
            sql = "SELECT Elo_Raw FROM leaderboard WHERE Player_Name = 'bob'"
            self.assertEqual([self.post(sql, min_games=1, **flag)["rows"][0]["Elo_Raw"] for flag in ({}, {"board_left_lost": "false"})],
                             [a["bob"]["Elo_Raw"], b["bob"]["Elo_Raw"]])
            self.assertNotIn("board_left_lost", self.get("/brill/offsys-boards")["filters"])   # nothing is rated there

    def test_exclude_psych_shows_the_event_as_played(self) -> None:
        def standings(exclude: str) -> list:
            answer = self.get("/brill/event", tournament="t1", exclude_psych=exclude)
            return [{k: row[k] for k in ("Pct_Rank", "Player_Name", "Boards", "Pct", "IMP", "Score")}
                    for row in answer["standings"]]
        self.assertEqual(standings("true"), standings("false"))

    def test_ranking_filters_and_columns(self) -> None:
        answer = self.get("/brill/leaderboard", ranking="Off-system calls", min_games=1, player_type="Humans")
        self.assertEqual(answer["rank_column"], "OffSys_Rank")
        self.assertEqual({r["Player_Name"] for r in answer["rows"]}, {"ann", "bob"})
        self.assertEqual(list(answer["rows"][0])[:2], ["OffSys_Rank", "Elo_Rank"])
        self.assertIn("OffSys_Per_100", answer["definitions"])
        everything = self.get("/brill/leaderboard", min_games=1, all_columns="true", top_n=1)
        self.assertEqual(len(everything["rows"]), 1)
        self.assertTrue(everything["truncated"])
        self.assertIn("Par_Rate_vs_Field", everything["rows"][0])
        self.assertEqual(self.get("/brill/leaderboard", min_games=3)["players_ranked"], 3)
        self.assertEqual(self.get("/brill/leaderboard", min_games=4)["rows"], [])

    def test_event_and_scoring_replay_their_own_events(self) -> None:
        imp = self.get("/brill/leaderboard", min_games=1, scoring="IMP")
        self.assertEqual(imp["events"], 1)
        mp = self.get("/brill/leaderboard", min_games=1, event="Daily MP")
        self.assertEqual(mp["events"], 2)
        self.assertIn("Unknown event", self.get("/brill/leaderboard", 422, event="Weekly")["detail"])
        self.get("/brill/leaderboard", 422, scoring="Teams")

    def test_date_window(self) -> None:
        answer = self.get("/brill/leaderboard", min_games=1, date_from="2026-11-04", date_to="2026-11-06")
        self.assertEqual(answer["events"], 1)
        self.assertEqual(answer["filters"]["date_from"], "2026-11-04")
        self.get("/brill/leaderboard", 422, date_from="4 Nov")

    def test_player_by_name_or_id(self) -> None:
        answer = self.get("/brill/player", player="ANN", min_games=1)
        self.assertEqual(answer["player_id"], "H:ann")
        self.assertEqual(answer["events_in_selection"], 3)
        self.assertEqual(answer["history"][0]["tournament_id"], "t3abcdef99")      # newest first
        self.assertEqual(answer["leaderboard_row"]["Player_Name"], "ann")
        self.assertEqual(self.get("/brill/player", player="R:bot")["type"], elo_brill.ROBOT)
        few = self.get("/brill/player", player="bob")           # page default min_games 10
        self.assertIsNone(few["leaderboard_row"])
        self.assertIn("fewer than min_games=10", few["note"])
        self.get("/brill/player", 404, player="nobody")

    def test_ambiguous_player_lists_the_matches(self) -> None:
        detail = self.get("/brill/player", 422, player="b")["detail"]
        self.assertIn("bob", detail)
        self.assertIn("bot", detail)

    def test_event_standings_and_boards(self) -> None:
        answer = self.get("/brill/event", tournament="t3abcdef", player="bob")
        self.assertEqual(answer["tournament_id"], "t3abcdef99")
        self.assertEqual(answer["scoring"], "IMP")
        self.assertEqual(len(answer["standings"]), 3)
        self.assertEqual([b["Board"] for b in answer["boards"]], [1, 2, 3])
        by_name = self.get("/brill/event", tournament="daily mp - 2026-11-05")
        self.assertEqual(by_name["tournament_id"], "t2")
        self.get("/brill/event", 404, tournament="t3abcdef", event="Daily MP")

    def test_offsys_boards(self) -> None:
        mine = self.get("/brill/offsys-boards", player="ann")
        self.assertEqual(mine["flagged_boards"], 3)
        self.assertEqual(mine["boards_bid"], 9)
        self.assertEqual(sum(mine["by_rule"].values()), 3)
        self.assertEqual(mine["rows"][0]["Date"], "2026-11-10")
        self.assertIn("entrant=ann", mine["rows"][0]["Postmortem_URL"])
        field = self.get("/brill/offsys-boards", limit=1, scoring="MP")
        self.assertEqual(field["flagged_boards"], 2)
        self.assertTrue(field["truncated"])
        self.assertEqual(field["rows"][0]["Player_Name"], "ann")

    def test_sql(self) -> None:
        answer = self.post("SELECT Player_Name, COUNT(*) AS n FROM self GROUP BY 1 ORDER BY 1", min_games=1)
        self.assertEqual(answer["rows"][0], {"Player_Name": "ann", "n": 9})
        joined = self.post("SELECT l.Player_Name, COUNT(*) AS events FROM leaderboard l JOIN sessions s USING (Player_ID) "
                           "GROUP BY 1 ORDER BY 1", min_games=1)
        self.assertEqual(joined["rows"][0]["events"], 3)
        limited = self.post("SELECT * FROM boards", limit=2)
        self.assertEqual((limited["row_count"], limited["truncated"]), (2, True))
        for bad in ("DROP TABLE self", "SELECT * FROM read_parquet('x')", "SELECT 1; SELECT 2", "PRAGMA version"):
            self.post(bad, 422)
        self.assertIn("SQL error", self.post("SELECT nope FROM self", 422)["detail"])

    def test_schema(self) -> None:
        answer = self.get("/brill/schema")
        names = {c["name"] for c in answer["tables"]["self"]["columns"]}
        self.assertTrue({"Pct_NS", "Is_OffSys", "Auction", "Bid_IMP_NS"} <= names)
        self.assertIn("Elo_Rank", {c["name"] for c in answer["tables"]["leaderboard"]["columns"]})
        self.assertIn("Bid_IMP_Avg", answer["definitions"])


if __name__ == "__main__":
    unittest.main()


class BrillApiShadowTests(unittest.TestCase):
    """shadow_robots: replay robots beside the entrants, real rows unchanged."""

    @classmethod
    def setUpClass(cls) -> None:
        import brill_deviations
        import brill_shadows
        from test_brill_shadows import _raw

        data = _dataset()
        raw = pl.concat([_raw([420, 100, 200], tid) for tid in ("t1", "t2", "t3abcdef99")])
        shadows = brill_deviations.add_deviation_flags(brill_shadows.shadow_boards(data["boards"], raw))
        cls.data = {**data, "shadow_boards": shadows, "shadow_robots": brill_shadows.available(raw)}
        cls.patches = [
            mock.patch.object(brill_api, "_built_at", lambda: "shadow-" + cls.data["metadata"]["built_at"]),
            mock.patch.object(brill_api, "_load", lambda: cls.data),
        ]
        for patch in cls.patches:
            patch.start()
        brill_api._cache.update(built_at=None, dataset=None)

    @classmethod
    def tearDownClass(cls) -> None:
        for patch in cls.patches:
            patch.stop()
        brill_api._cache.update(built_at=None, dataset=None)

    call = BrillApiTests.call
    get = BrillApiTests.get

    def test_leaderboard_adds_the_replay_robot_and_keeps_real_rows(self) -> None:
        plain = self.get("/brill/leaderboard", min_games="1")
        mixed = self.get("/brill/leaderboard", min_games="1", shadow_robots="MortyAI")
        real = [r for r in mixed["rows"] if not r["Player_ID"].startswith("S:")]
        self.assertEqual(json.dumps(real, sort_keys=True, default=str),
                         json.dumps(plain["rows"], sort_keys=True, default=str))
        shadow = [r for r in mixed["rows"] if r["Player_ID"] == "S:MortyAI"]
        self.assertEqual(len(shadow), 1)
        self.assertEqual(shadow[0]["Type"], "Robot (replay)")
        self.assertEqual(mixed["players_ranked"], plain["players_ranked"])
        self.assertIn("shadow_note", mixed)
        self.assertEqual(mixed["filters"]["shadow_robots"], ["Morty AI (replay)"])

    def test_player_and_event_find_the_replay_robot(self) -> None:
        answer = self.get("/brill/player", player="Morty AI (replay)", min_games="1", shadow_robots="all")
        self.assertEqual(answer["player_id"], "S:MortyAI")
        self.assertEqual(answer["events_in_selection"], 3)
        event = self.get("/brill/event", tournament="t1", player="S:MortyAI", shadow_robots="MortyAI")
        self.assertIn("Morty AI (replay)", [r["Player_Name"] for r in event["standings"]])
        self.assertEqual(len(event["boards"]), 3)
        self.assertEqual(event["field_size"], 3)

    def test_unknown_shadow_robot_is_refused(self) -> None:
        self.get("/brill/leaderboard", 422, min_games="1", shadow_robots="Nobody")
