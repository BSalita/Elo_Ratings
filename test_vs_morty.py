"""vs_morty.py and the /acbl/vs_morty routes, on synthetic boards (no real players)."""

import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

import vs_morty


def synthetic(d: Path, n_sessions: int = 40, per_session: int = 24, seed: int = 3) -> None:
    """Two players: 100001 with a 400-board partner and small partners; 100002 small."""
    rng = np.random.default_rng(seed)
    rows = []
    for player, sessions in (("100001", n_sessions), ("100002", 6)):
        for s in range(sessions):
            partner = "200001" if (player == "100001" and s < 17) else f"2000{10 + s % 4}"
            kind = "club" if s % 2 == 0 else "tournament"
            for b in range(per_session):
                his = float(rng.uniform(0, 1))
                gap = 0.02 if player == "100001" else -0.01
                cat = ["same", "opp", "m_decl", "h_decl", "both"][b % 5]
                rows.append(dict(
                    player_id=player, id=f"{kind}:{player}{s}:{b + 1}", kind=kind, session=f"{kind}:{player}{s}",
                    date=date(2025, 1, 1) + timedelta(days=s), seat="N", partner_id=partner,
                    partner_name=f"Partner {partner}", n_others=8, his_contract="4SN", his_tricks=10.0,
                    his_act=420.0, m_contract="3NN" if b % 3 else "4SN", m_auction="1S P 3S P 4S P P P",
                    m_lead="HK", act_mp=his, act_imp=0.5, his_dd_mp=0.5, m_dd_mp=0.5 + gap + (0.1 if b == 0 else 0),
                    his_dd_imp=0.0, m_dd_imp=gap * 10, his_par_imp=0.0, m_par_imp=0.0, his_cell_mp=0.5,
                    m_cell_mp=0.5, m_rp_mp=0.51, m_rp_imp=0.2, side_declares=b % 2 == 0, m_side_declares=b % 3 != 0,
                    same_contract=cat == "same", cat=cat, role=["declarer", "defender", "dummy"][b % 3],
                    field_resid=0.25 if b % 3 == 0 else -0.1, field_contracts="4SN x5, 3NN x3"))
    pl.DataFrame(rows).write_parquet(d / "vs_morty_boards.parquet")
    pl.DataFrame([
        dict(player_id="100001", name="Test One", elo=1550.0, boards=n_sessions * per_session, sessions=n_sessions,
             first_date=date(2025, 1, 1), last_date=date(2025, 3, 1), computed_at="2026-12-06T00:00:00+00:00",
             engine_sha="abc1234", served_config_md5="0" * 32, opponents="robots", method="test",
             card_play_replay=False),
        dict(player_id="100002", name="Test Two", elo=1500.0, boards=6 * per_session, sessions=6,
             first_date=date(2025, 1, 1), last_date=date(2025, 1, 6), computed_at="2026-12-06T00:00:00+00:00",
             engine_sha="abc1234", served_config_md5="0" * 32, opponents="robots", method="test",
             card_play_replay=False),
    ]).write_parquet(d / "vs_morty_players.parquet")


class VsMortyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        synthetic(self.d)
        self.players, self.boards = vs_morty.load(self.d)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_unknown_partner_boards_pool_into_others(self) -> None:
        """Boards with no recorded partner (null partner_id) go to 'Others', even past the partner threshold."""
        b = self.boards.with_columns(
            pl.when(pl.col("partner_id") == "200001").then(None).otherwise(pl.col("partner_id")).alias("partner_id"))
        out = vs_morty.summarize(self.players, b, "100001")
        self.assertEqual([r["partner_name"] for r in out["by_partner"]], ["Others"])
        self.assertEqual(out["by_partner"][0]["boards"], out["headline"]["boards"])
        self.assertIsNotNone(out["by_partner"][0]["same_contract_pct"])

    def test_boot_mean_exact_and_range(self) -> None:
        r = vs_morty.boot_mean([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"])
        self.assertAlmostEqual(r["mean"], 2.5)
        self.assertEqual(r["n"], 4)
        self.assertGreater(r["hw"], 0)
        self.assertEqual(vs_morty.boot_mean([np.nan], ["a"])["n"], 0)

    def test_headline_values(self) -> None:
        out = vs_morty.summarize(self.players, self.boards, "100001")
        h = out["headline"]
        # gap is +2 MP% on every board plus +10 on board 1 of each session
        self.assertAlmostEqual(h["bidding_gap_mp"]["mean"], 2.0 + 10 / 24, places=2)
        self.assertAlmostEqual(h["competitive_mp"]["mean"] + h["constructive_mp"]["mean"], h["bidding_gap_mp"]["mean"], places=2)
        self.assertEqual(h["boards"], 40 * 24)
        self.assertGreater(h["declarer_edge_tricks"]["mean"], 0.2)
        self.assertIsNotNone(h["bidding_gap_mp"]["hw"])
        self.assertEqual(out["stamp"]["engine_sha"], "abc1234")
        self.assertTrue(out["caveats"])

    def test_partner_table_pools_small_partners(self) -> None:
        out = vs_morty.summarize(self.players, self.boards, "100001")
        names = [p["partner_name"] for p in out["by_partner"]]
        self.assertEqual(names, ["Partner 200001", "Others"])
        self.assertEqual(sum(p["boards"] for p in out["by_partner"]), 40 * 24)

    def test_filters_and_examples(self) -> None:
        club = vs_morty.summarize(self.players, self.boards, "100001", venue="club")
        self.assertEqual(club["headline"]["boards"], 20 * 24)
        one = vs_morty.summarize(self.players, self.boards, "100001", partner="200001")
        self.assertEqual(one["headline"]["boards"], 17 * 24)
        ex = vs_morty.summarize(self.players, self.boards, "100001")["examples"]
        self.assertEqual(len(ex), 3)
        self.assertEqual(len({e["id"] for e in ex}), 3)
        self.assertIn("field_contracts", ex[0])

    def test_not_computed_and_opt_out(self) -> None:
        self.assertIsNone(vs_morty.summarize(self.players, self.boards, "999999"))
        (self.d / "vs_morty_optout.txt").write_text("# opt-out\n100001\n", encoding="utf-8")
        self.assertIsNone(vs_morty.summarize(self.players, self.boards, "100001", opted_out=vs_morty.optout_ids(self.d)))
        self.assertEqual(vs_morty.request_player(self.d, "100001", "c")["status"], "opted_out")

    def test_request_queue_limits(self) -> None:
        now = datetime(2026, 12, 6, tzinfo=timezone.utc)
        self.assertEqual(vs_morty.request_player(self.d, "100001", "c", now)["status"], "computed")
        self.assertEqual(vs_morty.request_player(self.d, "12ab", "c", now)["status"], "invalid")
        first = vs_morty.request_player(self.d, "300001", "c", now)
        self.assertEqual(first["status"], "queued")
        self.assertEqual(vs_morty.request_player(self.d, "300001", "other", now)["status"], "already_queued")
        later = now + timedelta(days=8)
        self.assertEqual(vs_morty.request_player(self.d, "300001", "c", later)["status"], "queued")
        for i in range(vs_morty.REQUEST_CLIENT_PER_DAY):
            vs_morty.request_player(self.d, f"40000{i}", "busy", now)
        self.assertEqual(vs_morty.request_player(self.d, "500001", "busy", now)["status"], "rate_limited")


class VsMortyApiTests(unittest.TestCase):
    """The route functions called directly (the repository's tests run without an HTTP client)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        synthetic(self.d)
        os.environ["VS_MORTY_DIR"] = str(self.d)
        import acbl_api_server
        self.server = acbl_api_server

    def tearDown(self) -> None:
        os.environ.pop("VS_MORTY_DIR", None)
        self.tmp.cleanup()

    def status(self, fn, *args, **kw) -> int:
        from fastapi import HTTPException
        try:
            fn(*args, **kw)
            return 200
        except HTTPException as exc:
            return exc.status_code

    def test_get(self) -> None:
        body = self.server.acbl_vs_morty(player="100001", partner=None, venue="tournament", examples=3)
        self.assertEqual(body["headline"]["boards"], 20 * 24)
        self.assertEqual(body["robot_opponent_shift_mp"], vs_morty.ROBOT_OPPONENT_SHIFT_MP)
        self.assertEqual(len(body["examples"]), 3)
        self.assertEqual(self.status(self.server.acbl_vs_morty, player="999999", partner=None, venue="all", examples=3), 404)

    def test_request_and_opt_out(self) -> None:
        req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        self.assertEqual(self.server.acbl_vs_morty_request(req, player="300001")["status"], "queued")
        self.assertEqual(self.status(self.server.acbl_vs_morty_request, req, player="x1"), 400)
        (self.d / "vs_morty_optout.txt").write_text("100002\n", encoding="utf-8")
        self.assertEqual(self.status(self.server.acbl_vs_morty, player="100002", partner=None, venue="all", examples=3), 404)
        self.assertEqual(self.status(self.server.acbl_vs_morty_request, req, player="100002"), 404)
        for i in range(vs_morty.REQUEST_CLIENT_PER_DAY - 1):    # 300001 above was the first
            self.server.acbl_vs_morty_request(req, player=f"40000{i}")
        self.assertEqual(self.status(self.server.acbl_vs_morty_request, req, player="500001"), 429)


if __name__ == "__main__":
    unittest.main()
