"""Off-system call rules (brill_deviations)."""

from __future__ import annotations

import polars as pl
import pytest

import brill_deviations as bd

# Filler hands for the other seats; only South's hand is read.
_N, _E, _W = "AKQJ.AKQ.AKQ.AKQ", "5432.432.432.432", "76.J765.J765.J65"


def _deal(south: str) -> str:
    return f"N:{_N} {_E} {south} {_W}"


def _rules(south: str, dealer: str, auction: str) -> list[str]:
    return [f.rule for f in bd.south_flags(_deal(south), dealer, auction)]


def test_hand_facts():
    hand = bd.hand_of("AK83.Q94.J42.T52")
    assert (hand.hcp, hand.shape, hand.balanced) == (10, "4-3-3-3", True)
    assert bd.hand_of("AKQJT98.A2.3.432").losers == 5  # 0 + 1 + 1 + 3
    assert bd.hands_of("E:a b c d")["S"] == "b"
    assert bd.calls_of("1NT Pass dbl 2C") == ["1N", "P", "X", "2C"]


# Kelan the kerryman's boards from the Brill dailies (2026-12-09 to 12-11), auctions from the dealer.
@pytest.mark.parametrize("south,dealer,auction,rule", [
    ("JT3.JT98.T53.J86", "S", "2C P 2D P P P", "2C opening"),                            # 3 HCP
    ("98653.T9.97.K742", "N", "P P 2C P 2N P P P", "2C opening"),                        # 3 HCP
    ("T4.AT97.QT4.AKT4", "E", "P 1N P 2C P 2H X 4H P P P", "1NT opening"),               # 13 HCP
    ("Q3.AJ.KQJT854.86", "E", "P 1N P 2H P 2S P 3C P 3N P P P", "1NT opening"),          # 13 HCP
    ("T84.K4.AQ8754.A8", "S", "1N P P 2C 2D P P 2H P P P", "1NT opening"),               # 13 HCP
    ("T8.985.J873.KT82", "N", "P P 1C X 2C 2H P 4H P P P", "One-level opening, weak"),   # 4 HCP
])
def test_kelan_examples_are_flagged(south, dealer, auction, rule):
    assert _rules(south, dealer, auction) == [rule]


@pytest.mark.parametrize("south,dealer,auction", [
    ("KJ3.AQ4.Q853.K92", "S", "1N P P P"),          # 15 HCP balanced: on the card
    ("AJ3.AQ4.Q853.K92", "S", "1N P P P"),          # 16
    ("KJ3.AQ4.Q853.Q92", "S", "1N P P P"),          # 14: an upgrade, not flagged
    ("KQJ986.43.K72.82", "W", "P 2S P P P"),        # 9 HCP weak two in second seat
    ("KQJ98.43.K72.832", "E", "P P 2S P P P"),      # five-card weak two in third seat
    ("AKQJT987.AK.3.32", "S", "2C P 2D P P P"),     # 14 HCP, 3 losers: nine tricks
    ("AKQ8.KQ94.A2.Q32", "S", "1H P 2H P P P"),     # four-card major: a style choice
    ("AKQJT987.32.3.32", "S", "4S P P P"),         # 10 HCP, eight spades: a four-level preempt
])
def test_borderline_calls_are_not_flagged(south, dealer, auction):
    assert _rules(south, dealer, auction) == []


def test_clear_calls_are_flagged():
    assert _rules("AKQJT98.A2.3.432", "S", "2C P 2D P P P") == ["2C opening"]  # 14 HCP, 5 losers: eight tricks
    assert _rules("KQ8.AKJ94.2.KJ32", "S", "P P P P") == ["Pass with an opening"]  # 17 HCP passed
    assert _rules("A8.AKJ9432.2.K32", "W", "P P P 4H P P P") == []  # 15 HCP, seven hearts, fourth seat: to make
    assert _rules("A8.AKJ9432.2.K32", "S", "4H P P P") == ["Four-level preempt"]  # the same in first seat


def test_later_calls_of_an_opener_are_not_opening_calls():
    # South opened 1D, then passed the double: not a "pass with an opening".
    assert _rules("A8.KQ.AQJ86.KJ74", "E", "P 1D X P P P") == []


def test_responses_and_overcalls():
    # North opens 1H, East passes, South passes with 12 HCP.
    assert _rules("KQ3.42.KJ83.Q972", "N", "1H P P P") == ["Pass of partner's 1-suit"]
    # A passed hand's later pass is not checked (11 HCP passed in first seat is not flagged either).
    assert _rules("KQ3.42.KJ83.Q972", "S", "P P 1H P P P") == []
    # Forcing 2C passed.
    assert _rules("5432.432.432.432", "N", "2C P P P") == ["Pass of partner's 2C"]
    # 3NT over 1NT with 4 HCP.
    assert _rules("Q32.K32.5432.432", "N", "1N P 3N P P P") == ["3NT over partner's 1NT"]
    # 2-over-1 with 6 HCP; a 1-level response with 2 HCP.
    assert _rules("432.2.KQ32.J5432", "N", "1S P 2D P") == ["2-over-1 response"]
    assert _rules("Q432.432.432.432", "N", "1H P 1S P") == ["1-level response"]
    # Direct 1NT overcall with 11 HCP.
    assert _rules("KJ3.Q42.K853.J92", "E", "1H 1N P P P") == ["1NT overcall"]


def test_add_deviation_flags_skips_series_without_entrant_bidding():
    frame = pl.DataFrame({
        "PBN": [_deal("JT3.JT98.T53.J86")] * 2, "Dealer": ["S", "S"], "Auction": ["2C P 2D P P P"] * 2,
        "Event_Type": ["Daily IMP", "Daily IMP - Defend only"],
    })
    out = bd.add_deviation_flags(frame)
    assert out["Is_Bid_By_Entrant"].to_list() == [True, False]
    assert out["Is_OffSys"].to_list() == [True, False]
    assert out["OffSys_Rules"][0] == "2C opening"
