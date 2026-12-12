"""Off-system calls: calls by a Brill entrant far outside the system of the Brill
daily (GIB-BBO 2/1, the robots' card), and what they score.

Every Brill entrant sits South beside three GIB-BBO robots, so the robots read
South's calls as GIB's 2/1. A call is flagged only when the hand is clearly
outside what that call shows: each rule's bound is the system range (from the
morty-book GIB edition's rule tables, book/chapters/01-openings.md and its
response chapters, which match BBO's GIB card) widened by a margin, so a
borderline judgment (a 14-count 1NT, a 5-card weak two in third seat) is never
flagged. Only South's own calls are checked, in positions whose meaning is not
in doubt: an opening (or a pass in opening position), the first response to
North's uncontested opening, and a 1NT overcall directly over East's one-level
suit opening.

Boards of the "Declare only" and "Defend only" series are left out: there the
robots bid for the entrant (every table has the same auction).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import polars as pl

SEATS = "NESW"
SUITS = "SHDC"
_HCP = {"A": 4, "K": 3, "Q": 2, "J": 1}
# Event series where the entrant does not bid (Brill's robots bid every table alike).
NOT_BID_BY_ENTRANT = ("Daily IMP - Declare only", "Daily IMP - Defend only")


@dataclass(frozen=True)
class Hand:
    hcp: int
    lengths: Dict[str, int]  # S, H, D, C
    losers: int  # losing-trick count

    @property
    def shape(self) -> str:
        return "-".join(str(self.lengths[s]) for s in SUITS)

    @property
    def sorted_lengths(self) -> List[int]:
        return sorted(self.lengths.values(), reverse=True)

    @property
    def balanced(self) -> bool:
        return self.sorted_lengths in ([4, 3, 3, 3], [4, 4, 3, 2], [5, 3, 3, 2])


def _suit_losers(cards: str) -> int:
    top = [c for c in cards if c in "AKQ"]
    n = len(cards)
    if n == 0:
        return 0
    if n == 1:
        return 0 if "A" in cards else 1
    if n == 2:
        return 2 - sum(1 for c in "AK" if c in cards)
    return 3 - len(top)


def hand_of(text: str) -> Hand:
    """'AK83.Q94.J42.T52' (spades first; ranks in any order) -> Hand."""
    suits = text.split(".")
    if len(suits) != 4:
        raise ValueError(f"Not a hand: {text!r}")
    cards = "".join(suits)
    return Hand(
        hcp=sum(_HCP.get(c, 0) for c in cards.upper()),
        lengths={s: len(cards_) for s, cards_ in zip(SUITS, suits)},
        losers=sum(_suit_losers(s.upper()) for s in suits),
    )


def hands_of(pbn: str) -> Dict[str, str]:
    """'N:n e s w' (any first seat) -> {seat: hand text}."""
    first, rest = pbn.split(":", 1)
    start = SEATS.index(first.strip().upper())
    return {SEATS[(start + i) % 4]: h for i, h in enumerate(rest.split())}


def calls_of(auction: str | Sequence[str] | None) -> List[str]:
    """'1C P 1H P' or a list -> ['1C', 'P', '1H', 'P'] (NT written N)."""
    if auction is None:
        return []
    tokens = auction.split() if isinstance(auction, str) else list(auction)
    out = []
    for token in tokens:
        token = token.upper().replace("NT", "N")
        out.append({"PASS": "P", "DBL": "X", "RDBL": "XX"}.get(token, token))
    return out


_BID_RE = re.compile(r"^([1-7])([CDHSN])$")


def _bid(call: str) -> Optional[Tuple[int, str]]:
    m = _BID_RE.match(call)
    return (int(m.group(1)), m.group(2)) if m else None


@dataclass(frozen=True)
class Flag:
    rule: str
    call: str
    text: str


# rule id -> (what the system says, what is flagged). Shown on the page and in the README.
RULES: Dict[str, Tuple[str, str]] = {
    "1NT opening": ("15-17 balanced", "13 HCP or fewer, 19 or more, or a void"),
    "2NT opening": ("20-21 balanced", "18 HCP or fewer, or 23 or more"),
    "3NT opening": ("25-27 balanced", "22 HCP or fewer without a seven-card minor (a gambling 3NT is not flagged)"),
    "2C opening": ("strong: 22+, or 17-21 with 3 losers or fewer (9 tricks)", "15 HCP or fewer with 5 losers or more"),
    "Weak two": ("2D/2H/2S: 5-11 HCP, six cards (five in third or fourth seat)",
                 "13 HCP or more (15 in fourth seat), or four cards or fewer in the suit"),
    "Three-level preempt": ("3C-3S: 3-10 HCP, seven cards (six in third or fourth seat)",
                            "13 HCP or more (15 in fourth seat), or five cards or fewer in the suit"),
    "Four-level preempt": ("4C-4S: 4-10 HCP, eight cards (in fourth seat a game opening is to make)",
                           "15 HCP or more (18 in fourth seat), or five cards or fewer in the suit"),
    "One-level opening, strong": ("22 HCP or more opens 2C", "23 HCP or more opened at the one level"),
    "One-level opening, weak": ("12+ HCP, or 10-11 with shape (rule of 20)",
                                "8 HCP or fewer (7 in third or fourth seat) and HCP + two longest suits 17 or less"),
    "Major on three cards": ("1H/1S: five cards or more (a four-card major is a style choice, not flagged)",
                             "three cards or fewer in the major"),
    "Pass with an opening": ("every 12-14 count opens", "14 HCP or more passed in opening position"),
    "Pass of partner's 1-suit": ("6+ HCP responds", "11 HCP or more passed (East passed)"),
    "Pass of partner's 1NT": ("10+ HCP goes to game, 8-9 invites", "11 HCP or more passed (East passed)"),
    "3NT over partner's 1NT": ("10-15 HCP", "6 HCP or fewer"),
    "Pass of partner's 2C": ("2C is forcing", "any pass (East passed)"),
    "1-level response": ("6+ HCP", "3 HCP or fewer (1NT or a new suit at the one level)"),
    "2-over-1 response": ("12+ HCP, game forcing", "8 HCP or fewer"),
    "1NT overcall": ("15-18 balanced, direct seat", "12 HCP or fewer, or 20 or more"),
}


def _seat_of(index: int, dealer: str) -> str:
    return SEATS[(SEATS.index(dealer) + index) % 4]


def south_flags(pbn: str, dealer: str, auction: str | Sequence[str] | None) -> List[Flag]:
    """The off-system flags of South's calls on one board (usually none)."""
    calls = calls_of(auction)
    if not calls:
        return []
    hand = hand_of(hands_of(pbn)["S"])
    hcp, lengths = hand.hcp, hand.lengths
    flags: List[Flag] = []

    def flag(rule: str, call: str, detail: str) -> None:
        flags.append(Flag(rule, call, f"{call}: {detail}; {hcp} HCP, {hand.shape} ({RULES[rule][0]})"))

    opening: Optional[Tuple[str, str]] = None  # (seat, call) of the first bid
    south_seen = False
    for i, call in enumerate(calls):
        seat = _seat_of(i, dealer)
        if seat != "S":
            if opening is None and _bid(call):
                opening = (seat, call)
            continue
        first_call = not south_seen
        south_seen = True
        previous = calls[:i]
        bid = _bid(call)
        if opening is None:
            # Opening position: everyone before South passed.
            position = i + 1  # 1st to 4th seat
            max_preempt_hcp = 15 if position == 4 else 13
            if bid:
                opening = ("S", call)
            if call == "P":
                if hcp >= 14:
                    flag("Pass with an opening", call, f"pass in seat {position} with {hcp} HCP")
            elif bid:
                level, strain = bid
                suit_len = lengths.get(strain, 0) if strain != "N" else 0
                if call == "1N" and (hcp <= 13 or hcp >= 19 or min(lengths.values()) == 0):
                    flag("1NT opening", call, f"1NT with {hcp} HCP")
                elif call == "2N" and (hcp <= 18 or hcp >= 23):
                    flag("2NT opening", call, f"2NT with {hcp} HCP")
                elif call == "3N" and hcp <= 22 and max(lengths["D"], lengths["C"]) < 7:
                    flag("3NT opening", call, f"3NT with {hcp} HCP")
                elif call == "2C" and hcp <= 15 and hand.losers >= 5:
                    flag("2C opening", call, f"2C with {hcp} HCP and {hand.losers} losers")
                elif level == 2 and strain in "DHS" and (hcp >= max_preempt_hcp or suit_len <= 4):
                    flag("Weak two", call, f"weak two with {hcp} HCP and {suit_len} cards")
                elif level == 3 and strain != "N" and (hcp >= max_preempt_hcp or suit_len <= 5):
                    flag("Three-level preempt", call, f"preempt with {hcp} HCP and {suit_len} cards")
                elif level == 4 and strain != "N" and (hcp >= (18 if position == 4 else 15) or suit_len <= 5):
                    flag("Four-level preempt", call, f"preempt with {hcp} HCP and {suit_len} cards")
                elif level == 1 and strain != "N":
                    two_longest = sum(hand.sorted_lengths[:2])
                    if hcp >= 23:
                        flag("One-level opening, strong", call, f"one-level opening with {hcp} HCP")
                    elif hcp <= (8 if position <= 2 else 7) and hcp + two_longest <= 17:
                        flag("One-level opening, weak", call, f"opening with {hcp} HCP, two longest {two_longest}")
                    elif strain in "HS" and suit_len <= 3:
                        flag("Major on three cards", call, f"1{strain} on {suit_len} cards")
            continue
        if not first_call:
            continue
        opener_seat, opener_call = opening
        opener_bid = _bid(opener_call)
        after_opening = calls[previous.index(opener_call, 0) + 1:i] if opener_call in previous else []
        if opener_seat == "N" and after_opening == ["P"] and all(c == "P" for c in previous[:previous.index(opener_call)]):
            # First response to North's opening, East passed.
            level, strain = opener_bid
            if level == 1 and strain != "N":
                if call == "P" and hcp >= 11:
                    flag("Pass of partner's 1-suit", call, f"pass of 1{strain} with {hcp} HCP")
                elif bid and hcp <= 3 and (bid == (1, "N") or (bid[0] == 1 and bid[1] != strain)):
                    flag("1-level response", call, f"response with {hcp} HCP")
                elif (bid and bid[0] == 2 and bid[1] != "N"
                      and SUITS.index(bid[1]) > SUITS.index(strain) and hcp <= 8):
                    flag("2-over-1 response", call, f"2-over-1 with {hcp} HCP")
            elif (level, strain) == (1, "N"):
                if call == "P" and hcp >= 11:
                    flag("Pass of partner's 1NT", call, f"pass of 1NT with {hcp} HCP")
                elif call == "3N" and hcp <= 6:
                    flag("3NT over partner's 1NT", call, f"3NT with {hcp} HCP")
            elif (level, strain) == (2, "C") and call == "P":
                flag("Pass of partner's 2C", call, f"pass of a forcing 2C with {hcp} HCP")
        elif (opener_seat == "E" and opener_bid[0] == 1 and opener_bid[1] != "N"
              and previous and previous[-1] == opener_call and call == "1N"
              and (hcp <= 12 or hcp >= 20)):
            flag("1NT overcall", call, f"1NT overcall with {hcp} HCP")
    return flags


# ---------------------------------------------------------------------------
# Board flags and per-entrant summary
# ---------------------------------------------------------------------------

DEVIATION_COLUMNS = ("OffSys_Rules", "OffSys_Text")


def add_deviation_flags(boards: pl.DataFrame) -> pl.DataFrame:
    """Is_Bid_By_Entrant (South's calls are the entrant's), Is_OffSys (the board has
    at least one flagged South call), OffSys_Rules and OffSys_Text (one line per flag)."""
    bid_by_entrant = (
        pl.col("Auction").is_not_null() & (pl.col("Auction") != "")
        & ~pl.col("Event_Type").is_in(list(NOT_BID_BY_ENTRANT))
    )

    def board_flags(row: dict) -> dict:
        if not row["_bid"]:
            return {"OffSys_Rules": None, "OffSys_Text": None}
        found = south_flags(row["PBN"], row["Dealer"], row["Auction"])
        if not found:
            return {"OffSys_Rules": None, "OffSys_Text": None}
        return {"OffSys_Rules": "; ".join(f.rule for f in found), "OffSys_Text": " | ".join(f.text for f in found)}

    out = boards.with_columns(bid_by_entrant.alias("_bid"))
    flags = out.select(
        pl.struct("PBN", "Dealer", "Auction", "_bid").map_elements(
            board_flags, return_dtype=pl.Struct({"OffSys_Rules": pl.String, "OffSys_Text": pl.String}),
        ).alias("_flags")
    ).unnest("_flags")
    return out.rename({"_bid": "Is_Bid_By_Entrant"}).with_columns(
        flags["OffSys_Rules"], flags["OffSys_Text"],
        flags["OffSys_Rules"].is_not_null().alias("Is_OffSys"),
    )


def _imps_expr(points: pl.Expr) -> pl.Expr:
    """Signed IMPs of a points difference (WBF table)."""
    bounds = [20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100, 1300, 1500, 1750,
              2000, 2250, 2500, 3000, 3500, 4000]
    magnitude = pl.lit(0)
    for bound in bounds:
        magnitude = magnitude + (points.abs() >= bound).cast(pl.Int32)
    return pl.when(points < 0).then(-magnitude).otherwise(magnitude)


def summary_aggregations() -> List[pl.Expr]:
    """Per-entrant aggregations over boards that carry Is_Bid_By_Entrant and Is_OffSys.

    The effect of a flagged board is its score against the field on that board (Pct_NS,
    IMP_NS, Bid_IMP_NS, IMPs against par) minus the entrant's mean on the boards they bid
    without a flag; positive means the off-system boards scored better.
    """
    bid = pl.col("Is_Bid_By_Entrant")
    dev = bid & pl.col("Is_OffSys")
    clean = bid & ~pl.col("Is_OffSys")
    par_imps = _imps_expr(pl.col("Score_NS") - pl.col("ParScore_NS")).cast(pl.Float64)

    def effect(value: pl.Expr, name: str, digits: int) -> List[pl.Expr]:
        on_dev = value.filter(dev)
        on_clean = value.filter(clean)
        diff = on_dev.mean() - on_clean.mean()
        # 95% half-width of a difference of two means.
        se = (on_dev.var() / on_dev.count() + on_clean.var() / on_clean.count()).sqrt()
        return [
            pl.when(on_dev.count() > 0).then(diff).otherwise(None).round(digits).alias(name),
            pl.when(on_dev.count() > 1).then(1.96 * se).otherwise(None).round(digits).alias(f"{name}_HW"),
        ]

    return [
        bid.sum().cast(pl.Int32).alias("Boards_Bid"),
        dev.sum().cast(pl.Int32).alias("OffSys_Boards"),
        pl.when(bid.sum() > 0).then(dev.sum() / bid.sum() * 100).otherwise(None).round(2).alias("OffSys_Per_100"),
        pl.col("Pct_NS").filter(dev).mean().round(1).alias("OffSys_Pct"),
        *effect(pl.col("Pct_NS"), "OffSys_Pct_Effect", 1),
        *effect(pl.col("IMP_NS"), "OffSys_IMP_Effect", 2),
        *effect(pl.col("Bid_IMP_NS"), "OffSys_Bid_IMP_Effect", 2),
        *effect(par_imps, "OffSys_Par_IMP_Effect", 2),
    ]


def flagged_boards(boards: pl.DataFrame, player_id: Optional[str] = None) -> pl.DataFrame:
    """Flagged boards (one player's, or everyone's), newest first, for the drill-down."""
    frame = boards.filter(pl.col("Is_OffSys"))
    if player_id is not None:
        frame = frame.filter(pl.col("Player_ID") == player_id)
    south = pl.col("PBN").map_elements(lambda p: hands_of(p)["S"], return_dtype=pl.String)
    return frame.sort("Event_Time", "Board", descending=[True, False]).select(
        "Date", "Event", "Board", "Dealer", "Vul",
        pl.col("OffSys_Rules").alias("Rule"),
        pl.col("OffSys_Text").alias("Why"),
        south.alias("South_Hand"),
        "Auction", "Contract", pl.col("Declarer_Direction").alias("Declarer"), "Score_NS", "ParScore_NS",
        pl.col("Pct_NS").round(1), pl.col("IMP_NS").round(2), pl.col("Bid_IMP_NS").round(2),
        _imps_expr(pl.col("Score_NS") - pl.col("ParScore_NS")).alias("IMPs_vs_Par"),
        "Player_Name", "Player_ID", "tournament_id",
    )
