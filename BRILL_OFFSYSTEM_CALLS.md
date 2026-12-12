# Off-system calls in the Brill Elo app

Asked for on 2026-12-12: "I see instances where his bidding deviates from the system by an extreme such as
opening 1NT with 13 HCP or opening 2C with a weak hand. Create metrics which track how often clearly wrong
bids occur and how they affect scoring." (about Kelan the kerryman, #2 on brill-elo.7nt.info).

Code: `brill_deviations.py` (rules, flags, per-entrant figures), `elo_brill.py` (Auction column, schema 3;
leaderboard columns; "Off-system calls" ranking; `player_offsys_boards`), `streamlit_app_brill_elo_ratings.py`
(ranking and the per-player "Off-system calls" drill-down), `elo_faq.py` (rule list for players),
`scripts/brill_offsys_report.py` (the summary below), tests in `test_brill_deviations.py` and `test_elo_brill.py`.

## What is flagged

Every Brill entrant sits South beside three GIB-BBO robots playing 2/1, so the robots read South's calls by
GIB's card. A call is **off-system** when South's hand is far outside what the call shows on that card. The
card's ranges are the morty-book GIB edition's rule tables (`morty-book/book/chapters/01-openings.md` and the
response chapters: 1NT 15-17, 2NT 20-21, 3NT 25-27, 2C 22+ or a strong unbalanced 17-21, weak twos 5-11 on
six cards, all 12-14 counts opened, five-card majors). Each rule's bound is that range **widened by a margin**
(two HCP for the notrump openings), so a judgment call is never flagged: a 14-count 1NT, a five-card weak two
in third seat, a four-card major, a gambling 3NT on a solid seven-card minor, a fourth-seat game opening.

Only South's own calls are checked, and only in positions whose meaning is not in doubt:

| Rule | The card | Flagged |
|---|---|---|
| 1NT opening | 15-17 balanced | 13 HCP or fewer, 19 or more, or a void |
| 2NT opening | 20-21 balanced | 18 HCP or fewer, or 23 or more |
| 3NT opening | 25-27 balanced | 22 HCP or fewer without a seven-card minor (a gambling 3NT is not flagged) |
| 2C opening | strong: 22+, or 17-21 with 3 losers or fewer (9 tricks) | 15 HCP or fewer with 5 losers or more |
| Weak two | 2D/2H/2S: 5-11 HCP, six cards (five in third or fourth seat) | 13 HCP or more (15 in fourth seat), or four cards or fewer in the suit |
| Three-level preempt | 3C-3S: 3-10 HCP, seven cards (six in third or fourth seat) | 13 HCP or more (15 in fourth seat), or five cards or fewer in the suit |
| Four-level preempt | 4C-4S: 4-10 HCP, eight cards (in fourth seat a game opening is to make) | 15 HCP or more (18 in fourth seat), or five cards or fewer in the suit |
| One-level opening, strong | 22 HCP or more opens 2C | 23 HCP or more opened at the one level |
| One-level opening, weak | 12+ HCP, or 10-11 with shape (rule of 20) | 8 HCP or fewer (7 in third or fourth seat) and HCP + two longest suits 17 or less |
| Major on three cards | 1H/1S: five cards or more (a four-card major is a style choice, not flagged) | three cards or fewer in the major |
| Pass with an opening | every 12-14 count opens | 14 HCP or more passed in opening position |
| Pass of partner's 1-suit | 6+ HCP responds | 11 HCP or more passed (East passed) |
| Pass of partner's 1NT | 10+ HCP goes to game, 8-9 invites | 11 HCP or more passed (East passed) |
| 3NT over partner's 1NT | 10-15 HCP | 6 HCP or fewer |
| Pass of partner's 2C | 2C is forcing | any pass (East passed) |
| 1-level response | 6+ HCP | 3 HCP or fewer (1NT or a new suit at the one level) |
| 2-over-1 response | 12+ HCP, game forcing | 8 HCP or fewer |
| 1NT overcall | 15-18 balanced, direct seat | 12 HCP or fewer, or 20 or more |

Positions: an **opening** is South's first bid when everyone before passed (and a **pass** there); a
**response** is South's first call after North's opening when East passed and South had not passed before; an
**overcall** is a 1NT bid directly over East's one-level suit opening. A board is flagged when at least one
such call is off-system (`Is_OffSys`); `OffSys_Text` says why (hand, HCP, shape, card range).

Left out: the **Declare only** and **Defend only** series (the robots bid for the entrant, every table has the
same auction) and tables without an auction. `Is_Bid_By_Entrant` marks the boards that count (`Boards_Bid`).

## Columns (leaderboard, Rank By "Off-system calls")

- `OffSys_Per_100` = flagged boards per 100 boards bid; `OffSys_Rank` ranks it, fewest first.
- `OffSys_Boards`, `Boards_Bid`.
- `OffSys_Pct` = mean board matchpoint % against the field on the flagged boards.
- `OffSys_Pct_Effect` = `OffSys_Pct` minus the entrant's mean % on the boards they bid without a flag.
  Negative = the deviations lost. `_HW` = 95% half-width of that difference of means.
- `OffSys_IMP_Effect` = the same in cross-IMPs against the field.
- `OffSys_Bid_IMP_Effect` = the same in `Bid_IMP_NS` (final contract scored double dummy against the other
  tables' contracts): the auction alone, card play removed.
- `OffSys_Par_IMP_Effect` = the same in IMPs of the actual score against double-dummy par.

Every score is already "against the field on the same board", so a flagged board is compared with what the
other entrants did with the same cards; subtracting the entrant's own clean-board mean removes their general
level. The player panel's "Off-system calls" section lists the flagged boards (hand, auction, contract,
scores, postmortem link).

## Validation

Data: the Brill Elo dataset rebuilt with auctions on 2026-12-12 (431 events, 2026-08-15 to 2026-12-11,
57,016 table results, 54,471 of them bid by the entrant). 260 boards flagged: 36 human, 224 robot.

**Robots that play GIB-style 2/1 (should not deviate).** Brill, BEN, BBOBen, Morty AI, BBA, RoboBridge,
MicroBridge and BridgeBaron: **0 flags in 18,990 boards**. Other mainstream robots: 26 flags in about 19,500
boards (0.0-0.6 per 100), every one a real oddity on checking (Rusty's 15-19 HCP fourth-seat two-bids,
WBridge5's 19-count 2D, DownTwo's notrump ranges a point or two off, RaysBridgeGame passing partner's opening
with 13). Three robots evidently play another system and flag often: Pidgin 6.5 per 100 (1NT on 19-22),
BRL-WBridge 3.9, Meadowlark 1.1 (1NT on 11-13). Their flags are correct against the GIB card their partner
plays, but the rate reflects their system, not error.

**Hand check.** Every one of the 36 human flags and all 26 flags of the mainstream robots were read by hand,
plus 15 sampled from the three other-system robots. No flag came from a parsing or position error (seat,
dealer rotation, whose call). Against the card as written the false-positive rate is 0 of 77. Six of the 36
human flags could be called judgment by a lenient reader (three 2NT openings on 18 HCP, two 1H responses on 3
HCP with five hearts, a second-seat 3D on 13 HCP with KQJT854): 6/36 = 17% on that stricter reading.

The first prototype (on `data/brill-replay/field.jsonl`) showed what the margins must allow; these were
changed before the numbers above: South's own earlier opening was not remembered (its later calls were read
as openings; fixed), robots open 2C on 13-15 HCP with eight-card suits and four losers (the card's "nine
tricks", so 2C now needs five losers to be flagged), gambling 3NT on a solid seven-card minor, fourth-seat
weak twos and preempts on 13-14 HCP and fourth-seat game openings on 15 (all allowed now), and four-card
major openings (a style choice: only three cards or fewer are flagged).

**Kelan the kerryman** (H:e480306968, Elo #1 on this data at 1971, 21 events, 105 boards bid): 6 flags,
5.71 per 100, the highest of any human with 10+ events (next: Murphyslaw 0.67, Etha 0.44, Bob Salita 0.37;
Thorvald 0.14, Gareth 0.28). All six are in his last three days (2026-12-09 to 12-11): 2C on 3 HCP twice
(passing partner's 2D or 2NT), 1NT on 13 HCP three times, 1C in third seat on 4 HCP. They scored 90.3% against
the field: **+30.4 points (±15.2) above his other boards**, +6.0 IMPs a board (±2.7), +3.6 on the contract
alone, +5.9 against par. The robot opponents never bid their own contract: e.g. after 2C-P-2D-P-P-P he
went 2D down 5 undoubled (-250), 9 IMPs better than par (East-West had a game). With those six boards set to his usual score
his Elo would be 1883 (rank 3) instead of 1971 (rank 1).

**Everyone else**: the other humans' 29 flagged boards scored 1.4 points below their other boards (-1.55
IMPs a board, -1.75 on the contract alone); robots' flagged boards are level (+0.6 to +1.8 points, -0.2 to
-0.3 IMPs). So deviations in general lose a little; Kelan's are the exception, and his are psychs that GIB
robot opponents do not read.

Tests: `test_brill_deviations.py` (rules, Kelan's six boards, borderline hands not flagged, later calls of an
opener, series without entrant bidding), `test_elo_brill.py::test_off_system_columns`.

## Data and deploy

The Brill results' `auction_pbn` is now fetched into each fragment as `Auction` (calls from the dealer,
`P X XX 1C..7N`), so `SCHEMA_VERSION` is 3 and the first refresh after a deploy refetches every event once
(about 4 minutes for 430 events here, plus double dummy). Flags are computed at load, so changing a rule needs
no refetch. Prod (X1) is not changed: deploying needs the user's OK.
