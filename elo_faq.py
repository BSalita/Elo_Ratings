"""Frequently asked questions for the Elo apps (Brill, ACBL, FFBridge).

Each app shows the FAQ as its own page (?page=faq), linked from the sidebar, plus a short
"Why might my rank differ?" box above its rankings (the user, 2026-12-03). The questions
are written the way players ask them; the answers are plain, short and true for each app.

    from elo_faq import faq_requested, render_faq_page, render_rank_note, FAQ_LINK
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import brill_deviations

FAQ_LINK = "?page=faq"
BACK_LINK = "./"

# (section title, [(anchor, question, answer markdown)])
Section = Tuple[str, List[Tuple[str, str, str]]]

# What 400 points of the shown scale mean at the table (test_elo_faq.py works it out from the scales).
_400_POINTS = {
    "brill": "An entrant who stands 400 above the field is expected to score about 53% against it.",
    "acbl": "A pair whose two players both stand 400 above the field is expected to score about 56% against it.",
    "ffbridge": "A pair whose two players both stand 400 above the field is expected to score about 54% against it.",
}


def _common_rating(app: str) -> List[Tuple[str, str, str]]:
    return [("what-is-elo", "What is an Elo rating, and what does my number mean?",
             "An Elo rating measures how well you score against the strength of the players you meet. "
             "Ratings use a chess-style scale: **1500** is an average established player, and **400** points are a "
             "large step, from an average player to one better than about five in six. " + _400_POINTS[app]
             + " The **Title** bands follow chess (IM from 2400, GM from 2500)."),
            *_COMMON_RATING]


_COMMON_RATING: List[Tuple[str, str, str]] = [
    ("how-calculated", "How is my rating calculated?",
     "Events are replayed in date order. After each one, your rating moves by how your result "
     "compared with what was expected against that field's ratings. A good result against a strong "
     "field gains more than the same result against a weak one."),
    ("dropped-above-50", "Why did my rating drop even though I scored above 50%?",
     "Because more than that was expected of you: either the field was weaker than you, or your "
     "rating was already high. Elo compares your result with the expected result, not with 50%."),
    ("new-player-swings", "Why does a new player's rating swing so much?",
     "With only a few events, each one carries a lot of weight and luck has not averaged out yet. "
     "Ratings settle after a few dozen boards or sessions, which is why the rankings have a "
     "**Minimum Games** setting."),
]

_RANK_DIFFERS_GENERIC = (
    "Several things, usually together:\n\n"
    "- **Elo is not an average.** It depends on **who** you played and **when**. Doing well against "
    "strong fields counts more, and recent results count more than old ones. A player with the best "
    "average percentage need not have the highest rating.\n"
    "- **One event is one result; a rating is the whole history.** Winning an event says you had "
    "the best day. The rating says how strong you have been across all your events, so the winner "
    "of a single event is often not the top-rated player.\n"
    "- **Consistency across everything beats a peak in one place.** A player who is second-best in "
    "every series can top the combined list ahead of specialists who each win one series.\n"
    "- **Fewer events, more noise.** A view built from a small part of the results has fewer events "
    "per player, so luck plays a bigger part and ranks move around more.\n"
    "- **Ranks are among the players listed.** Changing the minimum games, the player filters or "
    "the date range changes who is listed, and so everyone's rank."
)

_BRILL: List[Section] = [
    ("Ratings", _common_rating("brill") + [
        ("imp-as-mp", "Why do IMP events count by matchpoint percentage?",
         "Every board is scored as a matchpoint percentage against the other tables, so IMP and "
         "matchpoint events land on one common scale. **Avg_IMP** is shown as well for IMP results."),
        ("elo-range", "How sure is a rating? What does the ± (Elo_HW) mean?",
         "**Elo_HW** is the 95% range of the rating, plus or minus. A rating of 1850 with an Elo_HW of 130 "
         "stands for anything from about 1720 to 1980. The cards and the results at the "
         "other tables differ from event to event, and that luck never averages out completely.\n\n"
         "- **When two entrants' ranges overlap, they are not reliably apart.** Their order may be luck and can "
         "change within days, so read neighbors in the list as a group rather than as first, second and third.\n"
         "- **It covers luck only.** Everyone starts at the same value, and a new entrant's rating is also still on "
         "its way from there to their real level. The range does not show that.\n"
         "- **It narrows as events are played, but not to nothing,** because a rating keeps following recent results. "
         "With fewer than 10 events the range itself is rough.\n\n"
         "It is worked out from how much each event moved the rating, with older events counting less, and it "
         "follows the filters you choose. In simulated histories of 10 to 500 events it covered the "
         "swings of luck 95 times in 100."),
        ("elo-raw", "What is Elo_Raw?",
         "The rating before it is put on the common scale. Compare players with **Elo**."),
        ("steady-ratings", "How much does one event move my rating, and why doesn't it move on days I don't play?",
         "Each event moves your rating by a step times how far your result was from what was expected. The "
         "step is large while your history is short and settles as it grows: 32 for a first event, 16 after "
         "15 events, about 9 after 60, never under 4. A newcomer finds their level quickly, and an "
         "established player's rating follows their form without lurching after one bad day. Tested on the "
         "last 60 days of events, this predicts the next event better than a fixed step, and cuts the larger "
         "day-to-day swings to less than half.\n\n"
         "The scale that turns ratings into the displayed number (1500 and 400) is fixed, not recomputed each "
         "day, so your number only changes when you play.\n\n"
         "This rule and the fixed scale came in on 2026-12-16 (before, every event moved a rating by the same "
         "step and the scale was recomputed daily). All ratings were recalculated once that day, so every "
         "number changed then."),
        ("acbl-equivalent", "What is ACBL_Elo_Est, the estimated ACBL Elo?",
         "A rough translation of a Brill rating to the player Elo of the ACBL Elo page, as its list of club "
         "players shows it. One entrant, the robot **Morty AI**, "
         "was also measured against ACBL players: its bidding, played out as average club and tournament "
         "players play, scores like a player shown there at about **1863** (95% range 1688 to 2026; about 1944 "
         "if its own declarer play is credited). Every other entrant is placed from that anchor by the "
         "difference in Brill rating, converted with the two systems' own formulas: both expect the same "
         "result from the same rating gap, but an ACBL player's rating counts half in a partnership while a "
         "Brill entrant plays every board beside the same robot partner, so a gap in Brill rating counts "
         "double (100 points of the Brill Elo shown here are about 110 points of the ACBL page). "
         "ACBL_Elo_Lo / ACBL_Elo_Hi carry the anchor's range only; an entrant's own rating has its own "
         "uncertainty on top. For orientation, among ACBL players with 100 or more sessions the median is about "
         "1627, the top 1% start near 2620 and the top 0.1% near 2958.\n\n"
         "Treat it as an estimate: (1) the anchor measures bidding with average human card play, not the "
         "whole game; (2) Brill fields are robots and strong online players, ACBL fields are human club and "
         "tournament players, and the conversion assumes one rating gap means the same in both; on ACBL data "
         "the observed gap per matchpoint percent is about a third smaller than the formula's, so the spread "
         "of these estimates may be a little wide; (3) it rests on one anchor, so if that entrant's Brill "
         "rating moves, every estimate moves with it. It is shown only in views where the anchor played."),
    ]),
    ("Rankings and filters", [
        ("rank-differs", "Why can I be top-rated overall but not in a single series or scoring (or the reverse)?",
         "Choosing an event series, a scoring (MP or IMP) or a date range does **not** filter the "
         "overall rating: it **replays a separate rating** from those events alone, which never sees "
         "the others. The scale is fixed, so 1700 means the same in every view, but the ratings "
         "themselves come from different results.\n\n" + _RANK_DIFFERS_GENERIC),
        ("min-games", "Why does my rank change when I change Minimum Games?",
         "Players with fewer events than the minimum are left out, and everyone below them moves up."),
        ("vs-leaderboard", "Why do the numbers differ from the Brill leaderboard (brill.7nt.info)?",
         "They measure different things. The leaderboard ranks by **average result per board**, with "
         "IMP and matchpoint events in separate tables. This app ranks by **Elo**, pooled across both. "
         "Event counts can also differ a little: this app counts entries that did not finish an event. "
         "An event that was not finished also counts differently: see "
         "the question about leaving an event."),
        ("skill-rankings", "What do the Declarer, Defender, Bidding, Opening Lead and Par rankings measure?",
         "Each compares a player's results with double dummy (perfect play with all hands seen): "
         "tricks taken as declarer, tricks held as defender, the contract reached against the other "
         "tables' contracts, the tricks an opening lead gives up, and how often the auction reaches "
         "the par contract. They measure one phase of the game, not overall strength.\n\n"
         "Declarer, Defender, Opening Lead and Par are ranked **against the field on the same boards**: on "
         "each board your figure is compared with the average of the other tables that declared, defended "
         "or led on that board, and the ranking is the mean of those differences (the _vs_Field columns). "
         "Players who joined at different times play different boards, and some days' deals are harder "
         "than others; this keeps that from moving a rank. Bidding is already measured against the other "
         "tables on each board. The _HW columns give the 95% range of each figure: when two players' "
         "figures differ by less than about that much, their order may be luck."),
        ("bidding", "How is the Bidding ranking worked out?",
         "On every board, the final contract at your table is scored as if both sides then played "
         "double dummy, with any double or redouble included. That score is compared with every other "
         "table's contract on the board, scored the same way, as cross-IMPs (Bid_IMP_Avg, the ranking) "
         "and as a matchpoint percentage (Bid_Pct). Because every table's play is replaced by double "
         "dummy, a well-played or badly defended hand does not count; what is left is the auction. "
         "Field_Contract_Rate_Pct is how often you reached the board's most common contract. Two "
         "caveats: double dummy is not real play, so a contract that needs a guess counts as made or "
         "down with certainty; and your partner and opponents are Brill robots, whose calls are part "
         "of every auction."),
        ("wins", "What does Wins count?",
         "Events where Brill's own site ranked the player first."),
        ("off-system", "What is an off-system call, and how is its effect measured?",
         "Your partner and opponents are GIB-BBO robots playing 2/1, so they read your calls by that card. "
         "A call is **off-system** when your hand is far outside what the call shows on that card. Only clear "
         "cases count: each rule's bound is the card's range widened by a margin, so a 14-count 1NT, a "
         "five-card weak two in third seat or a four-card major opening is never flagged. Only your own "
         "calls are checked, and only in positions whose meaning is not in doubt (an opening or a pass in "
         "opening position, your first response to partner's uncontested opening, a 1NT overcall directly "
         "over a one-level opening). The Declare only and Defend only series are left out, because the "
         "robots bid for you there.\n\n"
         + "\n".join(f"- **{rule}**: the card says {card}; flagged: {flagged}."
                     for rule, (card, flagged) in brill_deviations.RULES.items())
         + "\n\nThe **effect** of a flagged board is its score against the field on that board minus your "
         "average on the boards you bid without a flag: as matchpoint percentage (OffSys_Pct_Effect), "
         "cross-IMPs, the contract alone scored double dummy against the other tables' contracts "
         "(OffSys_Bid_IMP_Effect), and IMPs against double-dummy par. A negative effect means the deviations "
         "lost. With a handful of flagged boards the 95% range (_HW) is wide, so read the sign with care."),
        ("exclude-psych", "What does \"Exclude psych bids\" do?",
         "It removes from the Elo ratings the boards with an off-system call: a call far outside the GIB 2/1 card "
         "the Brill robots play (see the question above for the exact list). It is ticked by default. Only the "
         "entrant who made the call is re-rated, from their other boards and against the same field they met, "
         "so nobody else's rating moves; an event where every board was flagged leaves it where it was, and an "
         "entrant with no other board is not on the list. "
         "The standings and the history of an event show it as it was played, with every board. "
         "The other columns (Avg_Pct, the skill rankings, the off-system figures) also count every "
         "board. Untick it to rate every board as played."),
        ("board-left", "What happens to my rating if I leave an event before the last board?",
         "Your finished boards count as always. The first board without a result counts as the worst result any "
         "table had on it, and the boards after it don't count at all. This is the choice **Board left counts as "
         "lost**, ticked by default. Without it, leaving a bad board would cost nothing, and a player who always "
         "did so would be rated far above their play.\n\n"
         "It says nothing about why someone left: people also stop for lack of time, and Brill keeps no reason. "
         "An event left before the first finished board does not count here. The column **Events_Left** shows how "
         "many of your events were not finished. Everybody's rating can move a little with this choice, because "
         "each event is compared with the ratings of the other entrants. The leaderboard at brill.7nt.info uses "
         "the same rule for the board left and counts the later boards as average. Untick it to rate only the "
         "finished boards."),
    ]),
    ("Data", [
        ("source", "Where does the data come from, and how often is it updated?",
         "From Brill Bridge Challenge (brill.aalborgdata.dk), checked every hour. Only closed events "
         "are included, and an event is saved only once Brill has published its field and final ranks."),
        ("missing", "Why is an event, a board or a player missing?",
         "Events with no readable board results are skipped. A player who played no board of the "
         "selected events does not appear. If something looks wrong, tell us (see the footer)."),
        ("privacy", "Is my account information published?",
         "No. Humans are identified by a short code made from their account, never by the account "
         "id itself."),
        ("name-change", "I changed my display name. Do I lose my history?",
         "No. Your history follows your account, not your name."),
    ]),
    ("Robots and Morty", [
        ("robots", "Why are robots rated alongside people?",
         "Every entrant, human or robot, sits South beside three Brill robots and plays the same "
         "boards, so all of them can be compared directly. The **Players** filter shows humans only, "
         "robots only, or both."),
        ("morty", "What is MortyAI?",
         "Our own bidding and play engine, entered as a robot since 2026-11-19. Its rating here counts "
         "only the tables it really played."),
        ("replay-robots", "What are the replay robots?",
         "Robots that did not enter the events, shown as if they had. Tick them under **Replay robots** "
         "(none is ticked by default). Each one is the current version of a robot only: its model bids South "
         "on the real boards of every past event, Brill's robots bid the other seats and play the contract "
         "(when a real table had the same auction or contract, its result is used), and the result is scored "
         "against the real tables exactly as an entrant's is. Its Elo is replayed against the real entrants' "
         "ratings, which it never changes: every entrant's score, rank and Elo is the same with or without "
         "it. Its ranks (the rows are tinted) are the places it would have had among the actual entrants. "
         "Declare only and Defend only events are left out for it, since the entrant does not bid there, and "
         "it has no opening-lead figures (the replay records the contract and the result, not the cards). "
         "**Morty AI (replay)** is MortyAI's current model, **Morty AI Novel (replay)** the Novel GIB "
         "edition. On the boards MortyAI really played, the replay scored +0.15 IMPs a board more than the "
         "live tables, a gap inside its 95% range of ±0.24."),
        ("official", "Is this official?",
         "No. It is an unofficial ratings playground built from Brill's published results."),
    ]),
]

_ACBL: List[Section] = [
    ("Ratings", _common_rating("acbl") + [
        ("start-rating", "Where does a new player's first rating come from?",
         "From their ACBL masterpoints at the time, so a newcomer with many masterpoints starts higher "
         "than a beginner. After that, only results move the rating."),
        ("club-vs-tournament", "Are club and tournament ratings separate?",
         "Since 2026-11-25 each player has one rating, fed by club and tournament results together in date "
         "order. **Event type** chooses which sessions are listed and counted (sessions played, averages, "
         "ranks among the players listed) and the scale the number is shown on; it is the same underlying "
         "rating. Pair ratings are still separate for club and tournament."),
        ("steady-ratings", "Why did every rating change on 2026-12-17?",
         "Two changes made the ratings steadier, tested on a time-ordered holdout before they were adopted. "
         "The rating step now falls smoothly with boards played (K = max(4, 36 / sqrt(1 + boards / 40))) "
         "instead of 36 for a player's first 200 boards and 6 after; it predicted later results better and "
         "moves an established player less per session. And the displayed scale is now fixed per event type "
         "(1500 + 400 × (rating − mean) / SD over players with 10+ sessions there): before, the mean and SD "
         "were recomputed over whoever a view listed, so a player's number moved when the filters changed, "
         "by a median of 55 points between Minimum sessions 10 and 30. The scale is rechecked quarterly. "
         "The recalculation moved everyone once."),
        ("players-vs-pairs", "What is the difference between Players and Pairs?",
         "**Players** rates each person from all partnerships. **Pairs** rates a partnership from the "
         "sessions the two played together."),
        ("statistic", "What do Latest, Avg and Max mean?",
         "How each player's rating history becomes one number: **Latest** is the rating after the most "
         "recent session (what most rating systems publish), **Avg** averages the rating over all "
         "boards, **Max** is the highest ever reached."),
    ]),
    ("Rankings and filters", [
        ("rank-differs", "Why can I be top-rated in one view but not in another?",
         "Some settings choose **which games count** (Event type, Strata, Platinum events only, Game "
         "type), others only choose **who is listed** (Masterpoints range, Minimum sessions, player "
         "search, Skill gate). And the headline number itself depends on Latest, Avg or Max.\n\n"
         + _RANK_DIFFERS_GENERIC),
        ("shrinkage", "What is the Shrinkage prior?",
         "It pulls the ratings of players with few sessions toward the middle, so a short lucky run "
         "does not put someone at the top. Higher values pull harder; 0 turns it off."),
        ("skill-gate", "Why is a strong-looking player missing when Skill gate is on?",
         "The skill gate hides players whose card play and bidding, measured against double dummy "
         "and par, do not support their Elo, for example ratings inflated in a small local field. "
         "Uncheck it to see the raw list."),
        ("strata", "What do Strata and Masterpoints Range do?",
         "**Strata** chooses which games count, by the event's masterpoint limit (Open is the "
         "unlimited top flight). **Masterpoints Range** lists only players whose own holdings are in "
         "that range."),
        ("replay-robots", "What is Morty AI (replay)?",
         "A robot that did not play these games, shown as if it had. Tick it under **Replay robots** (it is "
         "off by default); it appears on the **Players** list as a tinted row. Morty AI, our robot, bid one "
         "partnership's hands on every board of a sample of about 2,000 real sessions per event type, with "
         "robots bidding the opponents' hands, since ACBL records no auctions. Each contract is scored with a "
         "model of average ACBL card play against every real table of the board, so the figure measures "
         "Morty's bidding with ordinary play, and there are no opening leads. Its rating is the one at which "
         "its expected results against those fields' ratings match its real ones, as one player with a "
         "partner of the field's average strength. Club and tournament are rated separately and never mixed. "
         "It never changes anyone else's rating or rank. Its rank, in parentheses, is the place it would hold "
         "in the list; when it falls below the list, the line above the table gives its approximate place "
         "among all rated players. Like everyone's, its displayed Elo uses the event type's fixed scale."),
        ("field-skills", "What are Bid_DD_Pct, Declarer_vs_Field, Defense_vs_Field and Lead_Cost_vs_Field?",
         "Skills measured against the other tables that played the same board in the same session, so a hard deal "
         "costs everyone alike. **Bid_DD_Pct**: each contract scored at double-dummy tricks and matchpointed against "
         "the other tables' contracts (50 = the field's level; card play and leads do not count). "
         "**Declarer_vs_Field**: tricks taken as declarer above double dummy, minus the other declarers on the board. "
         "**Defense_vs_Field**: the same with the sign reversed, credited to both defenders. **Lead_Cost_vs_Field**: "
         "the opening lead's double-dummy cost minus the other tables' (lower is better; club only). Each _HW column "
         "is the 95% half-width; figures appear from 30 boards. Tick **Bidding and play vs the field** to show them."),
        ("psych-and-wrong-bids", "Why are there no psych-bid or off-system figures here, as on Brill?",
         "ACBL results record the final contract but not the auction, so there is no way to see which calls "
         "were made. The Brill app has those figures because Brill publishes every auction."),
    ]),
    ("Data", [
        ("source", "Where does the data come from?",
         "From ACBL club and tournament results, with the deals scored by double dummy. Recent "
         "games appear after the regular data refresh."),
        ("missing", "Why is a game or a player missing?",
         "Games without usable hand records or results are left out, and players below the minimum "
         "sessions are not listed. If something looks wrong, tell us (see the footer)."),
        ("official", "Is this an official ACBL rating?",
         "No. It is an unofficial ratings playground built from published results."),
    ]),
]

_FFBRIDGE: List[Section] = [
    ("Ratings", _common_rating("ffbridge") + [
        ("scratch-handicap", "What is the difference between Scratch and Handicap?",
         "**Scratch** uses the raw percentage. **Handicap** uses the percentage after the handicap "
         "the tournament applies. Each gives its own rating."),
        ("players-vs-pairs", "What is the difference between Players and Pairs?",
         "**Players** rates each person from all partnerships. **Pairs** rates a partnership from the "
         "tournaments the two played together."),
    ]),
    ("Rankings and filters", [
        ("rank-differs", "Why can I be top-rated overall but not for one tournament series or club?",
         "Filtering by series, club or date range changes which results and which players are shown, "
         "so the list and its ranks change with it.\n\n" + _RANK_DIFFERS_GENERIC),
        ("shrinkage", "What is the Shrinkage prior?",
         "It pulls the ratings of players with few sessions toward the middle, so a short lucky run "
         "does not put someone at the top. Higher values pull harder; 0 turns it off."),
        ("season", "Why does the date range mention July 1?",
         "The FFBridge season runs from July 1 to May 31, and official ratings change each July 1."),
        ("steady-ratings", "Why did every rating change on 2026-12-17?",
         "Two changes made the ratings steadier, tested on a time-ordered holdout before they were adopted. "
         "The rating step now falls smoothly with sessions played (K = max(12, 96 / sqrt(1 + sessions / 3))) "
         "instead of 96 for a player's first 10 sessions and 24 after; it predicted later results slightly "
         "better. And the displayed scale is now fixed (1500 + 400 × (rating − mean) / SD over players with 5+ "
         "sessions) instead of recomputed at every build. The scale is rechecked quarterly. The recalculation "
         "moved everyone once."),
        ("field-skills", "What are Bid_DD_Pct, Declarer_vs_Field, Defense_vs_Field and Lead_Cost_vs_Field?",
         "Skills measured against the other tables that played the same board in the same session, so a hard deal "
         "costs everyone alike. **Bid_DD_Pct**: each contract scored at double-dummy tricks and matchpointed against "
         "the other tables' contracts (50 = the field's level; card play and leads do not count). "
         "**Declarer_vs_Field**: tricks taken as declarer above double dummy, minus the other declarers on the board. "
         "**Defense_vs_Field**: the same with the sign reversed, credited to both defenders. **Lead_Cost_vs_Field**: "
         "the opening lead's double-dummy cost minus the other tables' (lower is better). Each _HW column is the 95% "
         "half-width; figures appear from 30 boards. Bid_DD_Pct is not available for the newest sessions until the "
         "club results they need are refreshed."),
        ("replay-robots", "What is Morty AI (replay)?",
         "A robot that did not play these games, shown as if it had. Tick it under **Replay robots** (it is off by "
         "default); it appears on the scratch **Players** list as a tinted row. Morty AI, our robot, bid one "
         "partnership's hands on every board of a sample of real simultaneous sessions, with robots bidding the "
         "opponents' hands, since FFBridge records no auctions. Each contract is scored with a model of average card "
         "play against every real table of the board, so the figure measures Morty's bidding with ordinary play, and "
         "there are no opening leads. Its rating is the one at which its expected results against those fields' "
         "ratings match its real ones. It never changes anyone else's rating or rank; its rank, in parentheses, is the "
         "place it would hold. It has no handicap, and it plays its own 2/1 GIB-style system, not SEF. The page names "
         "the number of sessions and the range of the rating beside it."),
        ("psych-and-wrong-bids", "Why are there no psych-bid or off-system figures here, as on Brill?",
         "FFBridge results record the final contract but not the auction, so there is no way to see which calls "
         "were made. The Brill app has those figures because Brill publishes every auction."),
    ]),
    ("Data", [
        ("source", "Where does the data come from?",
         "From FFBridge's published tournament results (Lancelot). New tournaments appear after the "
         "regular refresh."),
        ("missing", "Why is a tournament or a player missing?",
         "Tournaments without usable results are left out, and players below the minimum games are "
         "not listed. If something looks wrong, tell us (see the footer)."),
        ("official", "Is this an official FFBridge rating?",
         "No. It is an unofficial ratings playground built from published results."),
    ]),
]

_REPO = "https://github.com/BSalita/Elo_Ratings"
_REPRODUCE = {
    "brill": (
        f"All the code is open source in [BSalita/Elo_Ratings]({_REPO}). `build_brill_elo_parquets.py` "
        "fetches the closed events from Brill and builds the dataset; `elo_brill.py` scores the boards "
        "and replays the ratings; `elo_common.py` holds the Elo formula. Fetching needs your own Brill "
        "account. To check one player by hand, open their row: the event history shows the rating "
        "before and after each event."
    ),
    "acbl": (
        f"The app's code is open source in [BSalita/Elo_Ratings]({_REPO}), and the ratings are built by "
        "`acbl_elo_ratings_create.py` in [BSalita/acbl-pipeline](https://github.com/BSalita/acbl-pipeline). "
        "You need the ACBL results and hand records yourself. To check one player by hand, open their "
        "row: the session history shows the rating before and after each session."
    ),
    "ffbridge": (
        f"All the code is open source in [BSalita/Elo_Ratings]({_REPO}): the FFBridge app fetches the "
        "published results and replays the ratings, and `elo_common.py` holds the Elo formula. To check "
        "one player by hand, open their row: the tournament history shows the rating before and after "
        "each tournament."
    ),
}

for _app, _sections in (("brill", _BRILL), ("acbl", _ACBL), ("ffbridge", _FFBRIDGE)):
    _sections.append(("Reproducing the ratings", [
        ("reproduce", "How can I reproduce these Elo ratings myself?", _REPRODUCE[_app]),
    ]))

_SECTIONS: Dict[str, List[Section]] = {"brill": _BRILL, "acbl": _ACBL, "ffbridge": _FFBRIDGE}

_RANK_NOTE = (
    "**Why might a rank differ from what you expect?** Elo is not an average: it weighs who you "
    "played and when, and filters can rebuild the rating from fewer events. "
    f"[Read the FAQ]({FAQ_LINK})."
)


def faq_sections(app: str) -> List[Section]:
    """The FAQ of one app ('brill', 'acbl' or 'ffbridge')."""
    return _SECTIONS[app]


def faq_requested(st_module) -> bool:
    return st_module.query_params.get("page") == "faq"


def render_faq_page(st_module, app: str, app_title: str) -> None:
    """The whole FAQ page: a heading, a link back, one expander per question."""
    st_module.markdown(f"## {app_title}: Frequently Asked Questions")
    st_module.markdown(f"[← Back to the rankings]({BACK_LINK})")
    for title, items in faq_sections(app):
        st_module.markdown(f"### {title}")
        for _anchor, question, answer in items:
            with st_module.expander(question):
                st_module.markdown(answer)


def render_rank_note(st_module) -> None:
    """The short box above the rankings."""
    st_module.info(_RANK_NOTE)
