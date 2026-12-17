"""The ACBL Elo display scale, frozen (src/elo-parity-study, user "Yes, as recommended", 2026-12-17).

Every ACBL Elo the app and API show is 1500 + 400 x (rating - mean) / SD. Before 2026-12-17 the mean and SD were
recomputed over whichever players or pairs a view listed, so one player's number moved with Minimum sessions and the
other filters (a median of 55 points between the 10- and 30-session views). They are now fixed per event type and
per entity, computed once from the ratings of players (pairs) with 10 or more sessions in that event type, latest
rating, all dates. Recheck quarterly; change them only if the spread has drifted, since every number moves when they
change (next recheck 2027-03-17).
"""
from __future__ import annotations

FROZEN_ON = "2026-12-17"
NEXT_RECHECK = "2027-03-17"
MIN_SESSIONS = 10

# (event type, entity) -> (mean, SD) of the raw ratings. Filled by elo-parity-study/freeze_acbl_scale.py.
DISPLAY_SCALE: dict[tuple[str, str], tuple[float, float]] = {
    ("club", "player"): (1511.6, 39.06),       # 103,345 players with 10+ club sessions (Kdecay_b build, data to 2026-11-30)
    ("club", "pair"): (1508.0, 41.02),         # 108,175 pairs
    ("tournament", "player"): (1526.48, 36.81),  # 64,870 players with 10+ tournament sessions
    ("tournament", "pair"): (1504.76, 34.18),  # 41,838 pairs
}


def display_scale(club_or_tournament: str, entity: str) -> tuple[float, float]:
    """(mean, SD) for 'club' or 'tournament' and 'player' or 'pair'."""
    venue = club_or_tournament.lower()
    key = (venue, entity)
    if key not in DISPLAY_SCALE:
        raise ValueError(f"no display scale for {key}")
    mean, sd = DISPLAY_SCALE[key]
    if sd <= 0:
        raise ValueError(f"display scale for {key} is not set")
    return mean, sd
