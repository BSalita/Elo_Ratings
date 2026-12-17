"""The FFBridge Elo display scale, frozen (src/elo-parity-study, user "Yes, as recommended", 2026-12-17).

Displayed Elo = 1500 + 400 x (rating - mean) / SD, on the 2 x internal ("chess range") ratings. Before 2026-12-17 the
mean and SD were recomputed over the player population at every build, so idle players' numbers drifted a little
(90th percentile 0.2 points a day). They are now fixed, from the Lancelot ratings of players with 5 or more sessions
under the K of 2026-12-17. Recheck quarterly; change them only if the spread has drifted, since every number moves
when they change (next recheck 2027-03-17).
"""
from __future__ import annotations

FROZEN_ON = "2026-12-17"
NEXT_RECHECK = "2027-03-17"

# track -> (mean, SD) of the 2 x internal ratings. Filled from elo-parity-study/ffb_freeze_scale.py.
DISPLAY_SCALE: dict[str, tuple[float, float]] = {
    "scratch": (2404.59, 51.92),   # 38,393 players with 5+ sessions, Lancelot data to 2026-11-24
    "handicap": (2389.02, 63.18),
}


def display_scale(track: str) -> tuple[float, float]:
    """(mean, SD) for 'scratch' or 'handicap'."""
    mean, sd = DISPLAY_SCALE[track]
    if sd <= 0:
        raise ValueError(f"FFBridge display scale for {track} is not set")
    return mean, sd
