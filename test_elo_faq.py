"""The numbers in the FAQ follow from the scales and the formulas of the ratings."""
from __future__ import annotations

import unittest

import acbl_display_scale
import elo_brill
import ffbridge_display_scale
from elo_common import calculate_expected_score
from elo_faq import faq_sections


def _answer(app: str, anchor: str) -> str:
    return next(text for _title, items in faq_sections(app) for name, _question, text in items if name == anchor)


class FaqNumberTests(unittest.TestCase):
    def test_the_estimated_acbl_elo_is_on_the_scale_of_the_acbl_page(self) -> None:
        answer = _answer("brill", "acbl-equivalent")
        for rating, words in (
            (elo_brill.ACBL_ANCHOR_ELO, "at about **{}**"), (elo_brill.ACBL_ANCHOR_LO, "range {} to"),
            (elo_brill.ACBL_ANCHOR_HI, " to {};"), (elo_brill.ACBL_ANCHOR_ELO_DECLARER_CREDIT, "about {} if its own"),
            (elo_brill.ACBL_ELO_MEDIAN, "median is about {}"), (elo_brill.ACBL_ELO_TOP_1PCT, "top 1% start near {}"),
            (elo_brill.ACBL_ELO_TOP_01PCT, "top 0.1% near {}"),
        ):
            self.assertIn(words.format(round(elo_brill.acbl_shown(rating))), answer)
        gap = 2 * elo_brill.DISPLAY_SCALE[1] / 400 * 100  # ACBL rating points for 100 points of the Brill page
        shown = elo_brill.acbl_shown(1500 + gap) - elo_brill.acbl_shown(1500)
        self.assertIn(f"about {round(shown, -1):.0f} points of the ACBL page", answer)

    def test_what_400_points_mean(self) -> None:
        # Rating points behind 400 shown points. FFBridge shows twice the rating it calculates with.
        for app, gap in (("brill", elo_brill.DISPLAY_SCALE[1]),
                         ("acbl", acbl_display_scale.display_scale("club", "player")[1]),
                         ("ffbridge", ffbridge_display_scale.display_scale("scratch")[1] / 2)):
            expected = 100 * calculate_expected_score(1500 + gap, 1500)
            answer = _answer(app, "what-is-elo")
            self.assertIn(f"about {expected:.0f}% against it", answer)
            self.assertNotIn("ten times", answer)


if __name__ == "__main__":
    unittest.main()
