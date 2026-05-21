from __future__ import annotations

from mad.benchmark import _parse_choice_letter


def test_parse_choice_letter_does_not_match_inside_words() -> None:
    # Previously, naive scanning could return "A" from the leading 'a' in "answer".
    allowed = ["A", "B", "C", "D"]
    assert _parse_choice_letter("the answer is C because ...", allowed) == "C"
    assert _parse_choice_letter("answer: B", allowed) == "B"
    assert _parse_choice_letter("(D)", allowed) == "D"

