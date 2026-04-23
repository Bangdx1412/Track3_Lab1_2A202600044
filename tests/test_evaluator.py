from src.reflexion_lab.mock_runtime import _heuristic_match


def test_heuristic_match_rejects_wrong_entity():
    score, _ = _heuristic_match("Dead Sea", "The Red Sea borders the country where Petra is located.")
    assert score == 0


def test_heuristic_match_accepts_short_entity_form():
    score, _ = _heuristic_match("River Thames", "The answer is Thames.")
    assert score == 1
