"""Which failed parse attempt the retry loop keeps (lower rank is better)."""

from domain.models.receipt import Receipt
from domain.parsing.parsing_result import ParsingResult
from domain.parsing.receipt_parser import attempt_rank


def attempt(raw, valid=False):
    parsed = Receipt(**raw) if valid else None
    return ParsingResult(valid=valid, parsed=parsed, raw_data=raw)


ITEM = {"description": "Milk", "price": 3.49}


def test_valid_beats_everything():
    valid = attempt({"date": "2026-01-15", "total": 3.49, "items": [ITEM]}, valid=True)
    close = attempt({"total": 3.50, "items": [ITEM]})
    assert attempt_rank(valid) < attempt_rank(close)


def test_smaller_total_mismatch_wins():
    assert attempt_rank(attempt({"total": 4.00, "items": [ITEM]})) < attempt_rank(attempt({"total": 9.00, "items": [ITEM]}))


def test_equal_mismatch_prefers_more_items():
    two = attempt({"total": 7.98, "items": [ITEM, ITEM, ITEM]})  # off by 2.49
    one = attempt({"total": 5.98, "items": [ITEM]})              # off by 2.49
    assert attempt_rank(two) < attempt_rank(one)


def test_without_a_comparable_total_more_items_wins():
    assert attempt_rank(attempt({"total": None, "items": [ITEM, ITEM]})) < attempt_rank(attempt({"items": [ITEM]}))


def test_any_mismatch_beats_no_comparable_total():
    assert attempt_rank(attempt({"total": 99, "items": [ITEM]})) < attempt_rank(attempt({"total": None, "items": [ITEM, ITEM]}))


def test_empty_nothing_found_answer_never_beats_real_items():
    """{"total": 0, "items": []} has a zero mismatch but nothing in it."""
    empty = attempt({"date": None, "total": 0, "items": []})
    assert attempt_rank(attempt({"total": 50, "items": [ITEM]})) < attempt_rank(empty)


def test_no_json_at_all_is_worst():
    assert attempt_rank(attempt({"date": None, "total": 0, "items": []})) < attempt_rank(ParsingResult(error="timeout"))
