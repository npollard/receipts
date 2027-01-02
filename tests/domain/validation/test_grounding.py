"""Grounded totals: the parse's total must be an amount printed in its OCR text (invented text)."""

from decimal import Decimal

import pytest

from domain.parsing.parsing_result import ParsingResult
from domain.parsing.receipt_parser import attempt_rank
from domain.parsing.retry_strategies import ground_total
from domain.validation.grounding import amounts_in_text, total_is_grounded


def D(*values):
    return {Decimal(v) for v in values}


@pytest.mark.parametrize("text, expected", [
    ("TOTAL 12.34", D("12.34")),
    ("TOTAL $12.34", D("12.34")),
    ("TOTAL $ 12.34", D("12.34")),
    ("SUBTOTAL 1,234.56", D("1234.56")),
    ("BIG 12,345,678.90", D("12345678.90")),
    ("TIP 2.5", D("2.5")),
    ("REFUND -12.34", D("-12.34")),
    ("REFUND 12.34-", D("-12.34")),
    ("REFUND -$3.10 AND $-4.20", D("-3.10", "-4.20")),
    ("TOTAL 40.000", D("40000")),            # points group thousands (rupiah receipts)
    ("TOTAL 25,000", D("25000")),
    ("TOTAL 18000", D("18000")),
    ("MILK 3.49\nBREAD 2.50\nTOTAL 5.99", D("3.49", "2.50", "5.99")),
])
def test_amounts_in_text(text, expected):
    assert amounts_in_text(text) == expected


def test_no_amounts_inside_long_digit_runs():
    text = "CARD 4111111111111234\nBARCODE 0123456789012\nAUTH 98765432.10\nTOTAL 9.99"
    assert amounts_in_text(text) == D("9.99")


def test_a_number_with_three_decimals_after_commas_is_not_an_amount():
    assert amounts_in_text("REF 1,234.567") == set()


def test_dates_are_not_refunds():
    assert all(value >= 0 for value in amounts_in_text("DATE 2026-03-14 10:30"))


@pytest.mark.parametrize("text", ["", None, "THANK YOU\nCOME AGAIN", "TOTAL .", "TOTAL $"])
def test_text_with_no_amounts(text):
    assert amounts_in_text(text) == set()


def test_totals_compare_by_value():
    assert total_is_grounded(12.3, "TOTAL 12.30") is True
    assert total_is_grounded("12.30", "TOTAL 12.3") is True
    assert total_is_grounded(40000, "TOTAL 40.000") is True
    assert total_is_grounded(12.31, "TOTAL 12.30") is False
    assert total_is_grounded(-4.5, "REFUND 4.50") is True       # sign printed elsewhere
    assert total_is_grounded(None, "TOTAL 12.30") is None
    assert total_is_grounded("n/a", "TOTAL 12.30") is None


def test_ground_total_invalidates_a_valid_attempt_with_an_unprinted_total():
    result = ParsingResult(valid=True, parsed=object(), raw_data={"total": 5.98, "items": []})

    ground_total(result, "MILK 3.49\nTOTAL 5.99")

    assert result.valid is False and result.parsed is None
    assert result.total_grounded is False
    assert "total 5.98 not found in ocr text" in result.error.lower()


def test_ground_total_keeps_a_grounded_attempt_and_marks_invalid_ones():
    valid = ground_total(ParsingResult(valid=True, raw_data={"total": 5.99}), "TOTAL 5.99")
    invalid = ground_total(ParsingResult(valid=False, error="Total 5.99 does not match",
                                         raw_data={"total": 5.99}), "TOTAL 5.99")
    no_total = ground_total(ParsingResult(raw_data={"items": []}), "TOTAL 5.99")

    assert valid.valid is True and valid.total_grounded is True
    assert invalid.error == "Total 5.99 does not match" and invalid.total_grounded is True
    assert no_total.total_grounded is None


def test_attempt_rank_prefers_a_grounded_total():
    items = [{"description": "Milk", "price": 3.49}, {"description": "Bread", "price": 2.49}]
    grounded = ParsingResult(raw_data={"total": 5.99, "items": items}, total_grounded=True)    # off by 0.01
    ungrounded = ParsingResult(raw_data={"total": 5.98, "items": items}, total_grounded=False)  # sums exactly

    assert attempt_rank(grounded) < attempt_rank(ungrounded)
