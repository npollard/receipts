"""ValidationService.validate_receipt: the pipeline's accept / keep-partial / reject decision."""

from decimal import Decimal

import pytest

from domain.models.receipt import Receipt
from domain.parsing.parsing_result import ParsingResult
from domain.validation.validation_service import ValidationService


def _valid(items=({"description": "Milk", "price": "3.49"},), total=Decimal("3.49")):
    receipt = Receipt(date="2026-01-15", items=list(items), total=total)
    return ParsingResult(parsed=receipt, valid=True, raw_data=receipt.to_plain_dict())


def test_valid_receipt_with_items_and_total_is_accepted():
    outcome = ValidationService().validate_receipt(_valid())

    assert outcome.is_valid is True
    assert outcome.errors == []


def test_valid_parse_without_items_is_rejected_and_not_kept():
    outcome = ValidationService().validate_receipt(_valid(items=(), total=None))

    assert outcome.is_valid is False
    assert outcome.preserve_partial is False
    assert "at least one item and a total" in outcome.errors[0]


def test_invalid_parse_with_some_data_is_kept_as_partial():
    result = ParsingResult(
        valid=False,
        error="total: Value error, Total 6.49 does not match sum of items 5.99",
        raw_data={"date": "2026-01-15", "total": 6.49, "items": [{"description": "Milk", "price": 3.49}]},
    )

    outcome = ValidationService().validate_receipt(result)

    assert outcome.is_valid is False
    assert outcome.preserve_partial is True
    assert "does not match sum of items" in outcome.errors[0]


def test_invalid_parse_with_no_data_is_rejected():
    result = ParsingResult(valid=False, error="Failed to invoke AI model: timeout")

    outcome = ValidationService().validate_receipt(result)

    assert outcome.is_valid is False
    assert outcome.preserve_partial is False
    assert outcome.errors == ["Failed to invoke AI model: timeout"]


def test_empty_json_reply_is_not_kept():
    result = ParsingResult(valid=False, error="no data", raw_data={"date": None, "total": None, "items": []})

    assert ValidationService().validate_receipt(result).preserve_partial is False


@pytest.mark.parametrize("total", [0, 0.0, "0", "0.00", Decimal("0"), None])
def test_no_items_and_zero_or_missing_total_is_rejected(total):
    """The model's "nothing found" answer with total 0 is not a partial receipt."""
    result = ParsingResult(valid=False, error="No receipt data extracted (needs at least one item and a total)",
                           raw_data={"date": None, "total": total, "items": []})

    outcome = ValidationService().validate_receipt(result)

    assert outcome.is_valid is False
    assert outcome.preserve_partial is False


def test_no_items_but_nonzero_total_is_still_kept_as_partial():
    result = ParsingResult(valid=False, error="no items", raw_data={"date": None, "total": 12.5, "items": []})

    assert ValidationService().validate_receipt(result).preserve_partial is True


def test_items_with_zero_total_are_still_kept_as_partial():
    result = ParsingResult(valid=False, error="total mismatch",
                           raw_data={"total": 0, "items": [{"description": "Milk", "price": 3.49}]})

    assert ValidationService().validate_receipt(result).preserve_partial is True
