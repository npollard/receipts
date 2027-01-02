"""Grounded totals: a parse's total must be an amount printed in the OCR text it came from.

A retry that makes the items-sum check pass by changing the total (to the items' sum, or
lower after dropping an item) produces a total the receipt never printed. Requiring the
total to appear in the text rejects that answer.

Amounts in text (`amounts_in_text`), compared as Decimals (12.3 matches "12.30"):
- decimals with one or two places: 12.34, $12.34, 1,234.56;
- whole numbers: 40000, and thousands grouped with commas or points, 40,000 or 40.000
  (both 40000: prices with three decimals don't occur, and CORD's rupiah receipts print
  amounts this way);
- negatives (refunds): -12.34, -$12.34, $-12.34, or 12.34- with the sign after.
A number inside a longer digit run (card numbers, barcodes) is not an amount: an amount
can't start right after a digit, point or comma, or be followed by one with a digit after
it, and a plain whole part is at most seven digits.
"""

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Set

TOTAL_NOT_IN_TEXT = "not found in OCR text"

_AMOUNT = re.compile(
    r"(?<![\d.,])"                                    # not inside a longer number
    r"(?P<lead>-)?\$?\s?(?P<lead_after>-)?"            # -12.34, -$12.34, $-12.34
    r"(?P<number>"
    r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?"                # 1,234 / 1,234.56
    r"|\d{1,3}(?:\.\d{3})+"                            # 40.000 (points group thousands)
    r"|\d{1,7}(?:\.\d{1,2})?"                          # 12 / 12.3 / 12.34
    r")"
    r"(?!\d|[.,]\d)"                                  # and not followed by more of a number
    r"(?P<trail>-(?!\d))?"                             # 12.34- (a refund; not 2026-03)
)


def _value(number: str) -> Decimal:
    if "," in number:                      # commas group thousands
        return Decimal(number.replace(",", ""))
    if number.count(".") > 1 or re.fullmatch(r"\d{1,3}\.\d{3}", number):
        return Decimal(number.replace(".", ""))   # points group thousands
    return Decimal(number)


def amounts_in_text(text: Optional[str]) -> Set[Decimal]:
    """Every money amount printed in the text, as Decimals (see the module docstring)."""
    amounts: Set[Decimal] = set()
    for match in _AMOUNT.finditer(text or ""):
        value = _value(match.group("number"))
        if match.group("lead") or match.group("lead_after") or match.group("trail"):
            value = -value
        amounts.add(value)
    return amounts


def _decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def total_is_grounded(total: Any, text: Optional[str]) -> Optional[bool]:
    """True if the total is an amount in the text; None when there is no numeric total.

    A negative total (a refund) also matches the same amount printed without a sign.
    """
    number = _decimal(total)
    if number is None:
        return None
    amounts = amounts_in_text(text)
    return number in amounts or (number < 0 and -number in amounts)
