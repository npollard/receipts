"""Property tests of the real domain rules: Receipt validation and receipt content hashing."""

from decimal import Decimal

import pytest

try:
    from hypothesis import assume, given, settings, strategies as st
except ImportError:
    pytest.skip("Hypothesis not installed", allow_module_level=True)

from pydantic import ValidationError

from core.hashing import calculate_receipt_data_hash
from domain.models.receipt import Receipt

cents = st.integers(min_value=0, max_value=1_000_000).map(lambda c: Decimal(c) / 100)
items = st.lists(
    st.builds(lambda d, p: {"description": d, "price": p}, st.text(min_size=1, max_size=20), cents),
    min_size=1, max_size=8,
)


@given(items=items, slack=st.integers(min_value=-1, max_value=1).map(lambda c: Decimal(c) / 100))
@settings(max_examples=100)
def test_total_within_one_cent_of_the_items_is_valid(items, slack):
    total = sum(i["price"] for i in items) + slack
    assume(total >= 0)

    receipt = Receipt(date="2026-01-15", items=items, total=total)

    assert receipt.total == total


@given(items=items, off_by=st.integers(min_value=2, max_value=100_000).map(lambda c: Decimal(c) / 100),
       sign=st.sampled_from([1, -1]))
@settings(max_examples=100)
def test_total_further_off_is_rejected_with_a_message_the_retries_can_read(items, off_by, sign):
    total = sum(i["price"] for i in items) + sign * off_by

    with pytest.raises(ValidationError, match="does not match sum of items"):
        Receipt(items=items, total=total)


@given(items=items, index=st.integers(min_value=0), negative=st.integers(min_value=1, max_value=10_000))
@settings(max_examples=50)
def test_negative_prices_are_rejected(items, index, negative):
    items = [dict(i) for i in items]
    items[index % len(items)]["price"] = Decimal(-negative) / 100

    with pytest.raises(ValidationError, match="non-negative"):
        Receipt(items=items)


@given(items=items)
@settings(max_examples=100)
def test_plain_dict_round_trips(items):
    receipt = Receipt(date="2026-01-15", items=items, total=sum(i["price"] for i in items))

    again = Receipt(**receipt.to_plain_dict())

    assert again.total == receipt.total
    assert [i.price for i in again.items] == [i.price for i in receipt.items]


@given(items=items, seed=st.randoms(use_true_random=False))
@settings(max_examples=100)
def test_content_hash_ignores_item_order_and_description_case(items, seed):
    data = {"date": "2026-01-15", "total": float(sum(i["price"] for i in items)),
            "items": [{"description": i["description"], "price": float(i["price"])} for i in items]}
    shuffled = [dict(i, description=i["description"].upper()) for i in data["items"]]
    seed.shuffle(shuffled)

    assert calculate_receipt_data_hash(data) == calculate_receipt_data_hash(dict(data, items=shuffled))


@given(items=items, bump=st.integers(min_value=1, max_value=10_000).map(lambda c: c / 100))
@settings(max_examples=100)
def test_content_hash_changes_with_the_total_or_date(items, bump):
    data = {"date": "2026-01-15", "total": float(sum(i["price"] for i in items)),
            "items": [{"description": i["description"], "price": float(i["price"])} for i in items]}

    original = calculate_receipt_data_hash(data)

    assert calculate_receipt_data_hash(dict(data, total=data["total"] + bump)) != original
    assert calculate_receipt_data_hash(dict(data, date="2026-01-16")) != original
