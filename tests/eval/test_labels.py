"""CORD ground truth -> our label format; money strings -> Decimals (invented examples)."""

import json
from decimal import Decimal

import pytest

from eval.labels import convert_cord, label_from_json, label_to_json, parse_amount, parse_quantity, read_label, write_label


@pytest.mark.parametrize("text, expected", [
    ("25.000", Decimal("25000")),
    ("25,000", Decimal("25000")),
    ("Rp 25.000", Decimal("25000")),
    ("Rp25.000", Decimal("25000")),
    ("IDR 25,000", Decimal("25000")),
    ("@12.500", Decimal("12500")),
    ("1.250.000", Decimal("1250000")),
    ("17500", Decimal("17500")),
    ("-60.000", Decimal("-60000")),
    ("(5.000)", Decimal("-5000")),
    ("2.00", Decimal("2.00")),
    ("1.250,50", Decimal("1250.50")),
    ("1,250.50", Decimal("1250.50")),
    (" 9.000 ", Decimal("9000")),
    (12000, Decimal("12000")),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", [None, "", "Rp", "abc", "12.3456", "1.25.000", "12a00", True, "1.250,5000"])
def test_unparsable_amounts_are_none(text):
    assert parse_amount(text) is None


def test_list_values_use_the_first_parsable_one():
    assert parse_amount(["x", "15.000", "20.000"]) == Decimal("15000")


@pytest.mark.parametrize("text, expected", [("2", 2), ("2.00", 2), ("2x", 2), ("x 3", 3), ("1 X", 1)])
def test_parse_quantity(text, expected):
    assert parse_quantity(text) == Decimal(expected)


def ground_truth(menu, sub_total=None, total=None):
    gt = {"menu": menu}
    if sub_total is not None:
        gt["sub_total"] = sub_total
    if total is not None:
        gt["total"] = total
    return json.dumps({"gt_parse": gt, "meta": {"image_id": 7}})


def test_convert_list_menu_with_totals():
    label = convert_cord(ground_truth(
        [{"nm": "ICED TEA", "cnt": "2", "price": "30.000"}, {"nm": "FRIED RICE", "cnt": "1", "price": "45,000"}],
        sub_total={"subtotal_price": "75.000", "tax_price": "7.500"},
        total={"total_price": "82.500", "cashprice": "100.000", "changeprice": "17.500"}))

    assert label == {
        "items": [{"name": "ICED TEA", "quantity": Decimal(2), "price": Decimal(30000)},
                  {"name": "FRIED RICE", "quantity": Decimal(1), "price": Decimal(45000)}],
        "subtotal": Decimal(75000), "discount": None, "tax": Decimal(7500), "tip": None, "total": Decimal(82500),
        "currency": "IDR", "has_discount": False, "merchant": None, "date": None, "verified": None,
    }


def test_single_item_menu_is_a_dict():
    label = convert_cord(ground_truth({"nm": "NOODLE SOUP", "cnt": "1", "price": "28.000"},
                                      total={"total_price": "28.000"}))

    assert label["items"] == [{"name": "NOODLE SOUP", "quantity": Decimal(1), "price": Decimal(28000)}]
    assert label["total"] == Decimal(28000)


def test_discounts_are_flagged():
    receipt_discount = convert_cord(ground_truth([{"nm": "CAKE", "price": "20.000"}],
                                                 sub_total={"discount_price": "-5.000"}))
    item_discount = convert_cord(ground_truth([{"nm": "CAKE", "price": "20.000", "discountprice": "2.000"}]))
    zero_discount = convert_cord(ground_truth([{"nm": "CAKE", "price": "20.000"}],
                                              sub_total={"discount_price": "0"}))

    assert receipt_discount["has_discount"] is True and receipt_discount["discount"] == Decimal(-5000)
    assert item_discount["has_discount"] is True
    assert zero_discount["has_discount"] is False


def test_missing_parts_and_odd_shapes():
    label = convert_cord(ground_truth(
        [{"nm": ["CHICKEN", "WINGS"], "price": ["18.000"]}, {"num": "12"}, {"nm": "WATER"},
         {"nm": "SAUCE", "price": "3.000", "sub_nm": "EXTRA", "sub_price": "1.000"}]))

    assert label["items"] == [
        {"name": "CHICKEN WINGS", "quantity": None, "price": Decimal(18000)},
        {"name": "WATER", "quantity": None, "price": None},
        {"name": "SAUCE", "quantity": None, "price": Decimal(3000)},   # add-ons aren't items
    ]
    assert label["total"] is None and label["subtotal"] is None


def test_label_files_round_trip(tmp_path):
    label = convert_cord(ground_truth([{"nm": "TEA", "cnt": "1", "price": "8.000"}],
                                      sub_total={"discount_price": "-1.000"}, total={"total_price": "7.000"}))
    path = tmp_path / "label.json"

    write_label(path, label, extra={"image": "test-0000.jpg"})

    stored = json.loads(path.read_text())
    assert stored["total"] == "7000" and stored["items"][0]["price"] == "8000"
    assert stored["image"] == "test-0000.jpg"
    assert read_label(path) == {**label, "image": "test-0000.jpg"}
    assert label_from_json(label_to_json(label)) == label


# -- optional fields (private set) ------------------------------------------------------------

def test_private_label_with_the_new_fields(tmp_path):
    path = tmp_path / "private.json"
    path.write_text(json.dumps({
        "merchant": "  Maple Corner Bakery ", "date": "2026-03-14", "items": [
            {"name": "Sourdough Loaf", "quantity": "1", "price": "6.50"}],
        "subtotal": "6.50", "discount": None, "tax": "0.52", "tip": "1.25", "total": "8.27",
        "has_discount": False, "verified": True, "draft_model": "gpt-4o"}))

    label = read_label(path, default_currency="USD")

    assert label["merchant"] == "Maple Corner Bakery" and label["date"] == "2026-03-14"
    assert label["tip"] == Decimal("1.25") and label["total"] == Decimal("8.27")
    assert label["items"][0]["price"] == Decimal("6.50")
    assert label["currency"] == "USD" and label["verified"] is True
    assert label["draft_model"] == "gpt-4o"


def test_labels_without_the_new_fields_still_load(tmp_path):
    path = tmp_path / "cord-style.json"
    path.write_text(json.dumps({"items": [{"name": "TEA", "quantity": "1", "price": "8000"}],
                                "subtotal": None, "discount": None, "tax": None, "total": "8000",
                                "currency": "IDR", "has_discount": False}))

    label = read_label(path)

    assert (label["merchant"], label["date"], label["tip"], label["verified"]) == (None, None, None, None)
    assert label["currency"] == "IDR" and label["total"] == Decimal(8000)


@pytest.mark.parametrize("value, expected", [
    ("2026-03-14", "2026-03-14"), ("2026-03-14T10:22:00", "2026-03-14"),
    ("03/14/2026", None), ("2026-13-01", None), ("", None), (None, None), (20260314, None)])
def test_dates_load_only_as_iso(tmp_path, value, expected):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"items": [], "date": value, "verified": "yes"}))

    label = read_label(path, default_currency="USD")

    assert label["date"] == expected
    assert label["verified"] is None   # only a real boolean counts
    assert label["currency"] == "USD"
