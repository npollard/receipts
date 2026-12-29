"""Eval metrics on invented receipts."""

from decimal import Decimal as D

import pytest

from eval.metrics import aggregate, matched_name_similarity, name_similarity, price_scores, score_receipt


def label(items, total, has_discount=False):
    return {"items": [{"name": n, "quantity": None, "price": None if p is None else D(p)} for n, p in items],
            "total": None if total is None else D(total), "has_discount": has_discount}


def prediction(items, total, outcome="success", **extra):
    return {"outcome": outcome, "items": [{"name": n, "price": None if p is None else D(p)} for n, p in items],
            "total": None if total is None else D(total), **extra}


def test_perfect_answer():
    gold = label([("Iced Tea", "15000"), ("Rice", "25000")], "40000")

    row = score_receipt(gold, prediction([("ICED TEA", "15000"), ("rice", "25000")], "40000"))

    assert row["total_correct"] and not row["total_x1000"]
    assert (row["price_precision"], row["price_recall"], row["price_f1"]) == (1.0, 1.0, 1.0)
    assert row["item_count_diff"] == 0
    assert row["name_similarity"] == 1.0
    assert row["false_success"] is False


def test_thousands_confusion_is_counted_separately():
    gold = label([("Tea", "15000")], "15000")

    row = score_receipt(gold, prediction([("Tea", "15")], "15.000"))

    assert row["total_correct"] is False
    assert row["total_x1000"] is True
    assert row["price_f1"] == 0.0
    assert row["false_success"] is True   # validated, but the answer is wrong


def test_duplicate_prices_are_a_multiset():
    gold = label([("Tea", "5000"), ("Tea", "5000"), ("Cake", "9000")], "19000")

    precision, recall, f1 = price_scores([D(5000), D(5000), D(9000)], [D(5000), D(9000), D(9000)])
    row = score_receipt(gold, prediction([("Tea", "5000"), ("Cake", "9000"), ("Cake", "9000")], "23000",
                                         outcome="partial"))

    assert (precision, recall) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert f1 == pytest.approx(2 / 3)
    assert row["false_success"] is False   # only a "success" can be a false success


def test_empty_items_and_missing_total():
    assert price_scores([], []) == (1.0, 1.0, 1.0)
    assert price_scores([D(1)], []) == (0.0, 0.0, 0.0)
    assert price_scores([], [D(1)]) == (0.0, 0.0, 0.0)

    row = score_receipt(label([("Tea", "5000")], None), prediction([], None, outcome="failure"))
    assert row["total_correct"] is None and row["total_x1000"] is None   # not labeled
    assert row["labeled_total"] is False and row["price_f1"] == 0.0
    assert row["item_count_diff"] == -1
    assert row["name_similarity"] is None
    assert row["false_success"] is False


def test_a_total_missing_from_the_label_is_a_label_gap_not_an_error():
    row = score_receipt(label([("Tea", "5000")], None), prediction([("Tea", "5000")], "5000"))

    assert row["total_correct"] is None and row["false_success"] is False


def test_items_without_prices_are_ignored_for_price_scores():
    row = score_receipt(label([("Tea", "5000"), ("Note", None)], "5000"), prediction([("Tea", "5000")], "5000"))

    assert row["price_f1"] == 1.0
    assert row["item_count_diff"] == -1


def test_name_similarity_pairs_best_names_within_a_price():
    gold = [{"name": "Lemon Tea", "price": D(5000)}, {"name": "Milk Tea", "price": D(5000)}]
    guess = [{"name": "MILK TEA", "price": D(5000)}, {"name": "LEMON T.", "price": D(5000)}]

    score = matched_name_similarity(gold, guess)

    assert score == pytest.approx((1.0 + name_similarity("Lemon Tea", "LEMON T.")) / 2)
    assert matched_name_similarity(gold, [{"name": "Tea", "price": D(1)}]) is None


def test_usage_fields_pass_through():
    row = score_receipt(label([], None), prediction([], None, outcome="failure", retries=["OCR_FALLBACK"],
                                                    ocr_methods=["easyocr", "vision"], vision_calls=1,
                                                    parse_input_tokens=900, parse_output_tokens=40,
                                                    vision_input_tokens=25000, vision_output_tokens=300,
                                                    estimated_cost=0.0042, seconds=4.5, error="boom"))

    assert row["retries"] == ["OCR_FALLBACK"] and row["vision_calls"] == 1
    assert (row["vision_input_tokens"], row["estimated_cost"], row["seconds"]) == (25000, 0.0042, 4.5)
    assert row["error"] == "boom"


def test_aggregate_rates_costs_and_discount_split():
    rows = [
        score_receipt(label([("A", "1000")], "1000"),
                      prediction([("A", "1000")], "1000", estimated_cost=0.0003, seconds=3.0)),
        score_receipt(label([("B", "2000")], "2000", has_discount=True),
                      prediction([("B", "2")], "2", estimated_cost=0.0006, seconds=5.0, retries=["LLM_SELF_CORRECTION"])),
        score_receipt(label([("C", "3000")], "2500", has_discount=True),
                      prediction([("C", "3000")], "3000", outcome="partial", estimated_cost=0.0042, seconds=10.0,
                                 ocr_methods=["easyocr", "vision"], vision_calls=1)),
    ]

    summary = aggregate(rows)
    overall = summary["overall"]

    assert overall["receipts"] == 3
    assert overall["outcomes"] == {"success": 2, "partial": 1}
    assert overall["success_rate"] == pytest.approx(2 / 3)
    assert overall["total_correct_rate"] == pytest.approx(1 / 3)
    assert overall["total_x1000_rate"] == pytest.approx(1 / 3)
    assert overall["false_success_rate"] == pytest.approx(1 / 3)
    assert overall["false_success_share_of_successes"] == 0.5
    assert overall["mean_price_f1"] == pytest.approx(2 / 3)
    assert overall["mean_cost"] == pytest.approx(0.0017)
    assert overall["median_cost"] == pytest.approx(0.0006)
    assert overall["median_seconds"] == 5.0
    assert overall["vision_calls"] == 1
    assert overall["retries"] == {"LLM_SELF_CORRECTION": 1}
    assert summary["with_discount"]["receipts"] == 2
    assert summary["without_discount"]["receipts"] == 1
    assert summary["without_discount"]["total_correct_rate"] == 1.0


def test_aggregate_of_nothing():
    summary = aggregate([])

    assert summary["overall"]["receipts"] == 0
    assert summary["overall"]["success_rate"] is None and summary["overall"]["mean_cost"] is None


# -- merchant, date, labeled fields, item x1000 -------------------------------------------------

def private_label(merchant=None, date=None, total="8.27", items=(("Sourdough Loaf", "6.50"),)):
    gold = label(list(items), total)
    gold.update(merchant=merchant, date=date)
    return gold


def test_merchant_fuzzy_match_and_exact_date():
    gold = private_label(merchant="Maple Corner Bakery", date="2026-03-14")

    close = score_receipt(gold, prediction([("Sourdough Loaf", "6.50")], "8.27",
                                           merchant="MAPLE CORNER BAKERY.", date="2026-03-14"))
    off = score_receipt(gold, prediction([("Sourdough Loaf", "6.50")], "8.27",
                                         merchant="Harbor Fish Market", date="2026-03-15"))
    missing = score_receipt(gold, prediction([], None))

    assert close["merchant_correct"] is True and close["merchant_similarity"] == 1.0
    assert close["date_correct"] is True
    assert off["merchant_correct"] is False and off["merchant_similarity"] < 0.8
    assert off["date_correct"] is False
    assert missing["merchant_correct"] is False and missing["date_correct"] is False


def test_unlabeled_fields_are_not_scored():
    row = score_receipt(private_label(total=None, items=()), prediction([("Bread", "3.00")], "3.00",
                                                                        merchant="Anything", date="2026-01-01"))

    assert (row["merchant_correct"], row["merchant_similarity"], row["date_correct"]) == (None, None, None)
    assert (row["total_correct"], row["price_f1"]) == (None, None)
    assert row["false_success"] is False
    assert not any(row[f"labeled_{field}"] for field in ("total", "items", "merchant", "date"))


def test_false_success_uses_labeled_fields_only():
    no_items = score_receipt(private_label(items=()), prediction([("Bread", "3.00")], "9.99"))
    right_total_no_items = score_receipt(private_label(items=()), prediction([("Bread", "8.27")], "8.27"))

    assert no_items["false_success"] is True              # the labeled total is wrong
    assert right_total_no_items["false_success"] is False  # items weren't labeled


def test_item_x1000_matches():
    gold = label([("Tea", "15000"), ("Tea", "15000"), ("Rice", "25000")], "55000")

    row = score_receipt(gold, prediction([("Tea", "15"), ("Rice", "25"), ("Cake", "9"), ("Tea", "15000")], "55"))

    assert row["item_x1000_matches"] == 2 and row["predicted_item_prices"] == 4
    assert row["total_x1000"] is True


def test_aggregate_rates_are_over_labeled_receipts_only():
    rows = [
        score_receipt(private_label(merchant="Maple Corner Bakery", date="2026-03-14"),
                      prediction([("Sourdough Loaf", "6.50")], "8.27", merchant="Maple Corner Bakery",
                                 date="2026-03-14")),
        score_receipt(private_label(merchant="Harbor Fish Market", date=None, total=None),
                      prediction([("Sourdough Loaf", "6.50")], "6.50", merchant="Harbor Fish")),
        score_receipt(label([("Tea", "15000")], "15000"), prediction([("Tea", "15")], "15")),
    ]

    overall = aggregate(rows)["overall"]

    assert overall["labeled"] == {"total": 2, "items": 3, "merchant": 2, "date": 1}
    assert overall["total_correct_rate"] == 0.5          # 1 of the 2 labeled totals
    assert overall["date_correct_rate"] == 1.0
    assert overall["merchant_correct_rate"] == 0.5       # "Harbor Fish" scores below 0.8
    assert 0.5 < overall["mean_merchant_similarity"] < 1.0
    assert overall["item_x1000_rate"] == pytest.approx(1 / 3)
    assert overall["false_success_rate"] == pytest.approx(1 / 3)
