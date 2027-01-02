"""Accuracy, cost and speed metrics: the pipeline's answer for a receipt vs its label.

Pure functions. A prediction is a dict:

    {"outcome": "success" | "partial" | "failure",
     "total": Decimal | None, "items": [{"name": str, "price": Decimal | None}],
     "merchant": str | None, "date": str | None,
     "retries": [str], "ocr_methods": [str], "vision_calls": int, "vision_truncated": bool,
     "vision_strips": int, "total_grounded": bool | None,
     "parse_input_tokens": int, "parse_output_tokens": int,
     "vision_input_tokens": int, "vision_output_tokens": int,
     "estimated_cost": float, "seconds": float, "error": str | None}

A label is the dict from eval.labels (Decimals).

Fields are scored only where the label has them: a per-receipt metric is None when its
field isn't labeled (total, items with prices, merchant, date), and each rate is over the
receipts where it isn't None. A missing label field is a gap in the label, not a pipeline
error, so it never makes a receipt a false success.
"""

import re
import statistics
from collections import Counter
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple

THOUSAND = Decimal(1000)
MERCHANT_MATCH = 0.8  # normalized similarity at or above this counts as the right merchant


def _prices(items: Iterable[Dict[str, Any]]) -> List[Decimal]:
    return [item["price"] for item in items if item.get("price") is not None]


def normalize_name(name: Any) -> str:
    """Lowercase, punctuation to spaces, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(name or "").lower()).split())


def name_similarity(a: Any, b: Any) -> float:
    return SequenceMatcher(None, normalize_name(a), normalize_name(b)).ratio()


def price_scores(label_prices: List[Decimal], predicted_prices: List[Decimal]) -> Tuple[float, float, float]:
    """Precision, recall, F1 of item prices compared as multisets.

    Both empty is a perfect match (1, 1, 1); predicting nothing for a labeled receipt
    scores 0 recall (and 0 precision); predicting items for a receipt labeled with none
    scores 0 precision (and 0 recall).
    """
    if not label_prices and not predicted_prices:
        return 1.0, 1.0, 1.0
    matches = sum((Counter(label_prices) & Counter(predicted_prices)).values())
    precision = matches / len(predicted_prices) if predicted_prices else 0.0
    recall = matches / len(label_prices) if label_prices else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def matched_name_similarity(label_items: List[Dict[str, Any]],
                            predicted_items: List[Dict[str, Any]]) -> Optional[float]:
    """Mean name similarity over items paired by equal price (best names paired first).

    None when no item prices match.
    """
    scores = []
    by_price: Dict[Decimal, List[str]] = {}
    for item in predicted_items:
        if item.get("price") is not None:
            by_price.setdefault(item["price"], []).append(item.get("name", ""))
    label_by_price: Dict[Decimal, List[str]] = {}
    for item in label_items:
        if item.get("price") is not None:
            label_by_price.setdefault(item["price"], []).append(item.get("name", ""))
    for price, label_names in label_by_price.items():
        candidates = list(by_price.get(price, []))
        pairs = sorted(((name_similarity(l, p), i, j) for i, l in enumerate(label_names)
                        for j, p in enumerate(candidates)), reverse=True)
        used_label, used_pred = set(), set()
        for score, i, j in pairs:
            if i not in used_label and j not in used_pred:
                used_label.add(i)
                used_pred.add(j)
                scores.append(score)
    return sum(scores) / len(scores) if scores else None


def item_x1000_matches(label_prices: List[Decimal], predicted_prices: List[Decimal]) -> int:
    """How many predicted item prices, times 1000, equal a label price (as multisets)."""
    return sum((Counter(label_prices) & Counter(p * THOUSAND for p in predicted_prices)).values())


def _iso_date(value: Any) -> Optional[str]:
    from eval.labels import parse_iso_date
    return parse_iso_date(value)


def score_receipt(label: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Per-receipt metrics (None = the label doesn't have that field)."""
    label_total, predicted_total = label.get("total"), prediction.get("total")
    total_correct = total_x1000 = None
    if label_total is not None:
        total_correct = predicted_total is not None and predicted_total == label_total
        total_x1000 = (not total_correct and predicted_total is not None
                       and predicted_total * THOUSAND == label_total)

    label_items, predicted_items = label.get("items", []), prediction.get("items", [])
    label_prices, predicted_prices = _prices(label_items), _prices(predicted_items)
    precision = recall = f1 = None
    if label_prices:
        precision, recall, f1 = price_scores(label_prices, predicted_prices)

    merchant_similarity = merchant_correct = None
    if label.get("merchant"):
        merchant_similarity = name_similarity(label["merchant"], prediction.get("merchant"))
        merchant_correct = bool(prediction.get("merchant")) and merchant_similarity >= MERCHANT_MATCH

    date_correct = None
    if label.get("date"):
        date_correct = _iso_date(prediction.get("date")) == _iso_date(label["date"])

    outcome = prediction.get("outcome", "failure")
    wrong = total_correct is False or (f1 is not None and f1 < 1.0)
    return {
        "outcome": outcome,
        "has_savings": bool(label.get("has_savings")),
        "labeled_total": label_total is not None,
        "labeled_items": bool(label_prices),
        "labeled_merchant": bool(label.get("merchant")),
        "labeled_date": bool(label.get("date")),
        "total_correct": total_correct,
        "total_x1000": total_x1000,
        "item_count_diff": len(predicted_items) - len(label_items),
        "predicted_item_prices": len(predicted_prices),
        "item_x1000_matches": item_x1000_matches(label_prices, predicted_prices),
        "price_precision": precision,
        "price_recall": recall,
        "price_f1": f1,
        "name_similarity": matched_name_similarity(label_items, predicted_items),
        "merchant_similarity": merchant_similarity,
        "merchant_correct": merchant_correct,
        "date_correct": date_correct,
        "false_success": outcome == "success" and wrong,
        "retries": list(prediction.get("retries", [])),
        "ocr_methods": list(prediction.get("ocr_methods", [])),
        "vision_calls": int(prediction.get("vision_calls", 0)),
        "vision_truncated": prediction.get("vision_truncated") is True,
        "vision_strips": int(prediction.get("vision_strips", 0) or 0),
        "total_grounded": prediction.get("total_grounded") if isinstance(prediction.get("total_grounded"), bool) else None,
        "parse_input_tokens": int(prediction.get("parse_input_tokens", 0)),
        "parse_output_tokens": int(prediction.get("parse_output_tokens", 0)),
        "vision_input_tokens": int(prediction.get("vision_input_tokens", 0)),
        "vision_output_tokens": int(prediction.get("vision_output_tokens", 0)),
        "estimated_cost": float(prediction.get("estimated_cost", 0.0)),
        "seconds": float(prediction.get("seconds", 0.0)),
        "error": prediction.get("error"),
    }


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _median(values: List[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def _rate(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    """Share of True among the rows where `key` is scored (not None)."""
    scored = [row[key] for row in rows if row.get(key) is not None]
    return sum(1 for value in scored if value) / len(scored) if scored else None


def _scored(rows: List[Dict[str, Any]], key: str) -> List[float]:
    return [row[key] for row in rows if row.get(key) is not None]


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    outcomes = Counter(row["outcome"] for row in rows)
    successes = [row for row in rows if row["outcome"] == "success"]
    predicted_prices = sum(row.get("predicted_item_prices", 0) for row in rows)
    costs, seconds = [row["estimated_cost"] for row in rows], [row["seconds"] for row in rows]
    retry_counts = Counter(strategy for row in rows for strategy in row["retries"])
    ocr_counts = Counter(method for row in rows for method in row["ocr_methods"])
    return {
        "receipts": n,
        "outcomes": dict(outcomes),
        "success_rate": outcomes["success"] / n if n else None,
        "partial_rate": outcomes["partial"] / n if n else None,
        "failure_rate": outcomes["failure"] / n if n else None,
        "total_correct_rate": _rate(rows, "total_correct"),
        "total_x1000_rate": _rate(rows, "total_x1000"),
        "item_x1000_rate": (sum(row.get("item_x1000_matches", 0) for row in rows) / predicted_prices
                            if predicted_prices else None),
        "merchant_correct_rate": _rate(rows, "merchant_correct"),
        "mean_merchant_similarity": _mean(_scored(rows, "merchant_similarity")),
        "date_correct_rate": _rate(rows, "date_correct"),
        "labeled": {field: sum(1 for row in rows if row.get(f"labeled_{field}"))
                    for field in ("total", "items", "merchant", "date")},
        "false_success_rate": _rate(rows, "false_success"),
        "false_success_share_of_successes": _rate(successes, "false_success"),
        "mean_abs_item_count_diff": _mean([abs(row["item_count_diff"]) for row in rows]),
        "mean_price_precision": _mean(_scored(rows, "price_precision")),
        "mean_price_recall": _mean(_scored(rows, "price_recall")),
        "mean_price_f1": _mean(_scored(rows, "price_f1")),
        "mean_name_similarity": _mean(_scored(rows, "name_similarity")),
        "retries": dict(retry_counts),
        "ocr_methods": dict(ocr_counts),
        "vision_calls": sum(row["vision_calls"] for row in rows),
        "vision_truncated": sum(1 for row in rows if row.get("vision_truncated")),
        "vision_strips": sum(row.get("vision_strips", 0) for row in rows),
        "ungrounded_totals": sum(1 for row in rows if row.get("total_grounded") is False),
        "parse_input_tokens": sum(row["parse_input_tokens"] for row in rows),
        "parse_output_tokens": sum(row["parse_output_tokens"] for row in rows),
        "vision_input_tokens": sum(row["vision_input_tokens"] for row in rows),
        "vision_output_tokens": sum(row["vision_output_tokens"] for row in rows),
        "total_cost": sum(costs),
        "mean_cost": _mean(costs),
        "median_cost": _median(costs),
        "mean_seconds": _mean(seconds),
        "median_seconds": _median(seconds),
    }


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Overall summary, plus the same summary split by has_savings."""
    return {
        "overall": _summary(rows),
        "with_savings": _summary([row for row in rows if row["has_savings"]]),
        "without_savings": _summary([row for row in rows if not row["has_savings"]]),
    }
