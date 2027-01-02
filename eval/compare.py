"""Compare two eval runs (results JSON files from run_eval) receipt by receipt.

    python -m eval.compare eval/results/A.json eval/results/B.json

For every receipt in both files (matched by id), one line:

    <id>  <outcome A> → <outcome B>  total <ok|wrong|n/a> → ...  F1 <A> → <B>  [better|worse|mixed]

The marker compares "total ok" and price F1 only (outcome is not a score: a success can be
a false success): better when one of them improves and neither gets worse, worse the other
way round, mixed when one improves and the other gets worse, nothing when both are equal.

Then the summary side by side, with the delta (B - A). It is recomputed over the receipts
in both files, with the same aggregation as run_eval, so the two columns compare the same
receipts. Receipts found in only one file are listed by id, and each file's meta (dataset,
OCR mode, start time) is shown.

Reads the results files only (no API calls, no .env). Prints ids, outcomes and scores only:
never item names, prices, merchants, totals or dates.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval.metrics import aggregate

EPSILON = 1e-9

# (label, summary key, kind): kind "pct" = rate shown as %, delta in points
SUMMARY_ROWS = [
    ("success", "success_rate", "pct"),
    ("partial", "partial_rate", "pct"),
    ("failure", "failure_rate", "pct"),
    ("false success", "false_success_rate", "pct"),
    ("total correct", "total_correct_rate", "pct"),
    ("mean price F1", "mean_price_f1", "f1"),
    ("date correct", "date_correct_rate", "pct"),
    ("mean cost", "mean_cost", "usd"),
    ("mean seconds", "mean_seconds", "s"),
]


def load(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not isinstance(data.get("receipts"), list):
        raise ValueError(f"{path} is not a run_eval results file")
    return data


def by_id(results: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {record["id"]: record["metrics"] for record in results["receipts"]}


def _ok(value: Optional[bool]) -> str:
    return "n/a" if value is None else ("ok" if value else "wrong")


def _f1(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}"


def _direction(a: Any, b: Any) -> int:
    """+1 if b is better than a, -1 if worse, 0 if equal or not comparable (None on a side)."""
    if a is None or b is None:
        return 0
    a, b = float(a), float(b)
    return 0 if abs(b - a) <= EPSILON else (1 if b > a else -1)


def marker(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    changes = {_direction(a.get("total_correct"), b.get("total_correct")),
               _direction(a.get("price_f1"), b.get("price_f1"))}
    if 1 in changes and -1 in changes:
        return "mixed"
    if 1 in changes:
        return "better"
    if -1 in changes:
        return "worse"
    return ""


def receipt_line(receipt_id: str, a: Dict[str, Any], b: Dict[str, Any]) -> str:
    line = (f"{receipt_id}  {a.get('outcome')} → {b.get('outcome')}  "
            f"total {_ok(a.get('total_correct'))} → {_ok(b.get('total_correct'))}  "
            f"F1 {_f1(a.get('price_f1'))} → {_f1(b.get('price_f1'))}")
    mark = marker(a, b)
    return f"{line}  [{mark}]" if mark else line


def _value(value: Optional[float], kind: str) -> str:
    if value is None:
        return "-"
    return {"pct": f"{value * 100:.0f}%", "f1": f"{value:.2f}", "usd": f"${value:.4f}", "s": f"{value:.1f}s"}[kind]


def _delta(a: Optional[float], b: Optional[float], kind: str) -> str:
    if a is None or b is None:
        return "-"
    d = b - a
    return {"pct": f"{d * 100:+.0f} pts", "f1": f"{d:+.2f}", "usd": f"{d:+.4f}", "s": f"{d:+.1f}s"}[kind]


def summary_lines(a_rows: List[Dict[str, Any]], b_rows: List[Dict[str, Any]]) -> List[str]:
    a_sum, b_sum = aggregate(a_rows)["overall"], aggregate(b_rows)["overall"]
    lines = [f"{'':16}{'A':>10}{'B':>10}{'B - A':>12}"]
    for label, key, kind in SUMMARY_ROWS:
        lines.append(f"{label:16}{_value(a_sum[key], kind):>10}{_value(b_sum[key], kind):>10}"
                     f"{_delta(a_sum[key], b_sum[key], kind):>12}")
    return lines


def meta_line(name: str, path: Path, results: Dict[str, Any]) -> str:
    meta = results.get("meta", {})
    ocr = meta.get("ocr") or "auto (not recorded)"
    return (f"{name}: {Path(path).name}  dataset {meta.get('dataset', '?')}, ocr {ocr}, "
            f"started {meta.get('started_at', '?')}, {len(results['receipts'])} receipts")


def compare(path_a: Path, path_b: Path, log=print) -> Tuple[int, int, int]:
    """Print the comparison. Returns (in both, only in A, only in B)."""
    results_a, results_b = load(path_a), load(path_b)
    a, b = by_id(results_a), by_id(results_b)
    both = sorted(set(a) & set(b))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))

    log(meta_line("A", path_a, results_a))
    log(meta_line("B", path_b, results_b))
    if results_a.get("meta", {}).get("dataset") != results_b.get("meta", {}).get("dataset"):
        log("Note: the two runs are on different datasets")
    log("")
    for receipt_id in both:
        log(receipt_line(receipt_id, a[receipt_id], b[receipt_id]))
    markers = [marker(a[i], b[i]) for i in both]
    log("")
    log(f"{len(both)} receipts in both: {markers.count('better')} better, {markers.count('worse')} worse, "
        f"{markers.count('mixed')} mixed, {markers.count('')} unchanged")
    if only_a:
        log(f"Only in A ({len(only_a)}): {', '.join(only_a)}")
    if only_b:
        log(f"Only in B ({len(only_b)}): {', '.join(only_b)}")
    if both:
        log("")
        log(f"Summary over the {len(both)} receipts in both:")
        for line in summary_lines([a[i] for i in both], [b[i] for i in both]):
            log(line)
    return len(both), len(only_a), len(only_b)


def main(argv=None, log=print) -> int:
    parser = argparse.ArgumentParser(description="Compare two run_eval results files")
    parser.add_argument("a", type=Path, help="results JSON (A, e.g. the baseline)")
    parser.add_argument("b", type=Path, help="results JSON (B, the change)")
    args = parser.parse_args(argv)
    compare(args.a, args.b, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
