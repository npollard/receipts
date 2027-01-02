"""Run the real pipeline on the downloaded CORD subset and score it against the labels.

    python -m eval.run_eval                  # first 20 receipts of eval/data/cord/test
    python -m eval.run_eval --limit 50 --split test --data-dir eval/data/cord
    python -m eval.run_eval --dataset private   # verified labels in eval/data/private
    python -m eval.run_eval --ocr vision        # force the OCR method: auto (default), easyocr, vision
    python -m eval.run_eval --save-ocr          # also keep each receipt's OCR text (local only)

Same OCR, parser and validation as main.py, with no database (nothing saved, no
duplicate checks), one image at a time. This makes paid OpenAI calls. Results go to
eval/results/<UTC timestamp>.json (per receipt and aggregated; they contain receipt
contents, so they stay on this machine); a summary table is printed.

Printed output never contains receipt contents: per-receipt lines show only the id,
outcome, total ok/wrong, price F1, cost and seconds, and the summary table holds only
aggregate numbers, so it is safe to paste. For the private set, library log messages
(which can quote parse errors) are muted; errors are kept in the results file.
"""

# Load .env first, like main.py: config reads its settings from the environment on import.
from dotenv import load_dotenv

load_dotenv()

from config.runtime_config import create_config_from_env, enforce_thread_limits

_runtime_config = create_config_from_env()
enforce_thread_limits(_runtime_config)

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.images import find_images
from eval.labels import CURRENCY, PRIVATE_CURRENCY, label_to_json, read_label
from eval.metrics import aggregate, score_receipt

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = EVAL_DIR / "data" / "cord"
DEFAULT_PRIVATE_DIR = EVAL_DIR / "data" / "private"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"

# Rough price of one parse call, from docs/dev-notes.md (gpt-4o-mini).
PARSE_COST = 0.0003

# Vision OCR sends the receipt in strips (core.images.split_into_strips), so its cost comes from
# OpenAI's image tile math rather than a flat price per call: at detail "high" each image is
# scaled (fit 2048 x 2048, shortest side 768) and costs a base plus a count per 512 px tile.
# These are gpt-4o-mini's image token counts and input price; the reply's tokens are not included.
VISION_IMAGE_BASE_TOKENS = 2833
VISION_TILE_TOKENS = 5667
VISION_INPUT_PRICE_PER_M = 0.15
TYPICAL_PHOTO = (3024, 4032)  # a phone photo, portrait


def image_tokens(width: int, height: int) -> int:
    """Input tokens of one image at detail "high" (gpt-4o-mini)."""
    from core.images import openai_high_detail_size
    scaled_w, scaled_h = openai_high_detail_size(width, height)
    tiles = math.ceil(scaled_w / 512) * math.ceil(scaled_h / 512)
    return VISION_IMAGE_BASE_TOKENS + tiles * VISION_TILE_TOKENS


def vision_call_cost(width: int, height: int) -> Tuple[float, int]:
    """(USD of the images, strip count) of one Vision OCR call on an image of this size."""
    from core.images import strip_boxes
    boxes = strip_boxes(width, height)
    tokens = sum(image_tokens(width, bottom - top) for top, bottom in boxes)
    return tokens * VISION_INPUT_PRICE_PER_M / 1_000_000, len(boxes)


VISION_COST, TYPICAL_STRIPS = vision_call_cost(*TYPICAL_PHOTO)
MAX_PARSES_PER_RECEIPT = 3  # 1 parse + up to 2 retries
MAX_VISION_PER_RECEIPT = 1  # OCR-stage fallback or parser re-OCR, never both

OUTCOMES = {"SUCCESS": "success", "PARTIAL": "partial"}


def find_receipts(data_dir: Path, split: str, limit: int) -> List[Tuple[Path, Path]]:
    """(image, label) pairs from data_dir/split, in name order, at most `limit`."""
    folder = Path(data_dir) / split
    images = _images_by_stem(folder)
    pairs = [(images[label.stem], label) for label in sorted(folder.glob("*.json")) if label.stem in images]
    return pairs[:limit]


def _images_by_stem(folder: Path) -> Dict[str, Path]:
    """Supported images (core.images, suffix in any case) by file stem; the first by name wins."""
    images: Dict[str, Path] = {}
    for image in find_images(folder):
        images.setdefault(image.stem, image)
    return images


def find_private_receipts(data_dir: Path, limit: int) -> Tuple[List[Tuple[Path, Path]], int]:
    """(image, label) pairs with "verified": true, in name order, at most `limit`;
    plus how many labeled images were skipped as unverified."""
    images_dir, labels_dir = Path(data_dir) / "images", Path(data_dir) / "labels"
    pairs, unverified = [], 0
    images = _images_by_stem(images_dir)
    for label_path in sorted(labels_dir.glob("*.json")):
        if label_path.stem not in images:
            continue
        if read_label(label_path, PRIVATE_CURRENCY).get("verified") is not True:
            unverified += 1
            continue
        pairs.append((images[label_path.stem], label_path))
    return pairs[:limit], unverified


OCR_MODES = ("auto", "easyocr", "vision")


def estimate_cost(receipts: int, ocr_mode: str = "auto") -> Tuple[float, float]:
    """(typical, worst case) USD for the OCR mode.

    auto: one parse each; at worst every retry plus one Vision call (fallback or re-OCR).
    easyocr: no Vision at all; at worst every retry.
    vision: one Vision call and one parse each; at worst every retry (no re-OCR after Vision).
    """
    worst_parses = receipts * MAX_PARSES_PER_RECEIPT * PARSE_COST
    if ocr_mode == "easyocr":
        return receipts * PARSE_COST, worst_parses
    if ocr_mode == "vision":
        return receipts * (PARSE_COST + VISION_COST), worst_parses + receipts * VISION_COST
    return receipts * PARSE_COST, worst_parses + receipts * MAX_VISION_PER_RECEIPT * VISION_COST


def _decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def prediction_from_result(result, seconds: float) -> Dict[str, Any]:
    """A PipelineResult as the prediction dict eval.metrics expects."""
    data = result.receipt_data if isinstance(result.receipt_data, dict) else {}
    items = data.get("items") if isinstance(data.get("items"), list) else []
    usage = result.token_usage
    return {
        "outcome": OUTCOMES.get(result.status.name, "failure"),
        "total": _decimal(data.get("total")),
        "merchant": data.get("merchant") if isinstance(data.get("merchant"), str) else None,
        "date": data.get("date") if isinstance(data.get("date"), str) else None,
        "items": [{"name": str(item.get("description", "")), "price": _decimal(item.get("price"))}
                  for item in items if isinstance(item, dict)],
        "retries": list(result.retries),
        "ocr_methods": list(result.ocr_attempted_methods),
        "vision_calls": result.ocr_attempted_methods.count("vision"),
        "vision_truncated": getattr(result, "vision_truncated", False) is True,
        "vision_strips": getattr(result, "vision_strips", 0),
        "total_grounded": grounded if isinstance(grounded := getattr(result, "total_grounded", None), bool) else None,
        "parse_input_tokens": usage.input_tokens - result.vision_input_tokens,
        "parse_output_tokens": usage.output_tokens - result.vision_output_tokens,
        "vision_input_tokens": result.vision_input_tokens,
        "vision_output_tokens": result.vision_output_tokens,
        "estimated_cost": usage.get_estimated_cost(),
        "seconds": seconds,
        "error": result.error,
    }


def crash_prediction(error: Exception, seconds: float) -> Dict[str, Any]:
    return {"outcome": "failure", "total": None, "items": [], "seconds": seconds,
            "error": f"{type(error).__name__}: {error}"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _ok(value: Optional[bool]) -> str:
    return "n/a" if value is None else ("ok" if value else "wrong")


def receipt_line(number: int, count: int, receipt_id: str, metrics: Dict[str, Any]) -> str:
    """One progress line: id, outcome, total ok/wrong, price F1, cost, seconds. No contents."""
    f1 = metrics["price_f1"]
    return (f"[{number}/{count}] {receipt_id}: {metrics['outcome']}, total {_ok(metrics['total_correct'])}, "
            f"price F1 {'-' if f1 is None else f'{f1:.2f}'}, ${metrics['estimated_cost']:.4f}, "
            f"{metrics['seconds']:.1f}s")


def save_ocr_text(folder: Path, receipt_id: str, result) -> Path:
    """Write the text the parser's kept result came from, under a short header.

    The header holds the OCR method(s), the text length and whether a Vision reply was cut off
    at max_tokens. None of it is ever printed: the files hold receipt contents.
    """
    text = (result.ocr_text or "") if result is not None else ""
    if result is None:
        header = ["ocr method: none (the receipt crashed before OCR text was kept)"]
    else:
        attempted = ", ".join(result.ocr_attempted_methods) or "none"
        header = [f"ocr method: {result.ocr_method} (attempted: {attempted})"]
    header += [f"text length: {len(text)}",
               f"vision strips: {result.vision_strips if result is not None else 0}",
               f"vision reply cut off: {'yes' if result is not None and result.vision_truncated else 'no'}"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{receipt_id}.txt"
    path.write_text("".join(f"# {line}\n" for line in header) + "# ----\n" + text + "\n", encoding="utf-8")
    return path


def evaluate(receipts: List[Tuple[Path, Path]], processor, log=print,
             clock: Callable[[], float] = time.perf_counter,
             currency: str = CURRENCY, ocr_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Process each image and score it. A crash is recorded as a failure; the run goes on.

    With ocr_dir, each receipt's OCR text is saved there (see save_ocr_text).
    """
    records = []
    for number, (image, label_path) in enumerate(receipts, start=1):
        label = read_label(label_path, currency)
        start = clock()
        result = None
        try:
            result = processor.process(str(image))
            prediction = prediction_from_result(result, clock() - start)
        except Exception as e:  # keep going: one bad receipt must not end the run
            prediction = crash_prediction(e, clock() - start)
        if ocr_dir is not None:
            save_ocr_text(ocr_dir, label_path.stem, result)
        metrics = score_receipt(label, prediction)
        records.append({"id": label_path.stem, "image": image.name, "label": label_to_json(label),
                        "prediction": _json_safe(prediction), "metrics": metrics})
        log(receipt_line(number, len(receipts), label_path.stem, metrics))
    return records


def _fmt(value: Optional[float], kind: str) -> str:
    if value is None:
        return "-"
    return {"pct": f"{value * 100:.0f}%", "f1": f"{value:.2f}", "usd": f"${value:.4f}",
            "s": f"{value:.1f}s"}[kind]


ACCURACY_COLUMNS = [
    ("n", "receipts", None), ("success", "success_rate", "pct"), ("partial", "partial_rate", "pct"),
    ("failure", "failure_rate", "pct"), ("false succ", "false_success_rate", "pct"),
    ("total ok", "total_correct_rate", "pct"), ("tot x1000", "total_x1000_rate", "pct"),
    ("item x1000", "item_x1000_rate", "pct"), ("price F1", "mean_price_f1", "f1"),
    ("merchant ok", "merchant_correct_rate", "pct"), ("merch sim", "mean_merchant_similarity", "f1"),
    ("date ok", "date_correct_rate", "pct"),
]
COST_COLUMNS = [
    ("lab total", ("labeled", "total"), None), ("lab items", ("labeled", "items"), None),
    ("lab merch", ("labeled", "merchant"), None), ("lab date", ("labeled", "date"), None),
    ("mean $", "mean_cost", "usd"), ("median $", "median_cost", "usd"),
    ("mean s", "mean_seconds", "s"), ("median s", "median_seconds", "s"),
]
GROUPS = (("overall", "overall"), ("with savings", "with_savings"), ("without savings", "without_savings"))


def _table(summary: Dict[str, Any], columns) -> List[str]:
    lines = [f"{'':18}" + "".join(f"{title:>12}" for title, _, _ in columns)]
    for name, key in GROUPS:
        part, cells = summary[key], []
        for _, field, kind in columns:
            value = part[field[0]][field[1]] if isinstance(field, tuple) else part[field]
            cells.append(str(value) if kind is None else _fmt(value, kind))
        lines.append(f"{name:18}" + "".join(f"{cell:>12}" for cell in cells))
    return lines


def summary_table(summary: Dict[str, Any]) -> str:
    """Aggregate numbers only (rates over labeled receipts; "lab" = receipts with that field labeled)."""
    overall = summary["overall"]
    lines = _table(summary, ACCURACY_COLUMNS) + [""] + _table(summary, COST_COLUMNS)
    lines.append(f"Total cost ${overall['total_cost']:.4f}; Vision calls {overall['vision_calls']} "
                 f"({overall['vision_truncated']} cut off at max_tokens); "
                 f"totals not in OCR text {overall['ungrounded_totals']}; "
                 f"retries {overall['retries'] or 'none'}")
    return "\n".join(lines)


def build_eval_processor(ocr_mode: str = "auto"):
    """The production pipeline (main.py's), without a database, with the given OCR mode."""
    from services.batch_service import build_processor
    return build_processor(database_url=None, user_id=None, ocr_mode=ocr_mode)


def main(argv=None, processor=None, results_dir: Path = DEFAULT_RESULTS_DIR, log=print,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> Optional[Path]:
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on downloaded CORD receipts")
    parser.add_argument("--dataset", choices=("cord", "private"), default="cord",
                        help="cord (default) or private (verified labels in eval/data/private)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help=f"default {DEFAULT_DATA_DIR} (cord) or {DEFAULT_PRIVATE_DIR} (private)")
    parser.add_argument("--split", default="test", help="cord only: subfolder of --data-dir (default: test)")
    parser.add_argument("--limit", type=int, default=20, help="first N receipts (default 20)")
    parser.add_argument("--save-ocr", action="store_true",
                        help="save each receipt's OCR text to <data dir>/debug/ocr/<run timestamp>/ (local only)")
    parser.add_argument("--ocr", choices=OCR_MODES, default="auto",
                        help="auto (default: EasyOCR, Vision as fallback), easyocr (no Vision), vision (Vision only)")
    args = parser.parse_args(argv)

    if args.dataset == "private":
        data_dir = args.data_dir or DEFAULT_PRIVATE_DIR
        receipts, unverified = find_private_receipts(data_dir, args.limit)
        currency, source = PRIVATE_CURRENCY, Path(data_dir)
        log(f"Skipped {unverified} unverified label(s); only labels with \"verified\": true are scored")
        if not receipts:
            log(f"No verified receipts in {source}. See eval/README.md")
            return None
        # Library log messages can quote parse errors; keep them off the screen (errors stay in the results).
        logging.disable(logging.ERROR)
    else:
        data_dir = args.data_dir or DEFAULT_DATA_DIR
        receipts = find_receipts(data_dir, args.split, args.limit)
        currency, source = CURRENCY, Path(data_dir) / args.split
        if not receipts:
            log(f"No receipts in {source}. Run: python -m eval.download_cord")
            return None
    typical, worst = estimate_cost(len(receipts), args.ocr)
    log(f"Evaluating {len(receipts)} receipts from {source} (ocr: {args.ocr})")
    typical_note = {"auto": "one parse each", "easyocr": "one parse each, no Vision",
                    "vision": "one Vision call and one parse each"}[args.ocr]
    worst_note = {"auto": "all retries and a Vision call", "easyocr": "all retries",
                  "vision": "all retries"}[args.ocr]
    log(f"Rough cost: about ${typical:.4f} ({typical_note}; ${PARSE_COST}/parse, "
        f"${VISION_COST:.4f}/Vision call); at most ${worst:.4f} if every receipt needs {worst_note}")
    if args.ocr != "easyocr":
        width, height = TYPICAL_PHOTO
        log(f"Vision cost grows with the strip count: ${VISION_COST:.4f} assumes a {width} x {height} photo "
            f"sent as {TYPICAL_STRIPS} strips (image tokens only)")

    started = now()
    stamp = started.strftime('%Y%m%dT%H%M%SZ')
    ocr_dir = Path(data_dir) / "debug" / "ocr" / stamp if args.save_ocr else None
    try:
        records = evaluate(receipts, processor or build_eval_processor(args.ocr), log=log, currency=currency,
                           ocr_dir=ocr_dir)
    finally:
        logging.disable(logging.NOTSET)
    summary = aggregate([record["metrics"] for record in records])

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{stamp}.json"
    path.write_text(json.dumps({
        "meta": {"dataset": "naver-clova-ix/cord-v2" if args.dataset == "cord" else "private",
                 "split": args.split if args.dataset == "cord" else None, "ocr": args.ocr,
                 "data_dir": str(data_dir), "receipts": len(records),
                 "started_at": started.isoformat(), "finished_at": now().isoformat()},
        "aggregate": summary,
        "receipts": records,
    }, indent=2, ensure_ascii=False, default=str) + "\n")

    log("")
    log(summary_table(summary))
    log(f"\nResults: {path}")
    if ocr_dir is not None:
        count = len(list(ocr_dir.glob("*.txt"))) if ocr_dir.is_dir() else 0
        log(f"OCR text: {count} file(s) in {ocr_dir} (local only: they hold receipt contents)")
    return path


if __name__ == "__main__":
    main()
    sys.exit(0)
