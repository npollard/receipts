"""Draft labels for the private evaluation set with gpt-4o (paid; you run it).

    python -m eval.draft_labels                 # asks before spending
    python -m eval.draft_labels --limit 5 --yes

For each image in eval/data/private/images/ that has no eval/data/private/labels/<stem>.json,
sends the image straight to the model (not through the pipeline) and writes its transcription
as a draft label with "verified": false and "draft_model". An existing label file is never
overwritten, so a re-run sends only the images that still have no label.

A failed reply (cut off at max_tokens, a refusal, empty, or not valid JSON) or an API error is
reported by kind, finish_reason and output tokens, and the image is retried once (not when the
API says the request itself is invalid). A reply cut off at max_tokens ("length") is retried at
temperature 0.7, because at 0 the model repeats the same loop; other failures retry at 0. The raw reply of every failed attempt is saved to
eval/data/private/debug/<stem>.txt (gitignored, local only) for you to inspect. The run ends with
its token totals and a cost estimate from them.

A draft is a starting point only: check every field against the paper receipt, then set
"verified": true (see eval/README.md). Output names files only, never their contents.
"""

# Load .env first, like main.py, so OPENAI_API_KEY is set before the client is built.
from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.images import find_images, image_data_url
from eval.labels import PRIVATE_CURRENCY, parse_iso_date

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = EVAL_DIR / "data" / "private"
DEFAULT_MODEL = "gpt-4o"
COST_PER_RECEIPT = 0.01  # rough: one gpt-4o call with one receipt image
MAX_TOKENS = 4096        # plenty for one receipt; strict JSON output can otherwise loop to the limit
INPUT_PRICE_PER_M = 2.50   # gpt-4o, USD per 1M input tokens
OUTPUT_PRICE_PER_M = 10.00  # gpt-4o, USD per 1M output tokens
MAX_ATTEMPTS = 2           # one retry
TEMPERATURE = 0.0
LENGTH_RETRY_TEMPERATURE = 0.7  # at 0 a reply that ran to max_tokens repeats the same loop
# API errors with these statuses mean the request itself is wrong: retrying won't help.
NOT_RETRYABLE_STATUSES = (400, 401, 403, 404, 422)

PROMPT = (
    "Transcribe this receipt exactly as printed. Return the merchant name, the date as "
    "yyyy-mm-dd, every purchased item (name as printed, quantity, and the line's price), "
    "and the subtotal, order_credit, tax, tip and total. Use null for anything that is not printed "
    "or not readable; do not guess. Amounts are plain numbers in the receipt's currency, "
    "without symbols.\n"
    "Savings rule: an item's price is what was paid for that line after any savings printed "
    "against it (e.g. the \"You Pay\" column, not \"Price\"). A coupon line that names an item "
    "number is folded into that item's price and is not an item. Store savings lines (\"savings\", "
    "\"promotion\", \"promo\") are not items. `order_credit` is only for money off that names no item "
    "(e.g. money off the whole order, a bottle refund), as a positive amount; usually null. "
    "Bottle deposits and bag fees are items. A line printed several times is listed once per "
    "time it is printed. has_savings is true when the receipt shows any savings at all, even ones already in the "
    "item prices. The items minus order_credit plus tax plus tip should equal the total."
)

_NUMBER = {"type": ["number", "null"]}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "receipt_label",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["merchant", "date", "items", "subtotal", "order_credit", "tax", "tip", "total",
                         "has_savings"],
            "properties": {
                "merchant": {"type": ["string", "null"]},
                "date": {"type": ["string", "null"], "description": "yyyy-mm-dd"},
                "items": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["name", "quantity", "price"],
                    "properties": {"name": {"type": "string"}, "quantity": _NUMBER, "price": _NUMBER},
                }},
                "subtotal": _NUMBER, "order_credit": _NUMBER, "tax": _NUMBER, "tip": _NUMBER, "total": _NUMBER,
                "has_savings": {"type": "boolean"},
            },
        },
    },
}


def build_client():
    from openai import OpenAI
    return OpenAI()


def pending_images(data_dir: Path) -> List[Path]:
    """Supported images (core.images: HEIC too, suffix in any case), in name order, with no label yet."""
    labels_dir = Path(data_dir) / "labels"
    return [image for image in find_images(Path(data_dir) / "images")
            if not (labels_dir / f"{image.stem}.json").exists()]


def _money(value: Any) -> Optional[str]:
    """A number from the model as a plain decimal string ("12.34"), or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return str(number) if number.is_finite() else None


class DraftFailure(Exception):
    """One failed attempt. `raw` (the reply or error text) goes only to the debug file."""

    def __init__(self, kind: str, finish_reason: Optional[str] = None, input_tokens: int = 0,
                 output_tokens: int = 0, raw: str = "", retryable: bool = True):
        super().__init__(kind)
        self.kind, self.finish_reason, self.raw, self.retryable = kind, finish_reason, raw, retryable
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


def _usage(response) -> Tuple[int, int]:
    usage = getattr(response, "usage", None)
    return (int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0))


def transcribe(client, image: Path, model: str,
               temperature: float = TEMPERATURE) -> Tuple[Dict[str, Any], Tuple[int, int]]:
    """The model's structured transcription of one receipt image, and (input, output) tokens.

    Raises DraftFailure with kind length / refusal / empty / invalid_json / api_error.
    """
    # Decoded like the pipeline's input (HEIC, EXIF orientation), long side <= 2048 px, sent as JPEG
    url = image_data_url(image)
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
            response_format=RESPONSE_FORMAT,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            ]}],
        )
    except Exception as e:
        status = getattr(e, "status_code", None)
        raise DraftFailure("api_error", raw=f"{type(e).__name__} (status {status}): {e}",
                           retryable=status not in NOT_RETRYABLE_STATUSES) from e

    input_tokens, output_tokens = _usage(response)
    choice = response.choices[0]
    message, finish_reason = choice.message, getattr(choice, "finish_reason", None)
    content, refusal = getattr(message, "content", None), getattr(message, "refusal", None)

    def failure(kind: str, raw: Optional[str]) -> DraftFailure:
        return DraftFailure(kind, finish_reason, input_tokens, output_tokens, raw or "")

    if refusal:
        raise failure("refusal", refusal)
    if finish_reason == "length":
        raise failure("length", content)
    if not content or not content.strip():
        raise failure("empty", content)
    try:
        transcription = json.loads(content)
    except json.JSONDecodeError:
        raise failure("invalid_json", content) from None
    if not isinstance(transcription, dict):
        raise failure("invalid_json", content)
    return transcription, (input_tokens, output_tokens)


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """USD at gpt-4o prices."""
    return input_tokens * INPUT_PRICE_PER_M / 1_000_000 + output_tokens * OUTPUT_PRICE_PER_M / 1_000_000


def save_debug(debug_dir: Path, image: Path, attempt: int, failure: DraftFailure) -> Path:
    """Append a failed attempt's raw reply to debug/<stem>.txt (a fresh file on the first attempt)."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"{image.stem}.txt"
    with open(path, "w" if attempt == 1 else "a", encoding="utf-8") as handle:
        handle.write(f"=== attempt {attempt}: {failure.kind}, finish_reason={failure.finish_reason}, "
                     f"output_tokens={failure.output_tokens} ===\n{failure.raw}\n")
    return path


def draft_label(transcription: Dict[str, Any], image: Path, model: str) -> Dict[str, Any]:
    """Our label format (JSON-ready) from the model's transcription."""
    items = [{"name": str(item.get("name") or "").strip(), "quantity": _money(item.get("quantity")),
              "price": _money(item.get("price"))}
             for item in transcription.get("items") or [] if isinstance(item, dict)]
    order_credit = _money(transcription.get("order_credit"))
    merchant = transcription.get("merchant")
    return {
        "merchant": merchant.strip() or None if isinstance(merchant, str) else None,
        "date": parse_iso_date(transcription.get("date")),
        "items": items,
        "subtotal": _money(transcription.get("subtotal")),
        "order_credit": order_credit,
        "tax": _money(transcription.get("tax")),
        "tip": _money(transcription.get("tip")),
        "total": _money(transcription.get("total")),
        "currency": PRIVATE_CURRENCY,
        "has_savings": transcription.get("has_savings") is True
                       or (order_credit is not None and Decimal(order_credit) != 0),
        "verified": False,
        "draft_model": model,
        "image": image.name,
    }


def write_new(path: Path, label: Dict[str, Any]) -> bool:
    """Create the label file; False (and nothing written) if it already exists."""
    try:
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(json.dumps(label, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        return False
    return True


def main(argv=None, client=None, confirm: Callable[[str], str] = input, log=print) -> int:
    parser = argparse.ArgumentParser(description="Draft labels for the private eval set (paid gpt-4o calls)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--limit", type=int, default=None, help="draft at most N images")
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    args = parser.parse_args(argv)

    images = pending_images(args.data_dir)
    if args.limit is not None:
        images = images[:args.limit]
    if not images:
        log(f"No unlabeled images in {Path(args.data_dir) / 'images'}")
        return 0
    log(f"{len(images)} image(s) to draft with {args.model}: rough cost ${len(images) * COST_PER_RECEIPT:.2f} "
        f"(about ${COST_PER_RECEIPT} per receipt)")
    if not args.yes and confirm("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        log("Cancelled; nothing sent.")
        return 1

    client = client or build_client()
    labels_dir = Path(args.data_dir) / "labels"
    debug_dir = Path(args.data_dir) / "debug"
    labels_dir.mkdir(parents=True, exist_ok=True)
    written = failed = input_tokens = output_tokens = 0
    debug_files = set()
    for number, image in enumerate(images, start=1):
        prefix = f"[{number}/{len(images)}] {image.stem}"
        label, temperature = None, TEMPERATURE
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                transcription, (used_in, used_out) = transcribe(client, image, args.model, temperature)
            except DraftFailure as failure:
                input_tokens += failure.input_tokens
                output_tokens += failure.output_tokens
                debug_files.add(save_debug(debug_dir, image, attempt, failure))
                retry = failure.retryable and attempt < MAX_ATTEMPTS
                log(f"{prefix}: attempt {attempt} failed: {failure.kind} "
                    f"(finish_reason={failure.finish_reason}, output_tokens={failure.output_tokens})"
                    + ((f"; retrying at temperature {LENGTH_RETRY_TEMPERATURE}" if failure.kind == "length"
                         else "; retrying")
                       if retry else ""))
                if not retry:
                    break
                temperature = LENGTH_RETRY_TEMPERATURE if failure.kind == "length" else TEMPERATURE
                continue
            except Exception as e:  # e.g. an unreadable image: not worth a retry
                log(f"{prefix}: failed ({type(e).__name__})")
                break
            input_tokens += used_in
            output_tokens += used_out
            label = draft_label(transcription, image, args.model)
            break
        if label is None:
            failed += 1
            continue
        if write_new(labels_dir / f"{image.stem}.json", label):
            written += 1
            log(f"{prefix}: draft written")
        else:
            log(f"{prefix}: label already exists, left as is")

    log(f"Tokens: {input_tokens} input / {output_tokens} output; estimated cost "
        f"${estimate_cost(input_tokens, output_tokens):.4f} (gpt-4o: ${INPUT_PRICE_PER_M}/1M input, "
        f"${OUTPUT_PRICE_PER_M}/1M output)")
    summary = f"Drafts written: {written}; failed: {failed}."
    if debug_files:
        summary += (f" Raw replies of {len(debug_files)} image(s) with failed attempts: {debug_dir} "
                    f"(local only, never share).")
    log(summary + " Verify each draft against the paper receipt, then set \"verified\": true.")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
