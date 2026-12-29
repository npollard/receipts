"""Draft labels for the private evaluation set with gpt-4o (paid; you run it).

    python -m eval.draft_labels                 # asks before spending
    python -m eval.draft_labels --limit 5 --yes

For each image in eval/data/private/images/ that has no eval/data/private/labels/<stem>.json,
sends the image straight to the model (not through the pipeline) and writes its transcription
as a draft label with "verified": false and "draft_model". An existing label file is never
overwritten. A draft is a starting point only: check every field against the paper receipt,
then set "verified": true (see eval/README.md). Output names files only, never their contents.
"""

# Load .env first, like main.py, so OPENAI_API_KEY is set before the client is built.
from dotenv import load_dotenv

load_dotenv()

import argparse
import base64
import json
import mimetypes
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from eval.labels import PRIVATE_CURRENCY, parse_iso_date

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = EVAL_DIR / "data" / "private"
DEFAULT_MODEL = "gpt-4o"
COST_PER_RECEIPT = 0.01  # rough: one gpt-4o call with one receipt image
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".gif")  # formats the OpenAI API accepts

PROMPT = (
    "Transcribe this receipt exactly as printed. Return the merchant name, the date as "
    "yyyy-mm-dd, every purchased item (name as printed, quantity, and the line's total price), "
    "and the subtotal, discount (as a positive amount), tax, tip and total. Use null for "
    "anything that is not printed or not readable; do not guess or compute missing values. "
    "Amounts are plain numbers in the receipt's currency, without symbols."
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
            "required": ["merchant", "date", "items", "subtotal", "discount", "tax", "tip", "total"],
            "properties": {
                "merchant": {"type": ["string", "null"]},
                "date": {"type": ["string", "null"], "description": "yyyy-mm-dd"},
                "items": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["name", "quantity", "price"],
                    "properties": {"name": {"type": "string"}, "quantity": _NUMBER, "price": _NUMBER},
                }},
                "subtotal": _NUMBER, "discount": _NUMBER, "tax": _NUMBER, "tip": _NUMBER, "total": _NUMBER,
            },
        },
    },
}


def build_client():
    from openai import OpenAI
    return OpenAI()


def pending_images(data_dir: Path) -> List[Path]:
    """Images (in name order) that have no label file yet."""
    images_dir, labels_dir = Path(data_dir) / "images", Path(data_dir) / "labels"
    if not images_dir.is_dir():
        return []
    return [image for image in sorted(images_dir.iterdir())
            if image.suffix.lower() in IMAGE_SUFFIXES and not (labels_dir / f"{image.stem}.json").exists()]


def _data_url(image: Path) -> str:
    mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(image.read_bytes()).decode()}"


def _money(value: Any) -> Optional[str]:
    """A number from the model as a plain decimal string ("12.34"), or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return str(number) if number.is_finite() else None


def transcribe(client, image: Path, model: str) -> Dict[str, Any]:
    """The model's structured transcription of one receipt image."""
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format=RESPONSE_FORMAT,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": _data_url(image), "detail": "high"}},
        ]}],
    )
    return json.loads(response.choices[0].message.content)


def draft_label(transcription: Dict[str, Any], image: Path, model: str) -> Dict[str, Any]:
    """Our label format (JSON-ready) from the model's transcription."""
    items = [{"name": str(item.get("name") or "").strip(), "quantity": _money(item.get("quantity")),
              "price": _money(item.get("price"))}
             for item in transcription.get("items") or [] if isinstance(item, dict)]
    discount = _money(transcription.get("discount"))
    merchant = transcription.get("merchant")
    return {
        "merchant": merchant.strip() or None if isinstance(merchant, str) else None,
        "date": parse_iso_date(transcription.get("date")),
        "items": items,
        "subtotal": _money(transcription.get("subtotal")),
        "discount": discount,
        "tax": _money(transcription.get("tax")),
        "tip": _money(transcription.get("tip")),
        "total": _money(transcription.get("total")),
        "currency": PRIVATE_CURRENCY,
        "has_discount": discount is not None and Decimal(discount) != 0,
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
    labels_dir.mkdir(parents=True, exist_ok=True)
    written = failed = 0
    for number, image in enumerate(images, start=1):
        try:
            label = draft_label(transcribe(client, image, args.model), image, args.model)
        except Exception as e:  # one bad image must not stop the rest
            failed += 1
            log(f"[{number}/{len(images)}] {image.stem}: failed ({type(e).__name__})")
            continue
        if write_new(labels_dir / f"{image.stem}.json", label):
            written += 1
            log(f"[{number}/{len(images)}] {image.stem}: draft written")
        else:
            log(f"[{number}/{len(images)}] {image.stem}: label already exists, left as is")
    log(f"Drafts written: {written}; failed: {failed}. Verify each against the paper receipt, "
        f"then set \"verified\": true.")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
