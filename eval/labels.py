"""Labels for the evaluation, converted from CORD v2 ground truth.

Our label format (one JSON file per image; money as strings in the file, Decimals in code):

    {"items": [{"name": str, "quantity": Decimal | None, "price": Decimal | None}],
     "subtotal": Decimal | None, "discount": Decimal | None, "tax": Decimal | None,
     "tip": Decimal | None, "total": Decimal | None, "currency": "IDR" | "USD",
     "has_discount": bool, "merchant": str | None, "date": "yyyy-mm-dd" | None,
     "verified": bool | None}

merchant, date, tip and verified are optional in files: a missing one loads as None, which
means "not labeled" (CORD has no merchant or date; its labels have no "verified" flag).
"currency" defaults to "IDR" for CORD and "USD" for the private set (`read_label`'s
default_currency). Private-set labels are in USD with a plain decimal point ("12.34") and
are read with Decimal directly, not with parse_amount. A date that isn't ISO yyyy-mm-dd
loads as None. Private labels may also carry "draft_model" (who drafted them).

From CORD's `gt_parse`:

- items: one per `menu` entry (CORD gives a dict for a single item, a list otherwise).
  name = `nm`, quantity = `cnt`, price = `price` (the line's amount, which is what our
  parser's item prices mean). Sub-entries (`sub_nm`, `sub_price`, ...) are add-ons and
  are not separate items. A field given as a list uses its first parsable value (names
  are joined with spaces).
- subtotal = `sub_total.subtotal_price`, discount = `sub_total.discount_price`,
  tax = `sub_total.tax_price`, total = `total.total_price`.
- has_discount: a non-zero `sub_total.discount_price` or any non-zero item `discountprice`.

Money parsing (`parse_amount`), for Indonesian receipts that have no minor units in practice:

1. Currency marks and spaces are dropped ("Rp", "IDR", "@", spaces); a leading "-" or
   surrounding parentheses make the amount negative.
2. With both "." and "," present, the last one is the decimal separator if 1-2 digits
   follow it; every other separator is a thousands separator ("1.250,50" -> 1250.50).
3. With one kind of separator: if every group after it has exactly 3 digits, it is a
   thousands separator ("25.000", "25,000", "1.250.000" -> 25000, 25000, 1250000);
   a single separator followed by 1-2 digits is a decimal point ("2.00" -> 2.00).
4. Anything else (no digits, letters left over, other groupings) is None.

Quantities use the same rules (`parse_quantity`), after dropping a leading or trailing
"x" ("2x", "x 2" -> 2).
"""

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

CURRENCY = "IDR"
PRIVATE_CURRENCY = "USD"
OPTIONAL_FIELDS = ("merchant", "date", "tip", "verified")
_STRIP = re.compile(r"(?i)\b(rp|idr)\b\.?|rp\.?|@|\s+")


def parse_amount(value: Any) -> Optional[Decimal]:
    """A money string from CORD as a Decimal (see the module docstring), or None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, Decimal)):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, list):
        for part in value:
            parsed = parse_amount(part)
            if parsed is not None:
                return parsed
        return None
    text = _STRIP.sub("", str(value))
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1]
    if text.startswith("-"):
        negative, text = True, text[1:]
    if not text or not re.fullmatch(r"[\d.,]+", text) or not re.search(r"\d", text):
        return None
    number = _parse_digits(text)
    if number is None:
        return None
    return -number if negative else number


def _parse_digits(text: str) -> Optional[Decimal]:
    separators = [c for c in text if c in ".,"]
    if not separators:
        return Decimal(text)
    if len(set(separators)) == 2:
        last = max(text.rfind("."), text.rfind(","))
        whole, fraction = text[:last], text[last + 1:]
        if not re.fullmatch(r"\d{1,2}", fraction):
            return None
        whole_number = _parse_digits(whole)
        if whole_number is None or not _thousands_grouped(whole):
            return None
        return whole_number + Decimal(f"0.{fraction}")
    groups = re.split(r"[.,]", text)
    if not groups[0] or not all(groups):
        return None
    if all(len(group) == 3 for group in groups[1:]):
        return Decimal("".join(groups))
    if len(groups) == 2 and len(groups[1]) in (1, 2):
        return Decimal(f"{groups[0]}.{groups[1]}")
    return None


def _thousands_grouped(text: str) -> bool:
    groups = re.split(r"[.,]", text)
    return bool(groups[0]) and all(len(group) == 3 for group in groups[1:])


def parse_quantity(value: Any) -> Optional[Decimal]:
    """An item count such as "2", "2.00", "2x" or "x 2", or None."""
    if isinstance(value, list):
        for part in value:
            parsed = parse_quantity(part)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, str):
        value = re.sub(r"(?i)^\s*x\s*|\s*x\s*$", "", value)
    return parse_amount(value)


def _name(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(str(part).strip() for part in value if str(part).strip())
    return str(value).strip() if value is not None else ""


def _as_list(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [entry for entry in value if isinstance(entry, dict)]
    return []


def _section(gt_parse: Dict[str, Any], key: str) -> Dict[str, Any]:
    """sub_total / total may also come as a list of dicts: merge them, first value wins."""
    merged: Dict[str, Any] = {}
    for entry in _as_list(gt_parse.get(key)):
        for field, value in entry.items():
            merged.setdefault(field, value)
    return merged


def convert_cord(ground_truth: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """CORD v2 ground truth (the JSON string or its dict) -> our label dict (Decimals)."""
    data = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    gt_parse = data.get("gt_parse", data)
    items, item_discount = [], False
    for entry in _as_list(gt_parse.get("menu")):
        name, price = _name(entry.get("nm")), parse_amount(entry.get("price"))
        if not name and price is None:
            continue
        items.append({"name": name, "quantity": parse_quantity(entry.get("cnt")), "price": price})
        discount = parse_amount(entry.get("discountprice"))
        item_discount = item_discount or bool(discount)
    sub_total, total = _section(gt_parse, "sub_total"), _section(gt_parse, "total")
    discount = parse_amount(sub_total.get("discount_price"))
    return {
        "items": items,
        "subtotal": parse_amount(sub_total.get("subtotal_price")),
        "discount": discount,
        "tax": parse_amount(sub_total.get("tax_price")),
        "tip": None,
        "total": parse_amount(total.get("total_price")),
        "currency": CURRENCY,
        "has_discount": bool(discount) or item_discount,
        "merchant": None,
        "date": None,
        "verified": None,
    }


# -- files ---------------------------------------------------------------------------------

MONEY_FIELDS = ("subtotal", "discount", "tax", "tip", "total")


def parse_iso_date(value: Any) -> Optional[str]:
    """'yyyy-mm-dd' (a longer ISO timestamp is cut to its date), else None."""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value.strip()[:10]).isoformat()
    except ValueError:
        return None


def label_to_json(label: Dict[str, Any]) -> Dict[str, Any]:
    """Label dict -> JSON-safe dict (Decimals as strings)."""
    def text(value):
        return None if value is None else str(value)

    out = dict(label)
    out["items"] = [{"name": item.get("name", ""), "quantity": text(item.get("quantity")),
                     "price": text(item.get("price"))} for item in label.get("items", [])]
    for field in MONEY_FIELDS:
        out[field] = text(label.get(field))
    return out


def label_from_json(data: Dict[str, Any], default_currency: str = CURRENCY) -> Dict[str, Any]:
    """JSON label dict (as written by label_to_json) -> label dict with Decimals.

    Optional fields that are missing load as None (not labeled).
    """
    def number(value):
        if value is None:
            return None
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None

    label = dict(data)
    label["items"] = [{"name": item.get("name", ""), "quantity": number(item.get("quantity")),
                       "price": number(item.get("price"))} for item in data.get("items", [])]
    for field in MONEY_FIELDS:
        label[field] = number(data.get(field))
    label["currency"] = data.get("currency") or default_currency
    label["has_discount"] = bool(data.get("has_discount", False))
    merchant = data.get("merchant")
    label["merchant"] = merchant.strip() or None if isinstance(merchant, str) else None
    label["date"] = parse_iso_date(data.get("date"))
    verified = data.get("verified")
    label["verified"] = verified if isinstance(verified, bool) else None
    return label


def read_label(path: Union[str, Path], default_currency: str = CURRENCY) -> Dict[str, Any]:
    return label_from_json(json.loads(Path(path).read_text()), default_currency)


def write_label(path: Union[str, Path], label: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
    payload = label_to_json(label)
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
