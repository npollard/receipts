"""Check that the private set's labels add up (free: no API calls, no .env).

    python -m eval.check_labels                  # eval/data/private
    python -m eval.check_labels --data-dir path/to/set

Every label should balance (see "The savings rule" in eval/README.md):

    sum(item prices) - order_credit + tax + tip = total      (null counts as 0)

One line per label, in filename order:

    <stem>  <verified|unverified>  <ok | off by +X.XX | problem>  [flags]

"off by" is items - order_credit + tax + tip - total: positive means the items come to more than
the total. Within 0.005 is ok. Flags: no total (the balance can't be checked, so the status
is "problem"), an "image" field naming another file, a negative item price, no image with
the label's stem, an unreadable label file, old field names ("discount" / "has_discount"
instead of "order_credit" / "has_savings"; the balance is still computed from them). A label with any flag counts as a problem in the
summary, even if it balances.

Then the images that have no label, and a summary split by verified / unverified. Exit code 1
if any verified label is off or has a problem, else 0.

Output holds ids, flags and amounts only: never item names, merchants or dates.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

from core.images import find_images
from eval.labels import PRIVATE_CURRENCY, has_old_field_names, label_from_json

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "private"
TOLERANCE = Decimal("0.005")


@dataclass
class Check:
    stem: str
    verified: bool
    off_by: Optional[Decimal] = None          # None when there is no total (or no readable label)
    flags: List[str] = field(default_factory=list)

    @property
    def category(self) -> str:
        """problem / off / balanced (a flag wins over the balance)."""
        if self.flags or self.off_by is None:
            return "problem"
        return "off" if abs(self.off_by) > TOLERANCE else "balanced"

    def line(self) -> str:
        if self.off_by is None:
            status = "problem"
        elif abs(self.off_by) <= TOLERANCE:
            status = "ok"
        else:
            status = f"off by {self.off_by:+.2f}"
        text = f"{self.stem}  {'verified' if self.verified else 'unverified'}  {status}"
        return text + (f"  [{'; '.join(self.flags)}]" if self.flags else "")


def _zero(value: Optional[Decimal]) -> Decimal:
    return value if value is not None else Decimal(0)


def balance(label: Dict) -> Optional[Decimal]:
    """items - order_credit + tax + tip - total (null = 0), or None without a total."""
    if label.get("total") is None:
        return None
    items = sum((_zero(item.get("price")) for item in label.get("items", [])), Decimal(0))
    return items - _zero(label.get("order_credit")) + _zero(label.get("tax")) + _zero(label.get("tip")) - label["total"]


def check_label(path: Path, image_stems: set) -> Check:
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        return Check(path.stem, verified=False, flags=[f"unreadable label ({type(e).__name__})"])

    label = label_from_json(data, PRIVATE_CURRENCY)
    check = Check(path.stem, verified=label.get("verified") is True, off_by=balance(label))
    if label.get("total") is None:
        check.flags.append("no total")
    image = data.get("image")
    if isinstance(image, str) and image.strip() and Path(image.strip()).stem != path.stem:
        check.flags.append(f"image field names {Path(image.strip()).stem}")
    negatives = sum(1 for item in label.get("items", [])
                    if item.get("price") is not None and item["price"] < 0)
    if negatives:
        check.flags.append(f"{negatives} negative item price(s)")
    if path.stem not in image_stems:
        check.flags.append("no image")
    if has_old_field_names(data):
        check.flags.append("old field names")
    return check


def check_all(data_dir: Path) -> tuple:
    """(checks in filename order, stems of images with no label)."""
    labels_dir, images_dir = Path(data_dir) / "labels", Path(data_dir) / "images"
    image_stems = {image.stem for image in find_images(images_dir)}
    label_paths = sorted(labels_dir.glob("*.json")) if labels_dir.is_dir() else []
    checks = [check_label(path, image_stems) for path in label_paths]
    labeled = {path.stem for path in label_paths}
    return checks, sorted(image_stems - labeled)


def summary_lines(checks: List[Check]) -> List[str]:
    lines = []
    for name, group in (("all", checks), ("verified", [c for c in checks if c.verified]),
                        ("unverified", [c for c in checks if not c.verified])):
        counts = {category: sum(1 for c in group if c.category == category)
                  for category in ("balanced", "off", "problem")}
        lines.append(f"{name:11} {len(group)} labels, {counts['balanced']} balanced, {counts['off']} off, "
                     f"{counts['problem']} with problems")
    return lines


def main(argv=None, log=print) -> int:
    parser = argparse.ArgumentParser(description="Check that the private set's labels add up (free)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)

    checks, unlabeled = check_all(args.data_dir)
    if not checks and not unlabeled:
        log(f"No labels or images in {args.data_dir}")
        return 0
    for check in checks:
        log(check.line())
    log("")
    log(f"Images with no label: {len(unlabeled)}")
    for stem in unlabeled:
        log(f"  {stem}")
    log("")
    for line in summary_lines(checks):
        log(line)
    bad = [c for c in checks if c.verified and c.category != "balanced"]
    if bad:
        log(f"{len(bad)} verified label(s) to fix (or confirm the paper really doesn't add up)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
