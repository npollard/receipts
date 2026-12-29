"""Download a deterministic subset of CORD v2 for the evaluation.

    python -m eval.download_cord                       # first 50 receipts of the test split
    python -m eval.download_cord --split validation --limit 100

Writes eval/data/cord/<split>/<split>-NNNN.<ext> (the image) and <split>-NNNN.json (its
label in our format, see eval/labels.py), rows in dataset order starting at 0.

Data: CORD v2 (https://huggingface.co/datasets/naver-clova-ix/cord-v2), from "CORD: A
Consolidated Receipt Dataset for Post-OCR Parsing" by Park et al. (Clova AI, NAVER),
https://github.com/clovaai/cord, licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Rows come from the Hugging Face
datasets-server rows API (labels as JSON, images as short-lived signed URLs), so only the
standard library is needed.
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, List

from eval.labels import convert_cord, write_label

DATASET = "naver-clova-ix/cord-v2"
ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100  # the rows API's maximum page length
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "cord"
USER_AGENT = "receipts-eval/0.1"
ATTRIBUTION = (
    "CORD v2 (https://huggingface.co/datasets/naver-clova-ix/cord-v2)\n"
    "Park et al., CORD: A Consolidated Receipt Dataset for Post-OCR Parsing, Clova AI / NAVER\n"
    "https://github.com/clovaai/cord - licensed CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/)\n"
)

Fetch = Callable[[str], bytes]


def http_get(url: str, attempts: int = 3) -> bytes:
    """GET a URL; retries twice on network errors."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def rows_url(split: str, offset: int, length: int) -> str:
    query = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": split,
                                    "offset": offset, "length": length})
    return f"{ROWS_API}?{query}"


def image_extension(url: str) -> str:
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    return suffix if suffix in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"


def download(split: str = "test", limit: int = 50, out_dir: Path = DEFAULT_OUT,
             fetch: Fetch = http_get, log=print) -> List[Path]:
    """Download rows 0..limit-1 of `split`. Returns the label paths written."""
    target = Path(out_dir) / split
    target.mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "ATTRIBUTION.txt").write_text(ATTRIBUTION)
    written: List[Path] = []
    offset = 0
    while offset < limit:
        page = json.loads(fetch(rows_url(split, offset, min(PAGE_SIZE, limit - offset))))
        rows = page.get("rows", [])
        if not rows:
            break
        for entry in rows:
            index, row = entry["row_idx"], entry["row"]
            if index >= limit:
                break
            stem = f"{split}-{index:04d}"
            image_url = row["image"]["src"]
            image_path = target / f"{stem}{image_extension(image_url)}"
            image_path.write_bytes(fetch(image_url))
            ground_truth = json.loads(row["ground_truth"])
            label_path = target / f"{stem}.json"
            write_label(label_path, convert_cord(ground_truth), extra={
                "image": image_path.name,
                "source": {"dataset": DATASET, "split": split, "row": index,
                           "image_id": ground_truth.get("meta", {}).get("image_id")},
            })
            written.append(label_path)
        requested = min(PAGE_SIZE, limit - offset)
        offset += len(rows)
        log(f"{len(written)} / {limit} receipts")
        if len(rows) < requested:  # end of the split
            break
    log(f"Wrote {len(written)} receipts to {target}")
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download a CORD v2 subset for the evaluation")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--limit", type=int, default=50, help="first N rows of the split (default 50)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    download(args.split, args.limit, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
