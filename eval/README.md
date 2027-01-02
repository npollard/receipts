# Evaluation

Measures how accurate, costly and slow the pipeline is on labeled receipts, so changes can
be compared with numbers. `run_eval.py` runs the same OCR, parser and validation as
`main.py`, with no database, one image at a time. **Every eval run and every label draft
makes paid OpenAI calls.**

Two datasets:

- **cord**: public Indonesian receipts (CORD v2), downloaded into `eval/data/cord/`.
- **private**: your own receipt photos in `eval/data/private/`, scored only where a label
  has been verified by hand.

## Privacy

- `eval/data/` (photos and labels) and `eval/results/` (per-receipt results, which contain
  receipt contents) are gitignored. They never leave this machine: don't commit, upload or
  share them.
- Printed output is safe to paste: per-receipt lines show only the id, outcome, total
  ok/wrong, price F1, cost and seconds, and the summary table holds only aggregate numbers.
  Paste the summary table, never the results file or a label.
- Image file names are printed as ids, so don't put anything private in them.
- `--save-ocr` files (`<data dir>/debug/ocr/`) and draft debug replies
  (`eval/data/private/debug/`) hold receipt text: local only, never share them.

## Adding receipts to the private set

1. Put the photos (`.jpg`, `.jpeg`, `.png`, `.webp`, `.heic` or `.heif`, any letter case, so
   iPhone photos can go in as taken) in `eval/data/private/images/`.
2. Draft labels for the ones that have no label yet:

   ```bash
   python -m eval.draft_labels           # shows the count and rough cost (~$0.01 each), asks first
   ```

   Each draft goes to `eval/data/private/labels/<same name>.json` with `"verified": false`.
   gpt-4o reads the image directly (not through the pipeline), decoded the same way as the
   pipeline's input (upright, sent as JPEG). Existing label files are
   never overwritten, so a re-run sends only images still without a label. Options: `--limit N`,
   `--yes`, `--model`. A failed reply is retried once (a reply cut off at the token limit at temperature 0.7,
   since at 0 it repeats the same loop; anything else at 0) and reported by kind only; its raw text goes
   to `eval/data/private/debug/<name>.txt` (local only, like the labels). The run ends with its
   token totals and cost.
3. Verify each label **against the paper receipt, not the draft**: merchant, date
   (`yyyy-mm-dd`), every item (name, quantity, line price), subtotal, order_credit, tax, tip and
   total. Amounts are plain decimals (`"12.34"`). Use `null` for anything not printed. Follow
   the savings rule below.
4. Set `"verified": true`. Only verified labels are scored; the eval prints how many it
   skipped.
5. Run `python -m eval.check_labels` after editing labels (free: no API calls, no `.env`). Fix
   every verified label it flags, or confirm the paper really doesn't add up. It prints one
   line per label (`ok`, `off by +X.XX` where positive means the items come to more than the
   total, or `problem`) with flags for a missing total, an `"image"` field naming another file,
   a negative item price, a missing image, or old field names (`discount` / `has_discount`,
   see below); then images with no label and a summary. It exits
   with 1 if any verified label is off or has a problem. It prints ids and amounts only.

### The savings rule

- An item's price is what was paid for that line, after any savings printed against it. If a
  receipt prints "Price" and "You Pay" columns (Safeway does), use "You Pay". A coupon line
  that names the item number it applies to (Costco prints lines like
  `<coupon no.> / <item no.>  2.00-`) is folded into that item (8.49 becomes 6.49) and is not
  listed as an item. Store savings lines ("FM SAVINGS", "DG PROMOTION", "less promo") are not
  items.
- `order_credit` is only for money taken off the whole order that is in no item's price (an
  order-level coupon, a bottle refund), as a positive amount. Usually `null`.
- `has_savings` is true when the receipt shows any savings at all, even ones already in the
  item prices. It drives the with/without savings split in the eval tables.
- Bottle deposits and bag fees are items. A line printed several times is listed once per time.
- So every label balances: sum(item prices) − order_credit + tax + tip = total (`null` counts as 0).
  A refund receipt (the store paid out) has a negative total.

Label fields: `merchant`, `date`, `items` (`name`, `quantity`, `price`), `subtotal`,
`order_credit`, `tax`, `tip`, `total`, `currency` (`"USD"`), `has_savings`, `verified`. A field
left `null` isn't scored (a gap in the label, not a pipeline error). Labels from before the
rename still use `discount` (now `order_credit`) and `has_discount` (now `has_savings`): they
still load (a new name wins if both are present), but `check_labels` flags them until renamed.

## Running

```bash
# CORD
python -m eval.download_cord                    # first 50 test receipts (--split, --limit)
python -m eval.run_eval --limit 20              # default dataset: cord

# Private
python -m eval.run_eval --dataset private --limit 20

# Force the OCR method (either dataset)
python -m eval.run_eval --dataset private --ocr vision

# Also keep the OCR text each receipt was parsed from (local only)
python -m eval.run_eval --dataset private --ocr vision --save-ocr
```

Each run prints a rough cost first, then writes `eval/results/<UTC timestamp>.json` and a
summary table (overall, with savings, without savings).

`--ocr` picks the OCR method; everything else (parser, retries, validation) is unchanged:

- `auto` (default, what `main.py` does): EasyOCR, then Vision if its quality is below 0.25 or
  EasyOCR fails; the parser may also re-OCR with Vision when quality is low.
- `easyocr`: EasyOCR only. No Vision at all, not even on an error or low quality (the parser's
  Vision re-OCR retry is off too).
- `vision`: Vision only, one call per receipt; EasyOCR is not run.

`--save-ocr` writes, for each receipt, the OCR text its kept parse came from (the Vision
re-OCR text when the parser's retry used it) to
`<data dir>/debug/ocr/<run timestamp>/<receipt id>.txt`, with the same timestamp as the
results file. Each file starts with a short header: the OCR method (and the methods
attempted), the text length, and whether the Vision reply was cut off. The run prints only
the folder and the file count. **These files hold receipt contents: they stay on this machine
(gitignored under `eval/data/`) and are never shared.**

Vision OCR sends the receipt as full-width horizontal strips, top to bottom, overlapping by
about 15%, all in one request: OpenAI scales a whole photo to about a quarter of its
resolution, too small for item text, while each strip keeps at least ~60% (a 3024 x 4032 photo
becomes 4 strips; a small or wide image is sent whole). Each receipt's `vision_strips` is in the
results file and the `--save-ocr` header. Vision cost grows with the strip count: the rough cost
uses OpenAI's image tile math for a 3024 x 4032 photo (4 strips, about $0.029, vs $0.004 whole).

A Vision OCR reply is capped at 4096 tokens (`OCR_VISION_MAX_TOKENS`), so a reply that loops
on repeated lines stops instead of running for minutes. A reply that hits the cap keeps its
text and is flagged: `vision_truncated` in each receipt's metrics and prediction in the results
file, and a count on the run's closing line, e.g. `Vision calls 23 (2 cut off at max_tokens)`.

A parse is valid only if its total is an amount printed in the OCR text it was parsed from
(the re-OCR text when the parser used it), so a retry can't make the items add up by changing
the total or dropping an item; such an attempt counts as invalid, and the best attempt is kept
as a partial. Each receipt's `total_grounded` (true, false, or null without a total) is in the
results file, and the closing line counts them, e.g. `totals not in OCR text 2`.

The mode is shown in the header line (`... (ocr: vision)`), stored in the results file's
`meta.ocr`, and the rough cost accounts for it. Each receipt's `ocr_methods` and
`vision_calls` record what actually ran.

### Comparing two runs

```bash
python -m eval.compare eval/results/<A>.json eval/results/<B>.json
```

Free (reads the two results files only). For each receipt in both runs (matched by id) it
prints the outcome, total ok and price F1 from A → B, marked `[better]`, `[worse]` or
`[mixed]` (by total ok and price F1; outcome alone isn't a score). Then a summary side by side
with the delta B − A (success / partial / failure, false success, total correct, mean price F1,
date correct, mean cost, mean seconds), computed over the receipts in both runs only. It also
lists receipts found in only one run and each run's dataset, OCR mode and start time. Like the
other tools it prints ids, outcomes and scores only, so its output is safe to paste.

## Metrics

- **total ok**: parsed total equals the label's; **tot x1000** / **item x1000**: the
  parsed total or item price × 1000 equals the label (thousands separator read as a decimal
  point; mainly for CORD).
- **price F1**: item prices compared as multisets.
- **merchant ok**: normalized similarity ≥ 0.8 (**merch sim** is the mean); **date ok**:
  exact date. The pipeline doesn't extract a merchant yet, so merchant scores stay at 0.
- **false succ**: validated as success but a labeled total or labeled item prices are wrong.
- **lab …**: how many receipts had that field labeled; each rate is over those receipts.

## CORD attribution

CORD v2 (https://huggingface.co/datasets/naver-clova-ix/cord-v2), from "CORD: A Consolidated
Receipt Dataset for Post-OCR Parsing" by Park et al. (Clova AI, NAVER),
https://github.com/clovaai/cord, licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
