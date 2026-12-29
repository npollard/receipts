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
   never overwritten. Options: `--limit N`, `--yes`, `--model`.
3. Verify each label **against the paper receipt, not the draft**: merchant, date
   (`yyyy-mm-dd`), every item (name, quantity, line price), subtotal, discount, tax, tip and
   total. Amounts are plain decimals (`"12.34"`). Use `null` for anything not printed.
4. Set `"verified": true`. Only verified labels are scored; the eval prints how many it
   skipped.

Label fields: `merchant`, `date`, `items` (`name`, `quantity`, `price`), `subtotal`,
`discount`, `tax`, `tip`, `total`, `currency` (`"USD"`), `has_discount`, `verified`. A field
left `null` isn't scored (a gap in the label, not a pipeline error).

## Running

```bash
# CORD
python -m eval.download_cord                    # first 50 test receipts (--split, --limit)
python -m eval.run_eval --limit 20              # default dataset: cord

# Private
python -m eval.run_eval --dataset private --limit 20
```

Each run prints a rough cost first, then writes `eval/results/<UTC timestamp>.json` and a
summary table (overall, with discount, without discount).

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
