# Working notes

Forward-looking only: current state, open decisions, roadmap, gotchas. History lives in `git log`.

How we work: plan in the Claude desktop app → it writes a prompt → run it in the Claude CLI → paste
the CLI's summary and diff back → the desktop app updates this file → you commit. Only the desktop
app edits this file; CLI prompts end with "Don't edit docs/dev-notes.md".

## Current state (2026-12-28)

- On `master`: `overnight/audit-fixes` was fast-forward merged on 2026-12-28. From now on, use one
  short-lived branch per piece of work, merged with `--ff-only`
- Tests: 295 passed, 0 failed. Fakes only for OCR and the LLM; no test can reach OpenAI (conftest
  sets a fake key and an unroutable base URL)
- Committed on `master` (2026-12-28):
  - `processing_runs` table: one row per image that reached OCR (success / partial / failure /
    duplicate-by-content), with parse and Vision tokens, cost, error, receipt id. Duplicates
    caught by image hash before OCR aren't recorded (free). A failed write is logged, never fails
    the image. "Saved usage (all runs)" sums these rows, so failures and Vision count
  - `migrate_schema.py` creates the table, keeps its rows through rebuilds, and backfills one run
    per saved receipt without one (also on an otherwise current schema)
  - No second Vision call when the OCR stage's text already came from Vision (`ocr_method`
    passed to the parser)
  - Default OCR confidence threshold 0.3; Vision re-OCR only when OCR quality is below 0.25 (the
    processor passes the OCR stage's quality to the parser)
- Earlier, committed and merged (2026-12-28):
  - OCR line breaks kept through normalization
  - Parser re-OCR (Vision) reported as `easyocr → vision`, and its text stored when it won
  - GPU on by default when MPS or CUDA is available (`OCR_USE_GPU` overrides);
    `PYTORCH_ENABLE_MPS_FALLBACK=1` set in code
  - No items plus a zero or missing total is a failure, no longer a partial
  - Retries keep the best attempt (`attempt_rank`: valid, then smallest total mismatch, then most
    items), not the latest
  - Vision tokens counted in per-receipt and per-run tokens and cost, also shown separately
    ("Vision (included above)"). Saved receipts store the combined number; the split isn't saved
- `receipts.db` (repo root, the default `DATABASE_URL`) on the current schema (migrated
  2026-12-28): 1 user, 3 receipts (2 success, 1 partial) from the first real run, 7 line items,
  3 backfilled processing runs. Backups (git ignores them via `*.db`):
  `receipts.backup-20261228.db` (before the first migration) and
  `receipts.backup-20261228-212822.db` (before `processing_runs`). Failed parses before this
  were never stored, so cost tracking of failures starts with the next run
- Default run mode `dev`: 1 worker, GPU when available (EasyOCR about 3–5 s per image on MPS vs
  about 14 s on CPU, same output). Overrides: `OCR_USE_GPU`, `OCR_THREADS`, `MAX_WORKERS`,
  `EXECUTION_MODE=local|cloud`, `OCR_CONFIDENCE_THRESHOLD` (default 0.3)
- Cost per image: one gpt-4o-mini parse is about 400–1,600 in / 100–600 out tokens (about
  $0.0001–0.0005). Vision only below OCR quality 0.25: 25,547 input tokens per call (measured),
  about $0.0038. All 5 local images score 0.73+, so a run should make no Vision calls

## Open decisions

- None right now

## Roadmap

Approach: measure how the AI parts behave (accuracy, cost, latency) and let the numbers drive
design decisions.

Constraints:

- Real receipts in `imgs/` never go into the repo: no images, OCR text, or labels derived from
  them. Published numbers use a public dataset
- OCR runs on the GPU (MPS) when available. On CPU, EasyOCR pegs every core, so CPU runs process
  one image at a time with torch capped at 2–4 threads. Tests never run real OCR

Phase 0: first real run

- [x] `python main.py` on the 5 local images (2026-12-28, CPU): 2 success, 1 partial, 2 failed.
      5,770 parse tokens, $0.0014 printed, 120 s (24 s/image), EasyOCR quality 0.73–0.79. Two
      receipts also made uncounted Vision calls through `OCR_FALLBACK`
- [x] GPU run, `--no-db` (2026-12-28, with the newline and re-OCR reporting fixes): 1 success,
      3 partial, 1 failed. 57 s (11.4 s/image, vs 24 s on CPU) with 2 Vision calls included.
      Quality scores identical to CPU, so MPS gives the same OCR text about twice as fast
- [x] Confidence threshold comparison, GPU, `--no-db`, all fixes in (2026-12-28):

      | Threshold | Success | Partial | Failed | Vision calls | Tokens | Cost    | Time  |
      |-----------|---------|---------|--------|--------------|--------|---------|-------|
      | 0.7       | 1       | 2       | 2      | 2            | 58,152 | $0.0096 | 61 s  |
      | 0.3       | 3       | 2       | 0      | 1            | 33,428 | $0.0061 | 55 s  |

      At 0.3 both former empty extractions now extract (one success, one partial), the long
      receipt succeeds with all its items, and 3 receipts pass on the first parse (400–550 input
      tokens, no retries). One receipt stays partial at both thresholds with a small mismatch (it
      also flipped between success and partial across earlier runs: LLM variation). Item text is
      noisier at 0.3 (stray case/characters). One run each on 5 images, so Phase 1 must confirm
- [x] Migrate `receipts.db` for `processing_runs` (2026-12-28): 3 runs backfilled, row counts
      unchanged otherwise; a second run reports "already matches the current schema"
- [x] Run with the database (2026-12-28, GPU, 0.3): 3 duplicates with 0 tokens, the 2
      never-saved images processed (1 success on the first parse, 1 partial after a
      focused-context retry), no Vision calls. 2,903 tokens, $0.0008, 23.3 s (4.7 s/image incl.
      the skipped duplicates). Saved usage: 5 runs (3 success, 2 partial), 7,923 tokens, $0.0021,
      matching the 3 backfilled runs plus the 2 new ones. Phase 0 done

Findings (record stats only, never receipt contents):

- [x] 0.3 is the default OCR confidence threshold. The 0.7 filter dropped 42% of
      boxes, mostly item names (only 50% of price rows had words; 87% at 0.3), and was the real
      cause of the empty extractions, so the extra-retry idea is shelved
- [x] `OCR_FALLBACK` calls Vision only on low OCR quality. Vision was 80% of the 0.7
      run's cost and 63% of the 0.3 run's, and in the 0.3 run its one call didn't win. Cheaper
      Vision (downscale / `detail: low`) goes to Phase 2
- [x] Double Vision call fixed: no `OCR_FALLBACK` when the OCR text already came from Vision
- [x] Track all cost, failures included (decided 2026-12-28: the point of usage tracking is "how
      much does running the app cost", so every paid call counts). Done with the
      `processing_runs` table; backfilled runs have no Vision split (all counted as parse).
      Alembic stays in Phase 3
- [ ] A success contained a non-item label as an item, with the sum still matching. Validation only
      checks that items add up to the total, so wrong item text passes. Phase 1's eval has to
      catch this
- [ ] The partial in the database run had a large mismatch (items summed to about 60% of the
      total), with discount lines parsed as positive-priced items. Whether discounts should be
      negative items, or folded into the item they reduce, is a prompt/schema question for Phase 1
      (the eval set needs receipts with discounts)
- [ ] Batch summary cosmetics: "Success Rate" counts duplicates in the denominator (20% here,
      though nothing failed), and duplicate receipts print empty OCR / total / item sections plus
      the pipeline banner. Small; fold into a later prompt

Docs audit (2026-12-28, before Phase 1)

- [x] Fixed what was false in README, `docs/` and `.env.example` (CLI, 2026-12-28, uncommitted):
      example output, retry/Vision rules, pipeline and layer diagrams, OCR scoring, GPU
      performance, `.env` setup, CLI flags, storage/migration, test layout. Accuracy only; the
      full README rewrite stays in Phase 4. `pytest -q` still to run (the CLI couldn't)
- [ ] `TORCH_THREADS` has no effect in normal runs: it's applied only if torch is already
      imported when `main.py` sets thread limits, and it isn't yet; torch follows
      `OMP_NUM_THREADS` (default `OCR_THREADS`). Documented, not fixed. Phase 3's settings
      cleanup can drop or fix it
- [ ] Two Vision thresholds can drift apart: the OCR stage reads `OCR_QUALITY_THRESHOLD`, the
      parser's re-OCR gate uses the constant `LOW_OCR_QUALITY = 0.25`. Make the parser use the
      configured value. Small; fold into a later prompt

Phase 1: evaluation

- [ ] Dataset: CORD (chosen 2026-12-29: item-level labels, has discounts; SROIE has no items).
      Download script, data gitignored (keeps the repo light whatever the license allows).
      Caveat: CORD is Indonesian, prices in rupiah with `.` as thousands separator ("25.000");
      the parser assumes dollars, so the eval also counts values off by exactly 1000x
- [x] Eval harness built (CLI, 2026-12-29, uncommitted on `phase1-eval`; 346 tests pass, 51 new
      in `tests/eval/`). CORD v2 is CC BY 4.0 (credit kept in `eval/data/cord/ATTRIBUTION.txt`
      and the script docstring); 1,000 receipts (train 800 / validation 100 / test 100); store and
      payment fields were removed in v2, so no merchant or date to score
  - `python -m eval.download_cord` (first 50 test receipts, stdlib only, via the Hugging Face
    rows API; image URLs expire within a day, so download in one go)
  - `python -m eval.run_eval --limit 20` (paid: about $0.006 typical, $0.094 worst case). Real
    `Processor`, no database, one image at a time; results in `eval/results/<UTC>.json`
  - Metrics: total correct, total off by exactly 1000x, item price precision / recall / F1
    (multisets), name similarity for price-matched items, outcomes, false success (validated but
    wrong total or item F1 < 1), retries, Vision calls, tokens, cost, time; all split by
    has_discount
- [ ] Dataset fit (raised 2026-12-29): CORD is Indonesian/rupiah, unlike the US receipts the app
      targets, so its numbers mix in a currency/format problem. Candidate: WildReceipt (English,
      at least some US receipts, item name/price, total, store, date; ~1,770 images). Its
      original license is unconfirmed (one Hugging Face mirror says Apache-2.0), and its labels
      are per text box, so items must be rebuilt by pairing name and price boxes. SROIE is
      English/Malaysian with dot decimals but has no items. CORD could stay as a secondary
      robustness set
- [ ] CORD baseline: deferred (optional robustness check, not decision-driving)
- [x] Metric caveats fixed in step 2: rates are over receipts with that field labeled, false
      success uses labeled fields only, item-price 1000x rate added
- [ ] Private set (decided 2026-12-29): 20–30 of my own receipts to start (hundreds are
      available), phone photos like the app's real input, a deliberate mix (grocery, restaurant
      with tip, pharmacy, long, coupons/discounts, faded). Lives in `eval/data/private/`
      (gitignored), never committed, never quoted; only aggregate numbers leave my machine. This
      is the set that drives decisions; a public set (WildReceipt if its license allows) is for
      published numbers
  - Labeling: a draft per receipt pre-filled by a different, stronger model (gpt-4o reading the
    image, not the pipeline under test), then I check and correct every field and mark it
    verified. Only verified labels are scored. Risk: drafts can anchor me toward the model's
    answer, so check against the paper, not the draft
  - Scores merchant and date too (CORD can't)
- [x] Private-set harness built (CLI, 2026-12-29, uncommitted on `phase1-eval`; 370 tests pass).
      `eval/draft_labels.py` (gpt-4o, strict JSON schema, never overwrites, asks before
      spending), `--dataset private` in `run_eval.py` (verified labels only; printed output has
      no receipt contents; library logs muted), merchant/date metrics, `eval/README.md`. The CLI
      ran `draft_labels --help` once against instructions (argument parsing only, no API call)
- [x] HEIC ingestion (CLI, 2026-12-29, uncommitted on master; 378 tests pass): `core/images.py`
      decodes once (pillow-heif, EXIF orientation, RGB) for EasyOCR, Vision and `draft_labels`;
      one shared suffix list, any letter case. Pins pillow-heif 1.9.0 and Pillow 13.0.0 (the
      pillow-heif install had already upgraded Pillow from 11)
  - Behavior change: EXIF orientation was never applied before (EasyOCR got a Pillow array,
    not a path), so sideways-tagged phone JPEGs were OCR'd sideways. Earlier numbers on such
    images may move
  - Vision now gets a re-encoded JPEG (q90, full size) instead of the file; EXIF/GPS no longer
    sent to OpenAI
- [x] Smoke test on Pillow 13 (2026-12-29, `python main.py --no-db`): real EasyOCR runs and HEIC
      photos decode. Of the 15 results shown: 4 success, 7 partial, 4 failure, no Vision calls.
      Findings to confirm with the eval:
  - All 4 failures: OCR quality 0.28–0.53, just above the 0.25 Vision gate, and the parse
    came back with no items. No retry ran at all: an empty parse never reaches a retry
    strategy, and Vision re-OCR needs quality < 0.25. Candidate: retry (or Vision) on an
    empty parse
  - Negative item prices fail validation ("Price must be non-negative"), so refund, coupon
    and discount lines can't be expressed as items, and receipts with them can't balance.
    This settles the coupon question as a pipeline gap, not only a label convention
  - Several partials have totals or prices off by a large factor (misread digits or decimal
    points), and some long receipts come back with far fewer items than the total implies
- [x] Model-bound images downscaled to a 2048 px long side (2026-12-30). EasyOCR input size is
      a separate, eval-driven question
- [x] Photos into `eval/data/private/images/` (24, copied from `imgs/`)
- [ ] Drafting (2026-12-29): 19 of 24 drafted; 5 failed with JSONDecodeError. The script logs
      only the exception type, so the cause is unknown. Likely candidates: the output ran into
      the token limit (a known strict-schema failure where the model repeats whitespace until
      it hits max tokens, which would also make those calls expensive), or an empty or refused
      reply. Fixed (CLI, 2026-12-30, uncommitted; 389 tests): failure kind, finish_reason and
      token counts logged, max_tokens 4096, one retry, raw failed replies in
      `eval/data/private/debug/` (local only), run token totals and cost. Images sent to OpenAI
      are capped at 2048 px long side (EasyOCR still full size)
  - Re-run (2026-12-30): 1 more drafted; the other 4 hit the 4096-token cap on both attempts
    (finish_reason=length), so 20 of 24 have drafts. The run cost $0.35, mostly those 8
    capped replies. At temperature 0 the retry repeats the same loop, so retrying a "length"
    failure is wasted money: stop retrying that kind, or retry with other settings
  - Cause (checked 2026-12-30): a repetition loop, not whitespace. The receipts have runs of
    identical lines (e.g. a deposit line per can); the model loses its place and repeats the
    same item until the cap. Labeled by hand. Fixed (2027-01-01, uncommitted): a "length"
    failure now retries at temperature 0.7; other kinds at 0
  - Pipeline hazard to watch in the eval: receipts with many identical lines may trip the
    parser's own LLM (repeats or dropped duplicates)
- [x] Label rule for discounts (2027-01-01): an item's price is what was paid for that
      line, after savings printed against it (Safeway "You Pay"; Fred Meyer's printed price,
      its savings lines aren't items; a Costco coupon line "/ <item#> 3.00-" is folded into
      the item it names). `order_credit` (was `discount`) only for money off tied to no item
      (an order-level coupon, a bottle refund), positive; usually null. `has_savings` (was
      `has_discount`) true when any savings are shown (it drives the with/without-savings
      split, since those receipts are harder even when the net price is printed). Renamed
      because one word named two concepts. Every label then balances: items − order_credit +
      tax + tip = total. "The savings rule" in eval/README.md and the draft prompt;
      `python -m eval.check_labels` checks the balance and flags a missing total, a mismatched
      "image" field, negative item prices, a missing image and old field names (CLI,
      uncommitted; 413 tests). A refund receipt has a negative total and the refund in
      `order_credit`, so negative item prices stay a flag
  - [x] Private labels renamed to the new fields and balance-checked against the photos
        (2027-01-01): 23 labels, all verified, all balance. Fixes beyond the user's pass:
        already-applied savings removed from `order_credit` (5), missing or misread lines
        (3), a refund double-counted as an item and a credit (1), wrong years or days (4),
        and Fred Meyer weight/quantity lines shifted onto the wrong item (2). Gotcha: Fred
        Meyer prints an item's weight or "2 @ 5/5.00" line *above* the item. IMG_8560 is a
        second photo of IMG_8561's receipt: drop it from the set (23 receipts). CORD
        labels already downloaded still use the old names (they load; a re-download
        rewrites them with a positive credit)
  - Workflow: "verified": true means a correction pass against paper, not a balance check;
    the balance check is `check_labels` (or Claude), run after the pass
  - The user found most gpt-4o drafts badly wrong (2027-01-01). So drafting saves little
    effort, and gpt-4o reading the image directly is no reliable accuracy ceiling to
    compare the pipeline against
  - Labels verified before the rule (IMG_5416–IMG_8562) need a pass for it, especially
    Costco coupon lines and `discount` holding savings already in the item prices
- [ ] Draft (`python -m eval.draft_labels`), verify every label against paper, then
      `python -m eval.run_eval --dataset private --limit 50`
- [x] Private baseline (2027-01-01, 23 verified, balanced labels; results
      20270101T210458Z.json): success 22%, partial 61%, failure 17%, false success 9% (2),
      total correct 57%, mean price F1 0.56, date correct 73% (16/22), merchant 0% (not
      extracted). $0.0005 and 12.4 s mean per receipt; 0 Vision calls; retries 12 RAG,
      4 self-correction. With savings vs without: F1 0.58 vs 0.54, so savings aren't the
      main problem
  - Failures (4): IMG_8556, 8557, 8558, 8561: the same empty parses as before (OCR quality
    above the 0.25 Vision gate, no retry on an empty parse)
  - False successes (2): IMG_8572, 8573 pass validation with the wrong total. Worse than a
    failure: the app would store them as good
  - Partials (14) mostly get the total but miss items: long receipts (8563, 8566, 8570) take
    ~28 s with F1 0.45–0.78; IMG_8569 (many identical $1.00 lines) F1 0.26, the predicted
    repeated-line hazard; IMG_8565 (refund, negative total) can't pass yet
  - Next: the same 23 with Vision OCR forced for every receipt, vs today's EasyOCR.
    Tooling done (CLI, 2027-01-01, uncommitted; 434 tests): `run_eval --ocr
    auto|easyocr|vision` (meta.ocr in results) and `python -m eval.compare A.json B.json`
    (per-receipt better/worse by total ok and price F1, summary over shared receipts).
    "easyocr" also turns off the parser's Vision re-OCR. The $0.0038/Vision-call estimate
    predates the 2048 px cap; the Vision run will give the real figure
  - [x] Forced-Vision run (2027-01-01, results 20270101T212112Z.json; IMG_8561 is now the
        other photo of the same receipt, so that row isn't like for like). vs baseline:
        total correct 57% → 78%, failure 17% → 13%, false success 9% → 9%, but price F1
        0.56 → 0.45 and date 73% → 64%. Mean $0.0005 → $0.0065, mean 12.4 s → 45.2 s
        (median 11.0 → 16.3). The 4 empty parses are gone (8556 success; 8557, 8558 total
        ok but F1 0.00). The 3 longest receipts (8566, 8570, 8574) failed at 165–418 s and
        $0.016–0.026. Verdict: Vision as-is is not a drop-in replacement
  - Likely causes, in the Vision OCR call (`_extract_vision_text`): no max_tokens, so a
    repetition loop on long receipts runs to the model's output limit (the same failure
    as drafting); the prompt asks to "preserve the layout", which may put prices in a
    column apart from their names, so the parser gets totals right but pairs prices
    wrong; `detail: "auto"`. Next: save each receipt's OCR text locally (debug) to confirm,
    then cap tokens and ask for one printed line per line, name and price together.
    Done (CLI, 2027-01-01, uncommitted; 446 tests): `run_eval --save-ocr` writes
    `<data dir>/debug/ocr/<run stamp>/<id>.txt`; Vision OCR has max_tokens 2048
    (`OCR_VISION_MAX_TOKENS`), detail "high", a line-by-line prompt (VISION_OCR_PROMPT),
    and a cut-off reply is kept and flagged (`vision_truncated`, counted on the closing
    line). Applies to the auto fallback and parser re-OCR too. "high" detail raises Vision
    input cost; the next run measures it
  - [x] Vision run 2 (2027-01-01, results 20270101T215339Z.json, OCR text saved): price F1
        0.42 (run 1: 0.45), total correct 70%, false success 13%, 4 replies cut off at
        2048 tokens, mean $0.0053 and 32.1 s; 8574 still 290 s. The prompt and cap didn't
        fix item accuracy
  - Cause found (Claude read 2 saved OCR texts against their labels): Vision invents the
    item lines. It reads the large print (store name, total, sometimes date) and makes up
    plausible items, even a wrong store and city. So totals match while items don't.
    Reason: OpenAI "high" detail scales an image to fit 2048 × 2048 and then its short
    side to 768 px, so a whole-receipt photo reaches the model at ~1/4 of its resolution
    and item text is unreadable. EasyOCR reads the full-size image, hence its better item
    F1. This likely also explains the bad gpt-4o drafts (same scaling). Fix to try: send
    the receipt as overlapping horizontal strips (wide, ~2.5:1), which keeps ~2/3 of the
    resolution after OpenAI's scaling
    Done (CLI, 2027-01-01, uncommitted; 461 tests): `core.images.split_into_strips` cuts the
    upright full-size image into full-width strips that each keep >= 60% after the scaling,
    overlapping 15% (3024 × 4032 → 4 strips of 3024 × 1136, 68%); a small or wide image goes
    whole. All strips go in one request at "high", with a seam rule and "[unreadable]
    instead of guessing" in the prompt. Max tokens now 4096. `vision_strips` in results and
    the --save-ocr header. Cost: gpt-4o-mini bills an image as 2833 + 5667 tokens per 512 px
    tile, so 4 strips ≈ 193k input tokens ≈ $0.029 per receipt (8× the whole photo's
    $0.0038; the estimate line now uses this tile math). By the same published prices
    gpt-4o images cost about half as much per tile (85 + 170 tokens at $2.50/M), so gpt-4o
    with strips may cost about the same per receipt as mini and read better: check
    `OCR_OPENAI_MODEL=gpt-4o` if mini with strips still invents items (the run's cost
    estimate assumes mini). draft_labels still sends one whole image (same 1/4 problem)
  - [x] Vision run 3, strips (2027-01-01, OCR text saved): vs the EasyOCR baseline, price F1
        0.56 → 0.78, date 73% → 86%, total correct 57% → 70%, failure 17% → 4%, success
        22% → 48%. But false success 9% → 26%: 6 receipts (6370, 6371, 8563, 8566, 8567,
        8569) pass validation with a wrong total and item F1 0.85–0.97. Mean $0.0290 (58×
        the baseline's $0.0005), mean 24.7 s (baseline 12.4), 1 reply cut off; retries 11
        self-correction, 8 RAG. Still weak: 8556 failure (F1 0, 58 s), 8557 (the sideways
        photo) F1 0.00, 8558 F1 0.29; these 3 cost less ($0.022–0.025), so fewer strips,
        probably landscape frames, where full-width strips cut across the text
    Results 20270102T035739Z.json. Compare vs baseline: 13 better, 4 worse (5416, 6370,
    8559, 8571), 4 mixed (6371, 8563, 8566, 8569: F1 up, total now wrong), 2 unchanged
  - False successes explained (Claude read 6370 and 6371: saved OCR, prediction, label):
    Vision read the printed total correctly both times. The first parse failed the
    items-sum check (one misread price; a deposit line), and LLM_SELF_CORRECTION then
    changed the total to the items' sum (6370) or dropped an item and changed the total to
    match (6371). Neither final total appears anywhere in the OCR text. So self-correction
    makes the check pass by editing the data. Fix: an attempt is valid only if its total is
    an amount printed in the OCR text it was parsed from; tell self-correction never to
    change a printed total. The other 4 not yet read
    Done (CLI, 2027-01-01, uncommitted; 495 tests): `domain/validation/grounding.py`
    (`amounts_in_text`, `total_is_grounded`); every attempt (first parse and each retry)
    is checked against the text it came from, an unprinted total is a medium error ("Total
    X not found in OCR text"), attempt_rank prefers a grounded total, and all three retry
    prompts say the printed total is ground truth. `total_grounded` in results, and
    "totals not in OCR text N" on the closing line. Known gaps: whole numbers up to 7
    digits count as amounts (for CORD's rupiah), so a whole-number total can match a
    quantity or time; item prices count too, so dropping an item and landing on another
    printed amount (e.g. the subtotal) still passes; an OCR misread of the total itself
    can't be caught. The items-sum check allows 1 cent
  - [x] Vision run 4, strips + grounded totals (2027-01-02, results 20270102T042235Z.json,
        OCR saved): vs run 3, total correct 70% → 91%, false success 26% → 4% (1: 8559),
        success 48% → 26%, partial 48% → 65%, failure 4% → 9%, price F1 0.78 → 0.72, same
        cost and time; 0 ungrounded totals kept; 2 replies cut off. All 6 earlier false
        successes now have the right total. Of the F1 drop, 0.04 is IMG_8566 alone
        (0.95 → failure); 6369 and 8565 also dropped (not read: may be run-to-run noise)
  - IMG_8566 failure (Claude read its OCR): after the header, Vision wrote "[unreadable]"
    on every line until the 4096-token cap (57 s). The new prompt's "write [unreadable]"
    rule started a repetition loop; run 3, without it, read this receipt at F1 0.95.
    Fix: drop the [unreadable] placeholder (keep "never guess")
  - IMG_8559, the remaining false success: Vision lost the right-hand price column for
    several lines (prices missing or out of place, "Total:" near the top), yet the parse
    balances to the printed total, so it passes with item F1 0.50. Grounding can't catch
    that; an item-level check could (later)
    Done (CLI, 2027-01-02, uncommitted; 495 tests): the prompt now says "never guess a
    line you can't read; leave out a line you can't read"; a test forbids "[unreadable]"
  - Next: re-run (vs run 4); handle a receipt rotated within the frame
    (8556–8558); then decide production OCR (auto with strips as the fallback vs always
    Vision) given Vision's ~$0.029/receipt
- [x] First private baseline, superseded by the one above (11 receipts, labels before the rule):
      success 27%, partial 36%, failure 36%, false success 9% (1), total correct 55%, mean
      price F1 0.50, date correct 60% (6/10), merchant 0% (not extracted). $0.0003 and 8.7 s
      mean per receipt; 0 Vision calls; retries: 4 RAG, 1 self-correction
  - The 4 failures (IMG_8556, 8557, 8558, 8561) are all empty parses (F1 0), the same ones as
    in the smoke test: OCR quality above the 0.25 Vision gate and no retry. They are the
    biggest bucket, and probably account for all 4 date misses
  - 3 partials have the right total but item F1 0.52–0.88; 1 false success (F1 0.86). Part of
    that may be label noise: these labels predate the discount rule
  - Too small to trust yet: finish labels, apply the discount rule, then re-run
  - Label audit by hand (2027-01-01, items − discount + tax + tip vs total): of the 11
    verified, 3 have errors that distort the baseline. The one "false success" (IMG_6367) is
    a label missing a repeated line, so the pipeline was right. IMG_8559 is missing a
    deposit line. IMG_8561.json holds IMG_8560's receipt (its "image" field says so). 5
    verified labels still put already-applied savings in `discount`. Of the unverified
    drafts, 8 of 10 don't balance (missing or extra lines, repeated-line counts, promo
    lines as items). `check_labels` now does this check
  - Phase 2 first experiment: the same set with Vision OCR forced for every receipt
    (~$0.004 each) vs EasyOCR, and "empty parse → Vision fallback"
- [ ] Questions for the first private results:
  - Coupon lines: settled for labels by the discount rule (folded into their item). Whether
    the pipeline folds them too is for Phase 2
  - Tax lines as items: does the pipeline list them as items?
  - Does the pipeline's date come out ISO? A non-ISO date scores as wrong
  - Merchant scores 0 until the parser extracts one (its schema is date, items, total):
    a pipeline gap for Phase 2
- [x] `openai` pinned in requirements-dev.txt (2.54.0)

Phase 2: compare pipelines, with numbers

- [ ] EasyOCR + gpt-4o-mini (current) vs vision-only (image straight to the model) vs one or two
      other models
- [ ] Structured output (`with_structured_output` / JSON-schema mode) against today's
      parse-and-retry loop
- [ ] Results table goes in the README

Phase 3: simplify, based on what Phase 2 shows

- [ ] One settings object loaded once (pydantic-settings) instead of import-time globals
- [ ] Flatten modules toward about six: ocr, extract, models, store, pipeline, cli
- [ ] Drop the `ProcessPoolExecutor`. Default to one image at a time; keep the thread caps
- [ ] If vision-only wins: remove EasyOCR, torch and the thread machinery entirely
- [ ] Alembic for future schema changes

Phase 4: documentation

- [ ] README: what it does, architecture diagram, eval results table, how the AI parts are tested
      (fakes only at the OCR/LLM boundary)
- [ ] One line on how the pipeline could later run in an AWS Lambda behind an upload endpoint,
      since OCR, LLM and storage are already passed in

## Gotchas

- Settings are computed at import time from the environment. `main.py` calls `load_dotenv()` first
  for that reason; any new entry point must do the same (until Phase 3's settings object)
- `.env` also feeds the thread-limit settings (`OCR_THREADS`, `MAX_WORKERS`, ...)
- `PYTORCH_ENABLE_MPS_FALLBACK` is set at the top of `services/ocr_service.py`, before torch loads.
  `config/ocr_config.py` now probes torch for a GPU when it's imported, so importing it before
  `ocr_service` loads torch first, before the variable is set. Import `ocr_config` only via
  `ocr_service` (not yet checked whether anything else imports it)
- Schema changes on an existing DB: `python migrations/migrate_schema.py <db>` (backs up first,
  `--dry-run` available, SQLite only). Until Alembic, update `models.py` and the script together
- Receipt content hash uses `.casefold()`; changing hash normalization changes stored hashes
- A failed/pending row from old code never blocks reprocessing; only success/partial count as saved
- Slowest tests: the MPS-fallback subprocess checks in `tests/services/ocr/test_gpu_default.py`
  (they import torch and EasyOCR). `tests/test_main_dotenv.py` also uses a subprocess (300 s
  timeout) but runs in well under a second
- No Postgres driver installed: a Postgres `DATABASE_URL` needs `pip install psycopg2-binary`
- `pyproject.toml` `py-modules` is just `api_response`; re-run `pip install -e .` only if you build
  a wheel
- New venvs: `python3.11 -m venv .venv` (a bare `python3` on macOS can be Apple's 3.9)
