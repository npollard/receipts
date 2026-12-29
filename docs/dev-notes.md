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
- [ ] Downscale model-bound JPEGs to a 2048 px long side: OpenAI shrinks to that anyway, so
      no accuracy change, but full-size 24–48 MP phone photos make multi-MB uploads (20 MB
      limit per image). EasyOCR input size is a separate, eval-driven question
- [ ] Photos into `eval/data/private/images/`
- [ ] Draft (`python -m eval.draft_labels`), verify every label against paper, then
      `python -m eval.run_eval --dataset private --limit 50`
- [ ] Questions for the first private results:
  - Coupon/discount lines: labels keep them out of items (in `discount`), but the pipeline
    makes items sum to the total, so it may list them as negative items; that would lower
    price F1 and flag false successes on correct answers. Decide which convention is "right"
  - Tax lines as items, same question
  - Does the pipeline's date come out ISO? A non-ISO date scores as wrong
  - Merchant scores 0 until the parser extracts one (its schema is date, items, total):
    a pipeline gap for Phase 2
- [ ] Small follow-ups: `openai` is imported directly by `eval/draft_labels.py` but only
      installed via langchain-openai (pin it in requirements-dev.txt); `.gif` is accepted by
      `draft_labels` but not by `run_eval`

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
