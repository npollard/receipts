# Working notes

Forward-looking only: current state, open decisions, roadmap, gotchas. History lives in `git log`.

How we work: plan in the Claude desktop app → it writes a prompt → run it in the Claude CLI → paste
the CLI's summary and diff back → the desktop app updates this file → you commit. Only the desktop
app edits this file; CLI prompts end with "Don't edit docs/dev-notes.md".

## Current state (2026-12-28)

- Branch `overnight/audit-fixes`, all audit fixes committed; `master` hasn't changed since the audit
- Tests: 267 passed, 0 failed. Fakes only for OCR and the LLM; no test can reach OpenAI (conftest
  sets a fake key and an unroutable base URL)
- Uncommitted (CLI, 2026-12-28), two rounds:
  - OCR line breaks kept through normalization
  - Parser re-OCR (Vision) reported as `easyocr → vision`, and its text stored when it won
  - GPU on by default when MPS or CUDA is available (`OCR_USE_GPU` overrides);
    `PYTORCH_ENABLE_MPS_FALLBACK=1` set in code
  - No items plus a zero or missing total is a failure, no longer a partial
  - Retries keep the best attempt (`attempt_rank`: valid, then smallest total mismatch, then most
    items), not the latest
  - Vision tokens counted in per-receipt and per-run tokens and cost, also shown separately
    ("Vision (included above)"). Saved receipts store the combined number; the split isn't saved
- `receipts.db` (repo root, the default `DATABASE_URL`) on the current schema: 1 user, 3 receipts
  (2 success, 1 partial) from the first real run. Pre-migration backup:
  `receipts.backup-20261228.db` (git ignores it via `*.db`)
- Default run mode `dev`: 1 worker, GPU when available (EasyOCR about 3–5 s per image on MPS vs
  about 14 s on CPU, same output). Overrides: `OCR_USE_GPU`, `OCR_THREADS`, `MAX_WORKERS`,
  `EXECUTION_MODE=local|cloud`, `OCR_CONFIDENCE_THRESHOLD` (default 0.7)
- Cost per image: one gpt-4o-mini parse is about 1k in / 200–600 out tokens (about $0.0003). Vision
  runs below OCR quality 0.25 and on every `OCR_FALLBACK` retry whatever the quality; estimated
  about 25k input tokens (about $0.004) per full-size photo. Now counted, so the next run shows the
  real number; compare with the OpenAI usage page

## Open decisions

- [ ] Merge `overnight/audit-fixes` into `master`, or keep the branch (then `git checkout master`)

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
- [ ] Run it again with the database: the 3 saved should come back as duplicates with 0 tokens;
      failed images are processed again (failures aren't saved, so they never count as duplicates)

Findings (record stats only, never receipt contents):

- [ ] OCR confidence filter drops item names. Boxes below confidence 0.7 are discarded before rows
      are built: 42% of all boxes (191 of 455) across the 5 images, including 110 with words.
      Prices tend to clear 0.7, names don't, so only 50% of price rows have any words. At 0.5 it's
      76%, at 0.3 87%; quality scores barely move (0.73–0.87), so nothing extra goes to Vision.
      Row grouping itself is fine (center grouping adds little and merges rows on one image).
      Next: compare runs at `OCR_CONFIDENCE_THRESHOLD=0.3` and the default 0.7, then make it the
      default if it wins. Likely the real cause of the empty extractions
- [ ] Empty extractions (2 images, good OCR quality): line breaks were dropped (fixed) and names
      are filtered out (above). If they're still empty at 0.3, consider one text-only retry with a
      "this is a receipt, order may be jumbled" prompt, only when the text looks like a receipt
      (≥3 prices plus a total-type word), about $0.0003
- [ ] Decide: should `OCR_FALLBACK` call Vision when OCR quality is good? It's the main cost.
      Options: gate it on quality, keep it, or send images at `detail: low` (much cheaper, maybe
      less accurate; measure in Phase 2). Decide once a run shows real Vision token counts
- [ ] Decide: usage tracking for failures. "Saved usage" sums only saved receipts, so failed parses
      (and their Vision calls) are missing. CLI proposal: a `processing_runs` table (one row per
      image that reaches OCR: outcome, parse tokens, Vision tokens, cost, error, receipt id), summed
      for "Saved usage"; `migrate_schema.py` needs a copy block for it, or bring Alembic forward
- [ ] 1 partial on a long receipt: stated total far above the item sum in both runs. Lines are
      missed; a candidate for the vision-only comparison
- [ ] A success contained a non-item label as an item, with the sum still matching. Validation only
      checks that items add up to the total, so wrong item text passes. Phase 1's eval has to
      catch this

Phase 1: evaluation

- [ ] Pick a public receipt dataset (CORD or SROIE) and add a small labeled subset, about 20–50
      receipts, or a download script if the license doesn't allow committing it
- [ ] Eval script: run a pipeline over the set and report field accuracy (merchant, date, total,
      items), cost per receipt, time per receipt
- [ ] Optional: private local labels for my own receipts, gitignored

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
- `tests/test_main_dotenv.py` runs `main.py` in a subprocess with a 300 s timeout: the first place
  to look if the suite gets slow (importing `main` may load torch)
- No Postgres driver installed: a Postgres `DATABASE_URL` needs `pip install psycopg2-binary`
- `pyproject.toml` `py-modules` is just `api_response`; re-run `pip install -e .` only if you build
  a wheel
- New venvs: `python3.11 -m venv .venv` (a bare `python3` on macOS can be Apple's 3.9)
