# Working notes

Forward-looking only: current state, open decisions, roadmap, gotchas. History lives in `git log`.

How we work: plan in the Claude desktop app → it writes a prompt → run it in the Claude CLI → paste
the CLI's summary and diff back → the desktop app updates this file → you commit. Only the desktop
app edits this file; CLI prompts end with "Don't edit docs/dev-notes.md".

## Current state (2026-12-28)

- Branch `overnight/audit-fixes`, all audit fixes committed; `master` hasn't changed since the audit
- Tests: 221 passed, 0 failed. Fakes only for OCR and the LLM; no test can reach OpenAI (conftest
  sets a fake key and an unroutable base URL)
- `receipts.db` (repo root, the default `DATABASE_URL`) migrated to the current schema: 1 user,
  0 receipts. Backup: `receipts.backup-20261228.db` (git ignores it via `*.db`)
- Default run mode `dev`: 1 worker, 1 OCR thread (cool, slow). Override with `OCR_THREADS=2`,
  `MAX_WORKERS`, `EXECUTION_MODE=local|cloud`
- Expected cost per image: about 15 s of EasyOCR on CPU, then one gpt-4o-mini parse (about 1k in /
  200 out tokens, about $0.0003). Vision is only called below OCR quality 0.25; offline smoke test
  scored the 5 local images 0.73–0.79, so no Vision calls expected

## Open decisions

- [ ] Merge `overnight/audit-fixes` into `master`, or keep the branch (then `git checkout master`)
## Roadmap

Goal: mainly a project for experimenting with AI and showing it on a resume. The value is measuring
AI behavior and deciding things based on the numbers. A phone app (photo → cloud processing →
spending view) is a someday-maybe, not a target.

Constraints:

- Real receipts in `imgs/` never go into the repo: no images, OCR text, or labels derived from
  them. Published numbers use a public dataset
- Dev laptop is a fanless MacBook Air. EasyOCR on CPU pegs every core (the cause of the earlier
  overheating). Real runs: one image at a time, torch capped at 2–4 threads. Tests never run real OCR

Phase 0: first real run

- [ ] `python main.py` on the 5 local images: check saves, statuses, cost summary (expect about
      $0.0015 total, about 75 s)
- [ ] Run it again: all 5 should come back as duplicates with 0 tokens

Phase 1: evaluation (the most valuable step for a resume)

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

Phase 4: show it off

- [ ] README: what it does, architecture diagram, eval results table, how the AI parts are tested
      (fakes only at the OCR/LLM boundary)
- [ ] One line on how the pipeline could later run in an AWS Lambda behind an upload endpoint,
      since OCR, LLM and storage are already passed in

Someday: phone app → upload to the cloud → same pipeline in Lambda → spending view. Nothing to
build now.

## Gotchas

- Settings are computed at import time from the environment. `main.py` calls `load_dotenv()` first
  for that reason; any new entry point must do the same (until Phase 3's settings object)
- `.env` also feeds the thread-limit settings (`OCR_THREADS`, `MAX_WORKERS`, ...)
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
