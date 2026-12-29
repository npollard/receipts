# Working notes

Running TODO list. Newest decisions at the top of each section; check items off as they land.

## Morning report (overnight run, 2026-12-06/07)

Branch `overnight/audit-fixes` (from `1b9bf6c`); `master` untouched, nothing pushed.

Commits:

| Commit | What |
|---|---|
| `fdfb9e0` | Test suite audit write-up (below) |
| `fe664c7` | Validation-driven retries actually fire; one `ParsingResult` type |
| `65dd84a` | One cached engine per database URL |
| `91543f2` | `ValidationService.validate_receipt`: accept / keep partial / reject |
| `e56de52` | `save_receipt` takes a `Receipt` or partial raw data; `find_by_image_hash` |
| `3b06cb6` | `Processor` is the one real pipeline; harness drives it with fake OCR + LLM only |
| `3809d68` | `main.py` → batch → `Processor`: saves, dedups, real usage totals; per-1M pricing |
| `9f69843` | OCR via `OCRService` (EasyOCR → Vision); real MIME types; `VisionProcessor` removed |
| `d707954` | `image_hash` unique per user, 5 indexes; one safe SQLite migration |
| `0b79634` | Phase 4 cleanup (dead code, fake-only tests, `utcnow`, missing-file hash, psycopg2) + `BASE_DIR` fix, test images removed (committed by you, 2026-12-28) |

Tests: baseline 380 passed / 14 skipped (394, 54% testing only fakes) → 306 passed at `d707954`
→ 216 passed / 0 skipped with the Phase 4 cleanup below → 221 passed / 0 failed on 2026-12-28
(+4 `tests/test_settings.py`, +1 `tests/test_main_dotenv.py`, casefold fix). Every remaining test exercises production
code; fakes exist only for OCR and the LLM. No test can reach OpenAI (fake key, unroutable base URL).

**Follow-up status (steps left open by the overnight run):**

1. [x] Phase 4 cleanup: done and committed in `0b79634` (the 16 leftover files deleted with
   `git rm`; the suite collects again).

2. [x] Local `receipts.db` migrated 2026-12-28 with `migrations/migrate_schema.py`. Backup at
   `receipts.backup-20261228.db` (ignored by git via `*.db`). The second run was a no-op. 1 user
   kept; the 2 `failed` receipts were dropped as planned (still in the backup).

3. [ ] Merge `overnight/audit-fixes` into `master` or keep the branch, then `git checkout master`
   (the working tree is still on the overnight branch).

Open questions for you:

- ~~`screenshot.png` / `test.png`~~: removed 2026-12-28 (`0b79634`); they were text-parsing test images and nothing referenced them
- ~~`src/receipts.db`~~: deleted 2026-12-28 (was 0 bytes). It existed because the default
  `DATABASE_URL` pointed into `src/`, fixed below
- `pyproject.toml` `py-modules` is now just `api_response`. The editable install keeps working;
  re-run `pip install -e .` only if you build a wheel.

Run costs to expect: about 15 s of EasyOCR per image on CPU, then one gpt-4o-mini parse (about
1k input / 200 output tokens, roughly $0.0003) and a retry only when validation fails. All 5 images
in `imgs/` scored 0.73–0.79 on EasyOCR, so no Vision calls.

## Roadmap

Goal: this is mainly a project for experimenting with AI and showing it on a resume. The real
value is measuring AI behavior and deciding things based on the numbers. A phone app (photo →
cloud processing → spending view) is a someday-maybe, not a target.

Constraints:

- Real receipts in `imgs/` never go into the repo: no images, OCR text, or labels derived from
  them. Published numbers use a public dataset
- Dev laptop is a fanless MacBook Air. EasyOCR on CPU pegs every core, which is what caused the
  earlier overheating. Real runs: one image at a time, torch capped at 2–4 threads. Tests never
  run real OCR

Phase 0: first real run

- [ ] `python main.py` on the 5 local images: check saves, statuses, cost summary (expect about
      $0.0015 total, about 75 s)
- [ ] Run it again: all 5 should come back as duplicates with 0 tokens
- [ ] Decide: merge `overnight/audit-fixes` into `master`, or keep the branch (same as Morning
      report step 3)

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

## Environment

- [x] Rebuild `.venv` on pyenv 3.11.9 (was a 3.9/3.11 hybrid running Apple CLT Python 3.9.6)

Follow-ups once on 3.11 (separate changes):

- [x] Remove the `urllib3==1.26.20` pin and the `NotOpenSSLWarning` filter in `tests/conftest.py`
- [x] Add `hypothesis` to `requirements-dev.txt` so the property-test modules run
      (install it: `pip install -r requirements-dev.txt`)
- [x] Move `pytest` out of `requirements.txt` into `requirements-dev.txt`
- [x] Drop the `sys.path` hacks in `main.py`, `tests/conftest.py`, the integration tests and
      `batch_service.py`; the editable install (`pip install -e .`) now provides `src/`
      (urllib3 / dev requirements / sys.path: 2fb5190)
- [x] `tests/property/test_parsing_properties.py` (tested `_simulate_parse`, a stand-in) deleted; the
      real parser is property-tested through the pipeline (`property/test_pipeline_properties.py`)
- [x] `pyproject.toml` only discovered packages, so a wheel shipped none of the top-level modules
      (`api_response`, `image_processing`, `user_manager`): added `py-modules`, checked by
      building a wheel and importing from an isolated install
- [x] Update README Quick Start: `requirements-dev.txt`, a Tests section, and `python3.11 -m venv`
      (a bare `python3` on macOS can be Apple's 3.9, which is how the old venv broke)

## Overnight run (planned 2026-12-06)

Scope: test suite audit, then fixes for all Critical / high and Medium items below.
Decisions made beforehand:

- Git: work on branch `overnight/audit-fixes`, one commit per fix; `master` untouched, no push
- OCR: EasyOCR first, Vision fallback below quality 0.25, as the README describes
  (EasyOCR is free and local; Vision is a paid OpenAI call per image)
- Test harness: change `PipelineTestHarness.run()` to drive the real `Processor`, with fakes only at
  the edges (OCR, LLM, DB)
- Schema: per-user `receipt_hash` and index pruning ship with a migration, which is also run on the
  local `receipts.db` (back it up first; its contents don't matter yet)

## Test suite audit (done 2026-12-06, overnight run, Phase 1)

Baseline on `1b9bf6c`: 380 passed, 14 skipped (394 collected).

Groups: **A** tests real code · **B** real code with fakes only at the edges (LLM, OCR, DB) ·
**C** tests only fakes or test-local copies · **C\*** tests a production branch that exists only
for tests (`BatchProcessingService._process_with_fakes`).

| File | Tests | Group | Plan |
|---|---|---|---|
| `harness/test_pipeline_harness.py` | 14 | C | rewire (harness → real `Processor`) |
| `harness/test_retry_sequences.py` | 9 | C | rewire |
| `harness/test_scenarios.py` | 16 | C | rewire |
| `pipeline_tests/test_pipeline_behavior.py` | 17 | C | rewire |
| `pipeline/test_execution_trace.py` | 13 | C | rewire |
| `pipeline/test_failure_matrix.py` | 12 | C | rewire |
| `pipeline/test_idempotency_behavior.py` | 8 | C | rewire |
| `pipeline/test_invalid_transitions.py` | 6 | C | rewire |
| `pipeline/test_termination_guarantees.py` | 9 | C | rewire |
| `property/test_pipeline_properties.py` | 17 | C | rewire |
| `snapshots/test_parsing_snapshots.py` | 17 | C | rewire |
| `property/test_parsing_properties.py` | 14 | C (skipped) | rewrite against `ReceiptParser` + fake LLM |
| `property/test_hashing_properties.py` | 7 | C (own md5 `compute_data_hash`) | rewrite against `core.hashing` |
| `property/test_validation_properties.py` | 11 | C (tautologies, e.g. `assert total >= 0`) | rewrite against `Receipt` model |
| `unit/test_env_config.py` | 17 | C (own `ConfigParser`) | rewrite against `OCRConfig` / runtime config |
| `unit/test_token_aggregation.py` | 10 | C (own `TokenUsage`) | delete; `tracking.TokenUsage` already covered |
| `unit/test_user_context.py` | 10 | C (own `UserContextManager`) | delete; replace with real `switch_user` tests |
| `integration/test_user_management.py` | 4 | C (prints, no real calls) | delete |
| `services/test_batch_service.py` | 12 | C\* | rewire to real `Processor`-backed batch path |
| `integration/test_integrated_pipeline.py` | 2 | C\* | rewire with the batch path |
| `integration/test_receipt_processing.py` | 3 | B (monkeypatched real classes) | keep, update to new contract |
| `pipeline/test_processor_repository_contract.py` | 1 | B | keep |
| `domain/parsing/test_receipt_parser.py` | 9 | B | keep |
| `domain/parsing/test_retry_strategies.py` | 6 | B | keep |
| `domain/parsing/test_unified_parser.py` | 2 | B | keep |
| `services/ocr/test_fallback.py` / `test_ocr_pipeline.py` / `test_scoring.py` | 31 / 11 / 18 | B (real `OCRService`, mocked EasyOCR/Vision) | keep |
| `domain/validation/test_validation_service.py` | 13 | A | keep |
| `pipeline/test_pipeline_helpers.py` | 4 | A | keep |
| `integration/test_idempotency.py` | 2 | A (real SQLite) | keep; drop its `sys.modules` purge |
| `integration/test_repository_save.py` | 2 | A | keep |
| `services/test_retry_service.py` | 16 | A | keep |
| `services/token_tracking/test_token_tracking.py` | 10 | A | keep |
| `services/test_file_service.py` | 24 | A, but `FileHandlingService` is used nowhere in `src/` | delete with the dead code |
| `test_api_response.py` / `test_models.py` | 6 / 11 | A | keep |
| `integration/test_performance.py` | 0 collected (class isn't `Test*`) | n/a | delete (benchmark script, needs a real DB) |
| `integration/test_env_setup.py` | 0 collected | n/a | delete (script) |

Totals: 211 / 394 (54%) in group C, plus 14 in C\*. Only the A and B files (about 169 tests) could have caught a
production regression.

What the C tests miss: `PipelineTestHarness.run()` is its own pipeline with different rules from `Processor`.
It runs OCR before the duplicate check (`Processor` checks duplicates first), has its own Vision fallback with
threshold 0.5 (the real fallback is inside `OCRService`, threshold 0.25), and has a validation retry loop
that picks which stage to retry. `Processor` has none of that.

New bugs found while auditing:

- The real `ValidationService` has neither `validate_receipt` nor `validate`, so `Processor` falls back to
  an inline stub that always says valid
- `Processor` wraps `parser.parse_text` in `RetryService`, but `parse_text` never raises, so the retry never
  fires and an invalid parse goes on to the always-valid stub and is persisted

Backlog item → test that would catch it (none existed for any of them):

| Backlog item | Test to add |
|---|---|
| `main.py` never persists / token stubs | end-to-end batch test on temp SQLite with fake OCR + LLM |
| Retries never fire | `ReceiptParser` test: total mismatch → classifier gets the real message → self-correction runs |
| `ParsingResult.parsed` type | parser tests assert `Receipt` on every path |
| Engine per session | session test: same engine for the same URL |
| EasyOCR unused / wrong OCR stats | `VisionProcessor` test: delegates to `OCRService`, reports the method used |
| MIME type | Vision request test for png / jpeg / webp |
| Cross-user `receipt_hash` | repository test: two users save the same image |
| Destructive migration | migration test on a seeded temp DB copy |
| Services per image | batch test counting service construction |
| No real validator in `Processor` | harness rewired to `Processor` with the real `ValidationService` |
| Missing-file hash, `switch_user`, persist retry on any exception, `max_retries` naming | unit tests in the matching modules |

Done so far (overnight):

- `test_unified_parser.py` deleted (printed output and asserted that dead methods exist)
- `test_idempotency.py` rewritten on a per-test temp DB: its `sys.modules` purge re-imported
  `domain.models.receipt`, giving two `Receipt` classes and order-dependent `isinstance` failures
- Old `PipelineTestHarness` (a test-only copy of the pipeline) deleted, with every test file built on
  it: `harness/test_*`, `pipeline_tests/`, `pipeline/test_execution_trace|failure_matrix|
  idempotency_behavior|invalid_transitions|termination_guarantees`, `property/test_pipeline_properties`,
  `snapshots/` (compared the fake parser's configured output to JSON files, so it couldn't fail on
  production code), `pipeline/test_pipeline_helpers` and `test_processor_repository_contract`
  (their helpers are gone)
- Replacement: `tests/harness/pipeline_harness.py` drives the real `Processor` + `ReceiptParser` +
  `ValidationService` + `ReceiptRepository` (temp SQLite); only OCR and the LLM are scripted.
  Scenarios kept where they mean something for the real pipeline (`tests/pipeline/test_processor.py`,
  20 tests: happy path, OCR retries / give-up, duplicate by image and by content, self-correction,
  partial save, Vision re-OCR, LLM outage, transient vs integrity save errors, bounded work) and
  as properties (`tests/property/test_pipeline_properties.py`). Dropped as harness-only behaviour:
  Vision fallback inside the pipeline (it lives in `OCRService`, covered by `services/ocr/test_fallback.py`),
  a `RetryService` wrapper around parsing, validation retries routed by stage, merchant/currency fields
  that the real `Receipt` doesn't have
- With batch on the real pipeline (D), also deleted `integration/test_integrated_pipeline.py` (fake
  vision processor + fake parser through `_process_with_fakes`) and the now-unused legacy fakes
  (`tests/fakes/`, `tests/harness/fakes/`, `tests/harness/builders/`)
- Deviation from the plan order: the `Processor` redesign (Phase 3 territory) was done together
  with the harness rewire, because the harness can only drive a coherent pipeline

Plan:

- [x] Sort every test file (table above)
- [x] Decide per file (Plan column)
- [x] Map backlog items to tests (table above)
- [x] Write up findings (this section)

## Audit backlog (2026-12-06)

Critical / high:

- [x] Untrack `receipts.db` (8cd56fb)
- [x] Fix real-DB save: Decimal hashing, merchant extraction, line-item field mapping,
      store `receipt_data_hash`; `UserRepository` honours `database_url`
      (test: `tests/integration/test_repository_save.py`; 8cd56fb)
- [x] `BatchProcessingService` runs every image through `Processor`, so `main.py` persists and
      checks duplicates. `main.py` resolves the user from `--user-email` (default
      `DEFAULT_USER_EMAIL`) via `UserRepository`; `--no-db` processes without saving; new
      `--imgs-dir`. Exit code 1 only when every image failed. Batch summary now shows partial and
      duplicate counts and this run's estimated cost. Tests: `tests/services/test_batch_service.py`,
      `tests/integration/test_main.py` (end to end on temp SQLite, scripted OCR/LLM)
- [x] Token usage summary is real: `ReceiptRepository.get_usage_totals()` sums this user's saved
      receipts (count by status, tokens, cost); `--usage-summary-only` and the end of each run print
      it. Removed the stubs (`save_token_usage_to_persistence`, `print_usage_summary`, the
      always-zero `TokenUsageService.get_usage_summary`)
- [x] Error-driven retries never fired: the real Pydantic message is now passed through
      (`describe_validation_errors`), so the classifier sees "Total X does not match sum of items Y".
      `ParsingResult.parsed` is always a `Receipt` (only when valid); the best invalid JSON is in
      `raw_data`, and `retries` lists the strategies used. Removed the dead `parse_with_retry`,
      `parse_with_usage_tracking`, `@tool parse_receipt_text` and helpers (`parse_with_retry` called
      a `RetryService` method that doesn't exist). Tests: `tests/domain/parsing/test_validation_driven_retry.py`
- [x] Cost estimates were 1000x too high: prices are now per 1M tokens (`input_cost_per_1m`).
      Rows already in `receipts.db` keep the old inflated `estimated_cost`: recomputed by the
      schema migration (G)
- [x] One cached engine + sessionmaker per DB URL in `session.py`; `close_all_sessions()` disposes them
      (tests: `tests/infrastructure/test_session.py`; conftest disposes engines after each test)
- [x] EasyOCR is used: the pipeline runs on `OCRService` (EasyOCR, Vision when quality < 0.25 or
      EasyOCR errors), matching the README. `VisionProcessor` (`image_processing.py`, Vision-only,
      with `@tool` on instance methods) deleted, and dropped from `py-modules` in pyproject.
      Observability reports `vision` (was `fallback`) when Vision supplied the text.
      Tests: `tests/services/ocr/test_ocr_routing.py`
- [x] EasyOCR smoke test on `imgs/` (offline: models from `~/.EasyOCR`, downloads disabled, Vision
      stubbed to fail, OpenAI unroutable; stats only). 5/5 JPGs stay on EasyOCR, quality
      0.731-0.788 vs threshold 0.25, 285-524 chars, ~15-16 s each on CPU with 1 OCR thread
      (reader load 1.3 s). So a normal run makes one LLM parse call per image, no Vision calls
- [x] Vision requests use the file's MIME type (`image_mime_type`), not always `image/jpeg`
- [x] Removed the global `OCRService` monkeypatch from `tests/conftest.py`; routing is tested with the
      engines stubbed per instance, pipeline tests use the harness's `ScriptedOCR`
- [x] A missing / corrupt image no longer costs paid calls: `OCRService` raises `ImageProcessingError`
      without trying Vision, and `Processor` doesn't retry it (was: EasyOCR twice, then Vision, x3)
- [x] Importing `ocr_service` after torch had started work crashed (`set_num_interop_threads`);
      both callers now use `config.runtime_config.limit_torch_threads`
- [x] Migrations replaced by one script, `migrations/migrate_schema.py` (SQLite): backs the file up
      (`<name>.backup-YYYYMMDD.db`, via the sqlite backup API), then in one transaction rebuilds
      users / receipts / line_items from `models.py` copying shared columns, keeps only
      success/partial receipts (newest per user+image), recomputes `estimated_cost` at per-1M
      prices, drops old indexes / triggers / `receipt_items`, checks foreign keys and the result
      schema before COMMIT. No-op on a current DB; `--dry-run`; refuses Postgres. The three old
      scripts (data-losing SQLite branch, `sys.path` hacks, nonexistent `database_models` import)
      are deleted. Tests: `tests/migrations/test_migrate_schema.py` (legacy layout, previous model
      layout, idempotency, dry run, app works afterwards)
- [x] Duplicate-image key is per user: `receipt_hash` (globally unique) dropped; `image_hash` with
      `UNIQUE (user_id, image_hash)`. Lookups ignore legacy failed/pending rows, and a new result
      replaces such a row. Removed the unused pending → success / failure repository flow
      (`create_pending_receipt`, `update_receipt_success`, `update_failure`,
      `find_existing_receipt_by_image_hash`, `check_duplicate_receipt_data`)
- [x] Services are built once per worker process (pool `initializer`) or once per sequential batch,
      not per image. Tests can inject a `Processor` (replaces `_process_with_fakes`)
- [x] `Processor` rewritten as the one real pipeline: dedup by image hash → OCR (3 attempts) →
      `parse_with_validation_driven_retry` → `ValidationService.validate_receipt` (new: accept / partial /
      reject) → persist (retries only transient DB errors). Removed the always-valid stub, the
      `RetryService` wrapper around parsing (nested retries), `InMemoryRepository`, the persistence
      gateway / duplicate detector / data mapper
- [x] A reply with no items or total (`{}`, or the prompt's own "nothing found" JSON) validated as a
      `Receipt`, so the parser called it valid and never retried; now an `empty` failure that goes
      straight to Vision re-OCR when OCR quality is low
- [x] Partial saves crashed on odd JSON types (e.g. merchant `[None]`); merchant must be a string, the
      partial check needs real items or a numeric total. Found by the new pipeline property test
- [x] Tests are hermetic for OpenAI: conftest sets a fake `OPENAI_API_KEY` and an unroutable
      `OPENAI_BASE_URL` before `.env` is loaded, so no test can use the real key or reach the API
- [x] `enforce_thread_limits` crashed when called after torch had started work (e.g. importing
      `main` in a test); `set_num_interop_threads` failure is now ignored
- [x] Engine cache (commit B) could deadlock: `get_session_factory` held a non-reentrant lock while
      calling `get_engine` for a URL not seen yet. Now an `RLock`, with a regression test
- [x] Every SQLAlchemy error was wrapped as `DatabaseConnectionError` (so programming errors were
      retried as "transient"); now connection/lock → `DatabaseConnectionError`, integrity →
      `DataIntegrityError`, other → `StorageError`

Medium / cleanup:

- [x] Hashing a missing file raises `FileNotFoundError` instead of hashing the path string; the
      repository reports it as `StorageError` (tests in `test_idempotency.py`, `test_repository_save.py`)
- [x] `switch_user` (email put into `user_id`) went away with the old `Processor`; `main.py` resolves
      `--user-email` to a real user id via `UserRepository` (covered by `tests/integration/test_main.py`).
      The unused `UserManager` (`src/user_manager.py`) deleted and dropped from `py-modules`
- [x] Processor retried DB writes on any `Exception`; now only transient errors, and saves are idempotent
- [x] Nested retries: the processor no longer wraps parsing in `RetryService`
- [x] Inconsistent `validate()` / `validate_receipt()` calls: the processor only uses `validate_receipt`
- [x] `RetryService(max_retries=N)` meant N total attempts: nothing uses `RetryService` any more, so it
      is deleted with its tests. The retry limits that remain are named for what they count
      (`max_ocr_attempts`, `max_persist_attempts`, `MAX_VALIDATION_RETRIES`)
- [x] Migrations' `sys.path.append` / nonexistent `database_models` import: scripts deleted (see above)
- [x] Indexes pruned from ~35 to 5 named ones: receipts (user+image unique, user+data hash,
      user+created, user+status), line_items (receipt_id). Users rely on the email UNIQUE
- [x] `@tool` applied to instance methods: both are gone (`VisionProcessor` deleted)
- [x] Dead / "backward-compat" code removed: `DatabaseConnection` (+ `DatabaseManager` /
      `...Helper` aliases), `InMemoryRepository`, duplicate `process_single_image`,
      `parse_with_usage_tracking`, the old `print_*` helpers, `FileHandlingService`
      (`services/file_service.py`), `RetryService`, the `ai_parsing` / `AIParser` alias shim.
      Checked by importing `main`, the batch worker path and the migration and listing `src/`
      modules that never load: only `infrastructure/llm/openai_chat.py` (imported lazily by the
      parser) remains
- [x] `datetime.utcnow()` replaced with `datetime.now(timezone.utc)` (only use was in the repository)
- [x] `psycopg2-binary` dropped from `requirements.txt`: no Postgres URL anywhere (`.env`,
      `.env.example`, config defaults are SQLite) and nothing imports it. The models' Postgres UUID
      branch stays (SQLAlchemy, no driver needed); setting a Postgres `DATABASE_URL` would now
      need `pip install psycopg2-binary`. Confirmed 2026-12-28: keep it out
- [x] Remaining fake-only tests deleted or replaced: `unit/*` (own `ConfigParser`, `TokenUsage`,
      `UserContextManager`), `integration/test_user_management.py` (prints only),
      `property/test_parsing_properties.py` (`_simulate_parse`), `test_hashing_properties.py`
      (own md5), `test_validation_properties.py` (tautologies), `test_performance.py` /
      `test_env_setup.py` (scripts, 0 tests). New `property/test_domain_properties.py` checks the
      real `Receipt` total / price rules and `calculate_receipt_data_hash` invariants
- [x] `screenshot.png` / `test.png` removed (2026-12-28, working tree only: stage with
      `git add -u screenshot.png test.png`)
- [x] Default `DATABASE_URL` pointed at `src/receipts.db`: `BASE_DIR` in `src/config/settings.py`
      was `src/`. Now the repo root (`Path(__file__).resolve().parent.parent.parent`), so the
      default is the root `receipts.db`, the test default `test_receipts.db` and `IMAGES_DIR`
      the root `imgs/`. Empty `src/receipts.db` deleted. Tests: `tests/test_settings.py`
      (BASE_DIR, default URL/path with `DATABASE_URL` unset, test default, explicit URL wins; 0b79634)
- [x] `calculate_receipt_data_hash` lower-cased descriptions with `.lower()`, which doesn't make
      case variants equal for every character: `'µ'` (micro sign) → upper `'Μ'` → lower `'μ'`.
      Found by `property/test_domain_properties.py::test_content_hash_ignores_item_order_and_description_case`,
      which failed. Fixed 2026-12-28: `.casefold()` in `core/hashing.py` (changes hashes only for
      such characters, e.g. `ß` → `ss`; the migrated DB holds no receipts, so nothing to recompute)
- [x] `main.py` imported `config` before calling `load_dotenv()`, so a `DATABASE_URL` in `.env`
      was ignored (`settings.DATABASE_URL` is computed at import). Fixed 2026-12-28: `load_dotenv()`
      is now the first thing `main.py` does, above the `config.runtime_config` import (that import
      already loads `config/settings.py`). So `.env` now also reaches `create_config_from_env()`
      (thread limits). Test: `tests/test_main_dotenv.py` runs a copy of `main.py` from a temp dir
      with its own `.env`, in a subprocess, so the real `.env` is never read or changed
