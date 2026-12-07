# Working notes

Running TODO list. Newest decisions at the top of each section; check items off as they land.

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
- [ ] `tests/property/test_parsing_properties.py` tests `_simulate_parse`, a stand-in defined in the
      test file, not `ReceiptParser`, and only one class defines it. Module is skipped for now:
      rewrite against the real parser with a fake LLM, or delete
      (deferred to the test suite audit)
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

- [ ] Hashing a missing file silently hashes the path string instead (`core/hashing.py`)
- [ ] `switch_user` puts the email into `user_id`; the repository expects a UUID
- [x] Processor retried DB writes on any `Exception`; now only transient errors, and saves are idempotent
- [x] Nested retries: the processor no longer wraps parsing in `RetryService`
- [x] Inconsistent `validate()` / `validate_receipt()` calls: the processor only uses `validate_receipt`
- [ ] `RetryService(max_retries=N)` means N total attempts, not N retries: rename or change
      the semantics (a property test had the wrong assumption)
- [x] Migrations' `sys.path.append` / nonexistent `database_models` import: scripts deleted (see above)
- [x] Indexes pruned from ~35 to 5 named ones: receipts (user+image unique, user+data hash,
      user+created, user+status), line_items (receipt_id). Users rely on the email UNIQUE
- [x] `@tool` applied to instance methods: both are gone (`VisionProcessor` deleted)
- [ ] Dead / "backward-compat" code: `DatabaseConnection`, `InMemoryRepository`, duplicate
      `process_single_image`, `parse_with_usage_tracking`, the old `print_*` helpers
- [ ] Replace `datetime.utcnow()` (deprecated)
- [ ] Drop unused heavy deps from runtime requirements (`psycopg2-binary`, etc.)
- [ ] `screenshot.png` / `test.png` are tracked: keep or remove?
