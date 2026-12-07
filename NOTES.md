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

## Test suite audit (proposed 2026-12-06; not started)

The suite was green while `main.py` saved nothing, the real DB save crashed and the retry strategies
never fired. A quick check suggests about half of the 380 tests never touch production code:

- `tests/harness/pipeline_harness.py` (1,131 lines) imports nothing from `src/`: its own
  `PipelineStatus` and `run()` re-implement OCR → parse → validate → persist with fakes.
  About 140 tests rely on it (`tests/harness/`, `tests/pipeline_tests/`, most of `tests/pipeline/`,
  the pipeline property tests, the snapshot tests)
- No `src/` imports at all: `tests/unit/*` (37 tests), `test_hashing_properties`,
  `test_validation_properties`, `test_user_management`, `test_failure_matrix`
- `test_parsing_properties` tests a test-local `_simulate_parse` (already skipped)

Plan:

- [ ] Sort every test file: tests real code / real code with fakes only at the edges (LLM, OCR, DB) /
      tests only fakes or test-local copies
- [ ] For each file, decide: keep, point at the real code, or delete. The key decision is whether
      `PipelineTestHarness.run()` should drive the real `Processor` with fakes plugged in
- [ ] Map the open backlog items to the tests that would catch them, so each fix starts from a failing test
- [ ] Write the findings up here for review before changing any test files

## Audit backlog (2026-12-06)

Critical / high:

- [x] Untrack `receipts.db` (8cd56fb)
- [x] Fix real-DB save: Decimal hashing, merchant extraction, line-item field mapping,
      store `receipt_data_hash`; `UserRepository` honours `database_url`
      (test: `tests/integration/test_repository_save.py`; 8cd56fb)
- [ ] Connect `BatchProcessingService` to `Processor` so `main.py` actually persists and
      checks duplicates (today the processor main.py builds is never used); each worker
      needs its own repository + user context
- [ ] Make `save_token_usage_to_persistence` / `print_usage_summary` real (they are stubs, so
      `--usage-summary-only` prints "not implemented")
- [ ] Error-driven retries never fire: `parse_text` replaces the real validation message with
      `"Validation failed"`, so the classifier returns `unknown`. Also make `ParsingResult.parsed`
      one type (dict vs `Receipt`; self-correction calls `.model_dump()` on a dict)
- [ ] Use one cached engine per DB URL in `session.py` (currently `create_engine` per session)
- [ ] EasyOCR is never used: `VisionProcessor.extract_text` always calls the vision LLM, and the
      OCR breakdown reports `easyocr` anyway. Route through `OCRService` or update the README
- [ ] Vision requests are always sent as `image/jpeg`, even PNGs
- [ ] Rewrite the SQLite branch of `migrations/add_idempotency_constraints.py` before anyone runs it:
      it drops the tables, then restores rows with `?` placeholders that `text()` rejects, so
      every row is skipped (data loss)
- [ ] `receipts.receipt_hash` is unique across all users (`models.py:69`): the same image from
      two users collides
- [ ] Reuse services across images instead of building new ones per image in `process_single_image`

Medium / cleanup:

- [ ] Hashing a missing file silently hashes the path string instead (`core/hashing.py`)
- [ ] `switch_user` puts the email into `user_id`; the repository expects a UUID
- [ ] Processor retries DB writes on any `Exception` (risk of non-idempotent writes)
- [ ] Nested retries: processor `RetryService` wraps `parse_text` and the parser has its own chain
- [ ] Inconsistent `validate()` / `validate_receipt()` call in the processor's retry branch
- [ ] `RetryService(max_retries=N)` means N total attempts, not N retries: rename or change
      the semantics (a property test had the wrong assumption)
- [ ] Migrations still use `sys.path.append` and import a nonexistent `database_models` module
      (fold into the migration rewrite)
- [ ] Prune about 30 redundant indexes on `receipts` / `line_items`
- [ ] `@tool` applied to instance methods (`receipt_parser.py`, `image_processing.py`): these can't work as tools
- [ ] Dead / "backward-compat" code: `DatabaseConnection`, `InMemoryRepository`, duplicate
      `process_single_image`, `parse_with_usage_tracking`, the old `print_*` helpers
- [ ] Replace `datetime.utcnow()` (deprecated)
- [ ] Drop unused heavy deps from runtime requirements (`psycopg2-binary`, etc.)
- [ ] `screenshot.png` / `test.png` are tracked: keep or remove?
