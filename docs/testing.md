# Testing Guide

## Run All Tests

```bash
pip install -r requirements-dev.txt   # pytest + hypothesis
python -m pytest tests/ -q
```

No test calls OpenAI: `tests/conftest.py` sets a fake `OPENAI_API_KEY` and an unroutable
`OPENAI_BASE_URL` before anything loads `.env`, and replaces the EasyOCR reader so no OCR model
is loaded.

## Layout

- `tests/domain/`: parser, retry strategies, attempt ranking and validation rules
- `tests/services/`: OCRService (routing, scoring, Vision usage, GPU default, line layout), batch service, token tracking
- `tests/pipeline/`: the real `Processor` end to end, and `processing_runs` recording
- `tests/integration/`: repository on a temp SQLite file, idempotency, `main.py` end to end
- `tests/migrations/`: `migrations/migrate_schema.py` on seeded temp databases
- `tests/property/`: Hypothesis properties of the domain rules and the pipeline
- `tests/infrastructure/`: database session and engine cache
- `tests/` (top level): models, settings, output formatter, API response, `.env` loading

`tests/harness/pipeline_harness.py` runs the real `Processor`, `ReceiptParser`,
`ValidationService` and `ReceiptRepository` (temp SQLite); only OCR and the LLM are scripted
fakes (`ScriptedOCR`, `ScriptedLLM`), and a wrapper can make database writes fail.

`tests/test_main_dotenv.py` and the MPS-fallback checks in `tests/services/ocr/test_gpu_default.py`
start a subprocess; the latter import torch and EasyOCR, so they are the slowest.

## Specific Test Modules

```bash
python -m pytest tests/integration/ -q
python -m pytest tests/pipeline/test_processor.py -q
python -m pytest tests/services/ocr/test_scoring.py -q
```
