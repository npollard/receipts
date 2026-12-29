# Receipts

AI-powered receipt processing with production-grade LLM workflows—reliability, validation, error-driven retries, and controlled concurrency.

## Features

- **Hybrid OCR**: Local EasyOCR (GPU when available) + OpenAI Vision fallback for low-quality text
- **Validation-driven retries**: Self-correction and focused re-parse chosen by error severity; Vision re-OCR only when OCR quality is low
- **Clean architecture**: Parsing and validation behind interfaces, separate from OCR and storage
- **Controlled concurrency**: Single-layer parallelism with runtime guards
- **Full observability**: Token tracking (parse and Vision), cost estimation, per-image timing, saved usage for every processed image
- **Idempotent processing**: Duplicate detection by image hash and by receipt content hash

## Quick Start

```bash
# Setup
git clone <repository-url>
cd receipts
python3.11 -m venv .venv   # needs Python >= 3.10; .python-version pins 3.11.9 for pyenv
source .venv/bin/activate
pip install -r requirements.txt        # or requirements-dev.txt for pytest + hypothesis
pip install -e .                       # required: makes src/ importable

# Configure
cp .env.example .env       # then set OPENAI_API_KEY in .env (main.py loads it)
mkdir -p imgs              # Place receipt images here (.jpg, .jpeg, .png, .webp, .heic, .heif)

# Run
python main.py                       # Dev mode (single worker)
EXECUTION_MODE=local python main.py  # 2 workers
```

### Options

```bash
python main.py --imgs-dir path/to/images   # default: imgs
python main.py --user-email you@example.com  # whose receipts (default: DEFAULT_USER_EMAIL)
python main.py --no-db                     # process without saving or duplicate checks
python main.py --usage-summary-only        # print saved usage and cost, process nothing
```

- **Database**: SQLite `receipts.db` at the repo root by default; set `DATABASE_URL` to use another.
- **Upgrading an existing database**: `python migrations/migrate_schema.py receipts.db --dry-run`
  to see what would change, then without `--dry-run`. It backs the file up before changing anything.
- **Images**: JPEG, PNG, WebP and HEIC/HEIF, in any letter case, so iPhone photos work as taken.
  Each image is decoded once (`core/images.py`), turned upright from its EXIF orientation and converted
  to RGB; EasyOCR and Vision both get that image (Vision as JPEG). Duplicates are still detected from
  the original file's bytes.
- **GPU**: OCR uses the GPU (Apple MPS or CUDA) when torch can; `OCR_USE_GPU=true/false` overrides.

## Architecture (High Level)

```
Duplicate check → OCR → LLM parse + retries → Validation → Save → Record cost
```

- **Duplicate check**: An image this user already saved (same image hash) is skipped before OCR
- **OCR**: EasyOCR (local) → Vision API (fallback if quality < 0.25, or if EasyOCR errors)
- **LLM**: GPT-4o-mini structures OCR text into JSON
- **Retry**: Up to 2 retries; self-correction (small/medium total mismatch), focused-context re-parse
  (medium/large), Vision re-OCR only when OCR quality is below 0.25 and the text didn't already come
  from Vision. The best attempt is kept
- **Validation**: Pydantic rules; a valid parse is saved as success, an invalid one with items or a
  non-zero total as partial (for review); anything else is a failure and isn't saved
- **Record cost**: Every image that reached OCR gets a `processing_runs` row with its parse and Vision
  tokens and estimated cost, whatever the outcome
- **Concurrency**: Single-layer (BatchProcessingService) with enforced thread limits

## Example Output

Invented example of the per-receipt output (a batch summary and saved usage totals follow):

```
==============================
RECEIPT: receipt_001.jpg
==============================

STATUS: ✅ SUCCESS
RETRIES: NONE

OCR:
  Attempted: easyocr
  Selected: easyocr
  Quality Score: 0.78

TOTAL: $11.98

ITEMS (3):
- Milk .... $3.49
- Bread .... $2.50
- Coffee .... $5.99

ITEM SUM: $11.98

TOKENS:
- Input: 1180
- Output: 95
- Total: 1275

==============================
RECEIPT: receipt_002.jpg
==============================

STATUS: ⚠️  PARTIAL (saved for review)
RETRIES: LLM_SELF_CORRECTION, RAG_FOCUSED_CONTEXT

OCR:
  Attempted: easyocr
  Selected: easyocr
  Quality Score: 0.74

TOTAL: $9.75

ITEMS (2):
- Apples .... $3.49
- Cheese .... $4.99

ITEM SUM: $8.48
MISMATCH: $1.27

TOKENS:
- Input: 3540
- Output: 290
- Total: 3830

VALIDATION:
  Status: FAILED
  Reason: Total mismatch ($9.75 vs $8.48)
  Difference: $1.27
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Learn More

See `/docs` for:
- [Concurrency model](docs/concurrency.md)
- [Retry strategies](docs/retry-strategies.md)
- [Architecture deep dive](docs/architecture.md)
- [Testing guide](docs/testing.md)
