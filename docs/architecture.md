# Architecture Deep Dive

## Layers

```
┌─────────────────────────────────────────────────────────┐
│                    Interface Layer                       │
│  (CLI: main.py)                                          │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                   Application Layer                     │
│  BatchProcessingService: hands images to workers        │
│  Processor (pipeline/processor.py): runs one image      │
│  end to end                                              │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                     Domain Layer                        │
│  (ReceiptParser, ValidationService, Receipt model)      │
│  Gets its LLM and OCR service through interfaces        │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  Infrastructure Layer                   │
│  (OCRService: EasyOCR + Vision, OpenAI chat, SQLite     │
│   repository)                                            │
└─────────────────────────────────────────────────────────┘
```

## Pipeline Flow (one image, `Processor.process`)

```
Image file (.jpg/.jpeg/.png/.webp/.heic/.heif)
  │
  ▼
Duplicate check (hash of the file's bytes) ── already saved ──→ DUPLICATED (no OCR, no cost, not recorded)
  │
  ▼
Decode once (core/images.py): HEIC via pillow-heif, EXIF orientation applied, RGB
  │
  ▼
OCR: EasyOCR ── quality < 0.25 or EasyOCR error ──→ OpenAI Vision (image sent as JPEG)
  │
  ▼
LLM parse ──→ invalid? up to 2 retries:
  │             self-correction (small/medium mismatch)
  │             focused-context re-parse (medium/large)
  │             Vision re-OCR + re-parse (only if OCR quality < 0.25
  │                                        and the text isn't from Vision)
  │           best attempt kept
  ▼
Validation ── valid ──────────────→ save receipt (success)
           ── items or total ≠ 0 ─→ save receipt (partial, for review)
           ── nothing usable ─────→ failure (not saved)
  │
  ▼
Record the run in processing_runs (any outcome): parse + Vision tokens, cost
```

## Key Design Decisions

- **Interface-driven design**: `ImageProcessingInterface` and `ReceiptParsingInterface` define the OCR and parser contracts; the parser receives its OCR service and LLM by injection, which is how tests swap in fakes
- **Domain kept apart from infrastructure**: `ReceiptParser` and `ValidationService` don't import OCR or storage; the only infrastructure import is the default LLM factory (`infrastructure.llm`), loaded lazily when no LLM is injected
- **Local OCR first**: EasyOCR runs locally (free; on the GPU when available) and falls back to OpenAI Vision only when quality is below the threshold or EasyOCR errors
- **Lazy initialization**: The EasyOCR reader is created on first use, and `OCRService` is imported only when a processor is built, so tests never load the OCR model
- **Structured validation**: Pydantic v2 models enforce schema + data types; a total must match the item sum within $0.01
- **Retry strategies adapt to error severity**: Small/medium total mismatch → self-correction; medium/large → focused-context re-parse; Vision re-OCR only when OCR quality is low (never by severity). Of all attempts, the best is kept (`attempt_rank`: valid, then smallest total−items gap, then most items)
- **Keep what's useful, drop what isn't**: An invalid parse with items or a non-zero total is saved as partial for review; no items with a zero or missing total is a failure and isn't saved
- **OCR quality score**: `domain/validation/ocr_quality.py` scores text 0–1 from length, price patterns, total keywords ("total", "subtotal", "amount"), word quality and a noise penalty (capped at 0.4 when there are neither prices nor total keywords). The only threshold used is the Vision fallback at 0.25 (`OCR_QUALITY_THRESHOLD`; the parser's re-OCR gate is the constant `LOW_OCR_QUALITY = 0.25`)
- **Single-layer parallelism**: BatchProcessingService is the ONLY layer controlling concurrency
- **Thread limits enforced at entrypoint**: `main.py` sets OMP, MKL, OpenBLAS (and related) thread variables before torch, numpy or EasyOCR are imported; importing `OCRService` caps torch's threads to `OMP_NUM_THREADS`

## Storage

SQLite via SQLAlchemy (`infrastructure/database/`), tables from `models.py`:

- **users**: one row per email
- **receipts**: saved results only (`success` or `partial`), with OCR text, parsed data, tokens and cost
- **line_items**: the items of a validated receipt
- **processing_runs**: one row per image that reached OCR, whatever the outcome (success, partial,
  failure, or a content duplicate found at save), with parse and Vision tokens and estimated cost.
  Usage totals (`--usage-summary-only`, "SAVED USAGE") sum this table, so failed parses count

Duplicates are detected per user by image hash (before OCR) and by receipt content hash (at save).
`migrations/migrate_schema.py` upgrades an existing SQLite file to the current schema: it backs the
file up, rebuilds the tables in one transaction keeping their data, and backfills a run for each
saved receipt that has none. `--dry-run` shows what it would do.
