# Concurrency Model

## Single-Layer Parallelism Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Application Entrypoint (main.py)                            │
│  ├── Enforces thread limits BEFORE heavy imports             │
│  ├── OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS │
│  └── (importing OCRService caps torch to OMP_NUM_THREADS)    │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  BatchProcessingService (SINGLE parallelism layer)           │
│  ├── ProcessPoolExecutor(max_workers=MAX_WORKERS)            │
│  ├── Each worker: one Processor (OCR + Parser), built once  │
│  └── No shared stateful objects across processes            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Worker Process                                             │
│  ├── OCRService (OCR_THREADS=1 when parallel)              │
│  ├── ReceiptParser                                          │
│  └── Sequential processing within worker                    │
└─────────────────────────────────────────────────────────────┘
```

With one worker (or one image) everything runs in the main process, one image at a time.

## Execution Modes

| Mode | MAX_WORKERS | OCR_THREADS | Use Case |
|------|-------------|-------------|----------|
| **dev** (default) | 1 | 1 | Safe development, debugging, testing |
| **local** | 2 | 1 | Local batch processing on laptops |
| **cloud** | 4 | 1 | Cloud deployment with more resources |

## Environment Variables

```bash
# Execution mode (dev/local/cloud)
export EXECUTION_MODE=local

# Override defaults (optional)
export MAX_WORKERS=2        # Number of parallel workers (default: by mode)
export OCR_THREADS=1        # Must be 1 when MAX_WORKERS > 1 (default: 1)
export TORCH_THREADS=1      # Default: OCR_THREADS. Only applied if torch is already
                            # imported when limits are enforced; otherwise torch
                            # follows OMP_NUM_THREADS (default: OCR_THREADS)
export OCR_USE_GPU=false    # Default: on when torch can use MPS or CUDA
```

## Runtime Guard

The application enforces **no nested parallelism**:
- If `MAX_WORKERS > 1` AND `OCR_THREADS > 1` → RuntimeError
- This ensures exactly ONE layer controls parallelism

## Performance Characteristics

- **GPU (default when available)**: EasyOCR runs on Apple MPS or CUDA; about 3–5 s per image on MPS
- **CPU**: torch threads are capped at `OCR_THREADS` (1 by default), so each worker uses about one
  core; uncapped, EasyOCR on CPU uses every core
- **Local / cloud modes**: 2 or 4 worker processes, each with its own OCR model in memory
