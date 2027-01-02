"""Batch processing service with controlled concurrency

This service is the SINGLE layer controlling parallelism in the application.
It uses ProcessPoolExecutor for parallel processing while ensuring no nested
parallelism occurs (OCR threads must be 1 when using multiple workers).
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from uuid import UUID
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor, as_completed

from contracts.interfaces import BatchProcessingInterface
from tracking import TokenUsage
from core.file_operations import get_image_files
from core.logging import get_batch_logger
from utils.output_formatter import format_receipt_result
from pipeline.processor import PipelineResult, PipelineStatus, Processor
from config import get_runtime_config, RuntimeConfig

# Reduce logging noise - set specific loggers to WARNING level
logging.getLogger('services.ocr_service').setLevel(logging.WARNING)
logging.getLogger('domain.validation.validation_service').setLevel(logging.WARNING)

logger = get_batch_logger(__name__)


@dataclass
class BatchObservability:
    """What a batch run did: counts by outcome, time, tokens and OCR methods."""
    total_images: int
    successful: int
    failed: int
    total_time_ms: float
    avg_time_per_image_ms: float
    total_tokens: TokenUsage
    ocr_breakdown: Dict[str, int]  # count by OCR method
    partial: int = 0
    duplicates: int = 0
    results: List[PipelineResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_images': self.total_images,
            'successful': self.successful,
            'partial': self.partial,
            'duplicates': self.duplicates,
            'failed': self.failed,
            'total_time_ms': round(self.total_time_ms, 2),
            'avg_time_per_image_ms': round(self.avg_time_per_image_ms, 2),
            'total_tokens': self.total_tokens.to_dict(),
            'ocr_breakdown': self.ocr_breakdown,
        }


def _set_worker_thread_limits(ocr_threads: int) -> None:
    """Cap native thread pools. Must run before torch / numpy are imported in the process."""
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TORCH_NUM_THREADS'):
        os.environ[var] = str(ocr_threads)


def build_processor(database_url: Optional[str] = None, user_id: Optional[UUID] = None,
                    ocr_mode: str = "auto") -> Processor:
    """The production pipeline. Without a user_id nothing is saved (--no-db).

    ocr_mode: "auto" (EasyOCR, Vision as fallback), "easyocr" (no Vision at all, so the
    parser's Vision re-OCR retry is off too) or "vision" (Vision only). See OCRService.
    """
    from services.ocr_service import OCRService
    from domain.parsing.receipt_parser import ReceiptParser
    from domain.validation.validation_service import ValidationService

    repository = None
    if user_id is not None:
        from infrastructure.database import ReceiptRepository
        repository = ReceiptRepository(user_id, database_url)

    ocr_service = OCRService(ocr_mode=ocr_mode)
    return Processor(
        ocr_service=ocr_service,
        # Without an OCR service the parser has no Vision re-OCR retry: "easyocr" means no Vision.
        parser=ReceiptParser(ocr_service=None if ocr_mode == "easyocr" else ocr_service),
        validator=ValidationService(),
        repository=repository,
    )


# One Processor per worker process, built once by the pool initializer (loading the
# OCR model and LLM client per image was most of the per-image cost).
_worker_processor: Optional[Processor] = None


def _init_worker(ocr_threads: int, database_url: Optional[str], user_id: Optional[UUID]) -> None:
    global _worker_processor
    _set_worker_thread_limits(ocr_threads)
    _worker_processor = build_processor(database_url, user_id)


def _process_in_worker(image_path: str) -> PipelineResult:
    return _worker_processor.process(image_path)


class BatchProcessingService(BatchProcessingInterface):
    """Runs images through the pipeline with controlled concurrency.

    This is the SINGLE layer controlling parallelism. With max_workers > 1 each worker
    process gets its own Processor (OCR threads must be 1 then, see RuntimeConfig).
    """

    def __init__(
        self,
        runtime_config: Optional[RuntimeConfig] = None,
        *,
        database_url: Optional[str] = None,
        user_id: Optional[UUID] = None,
        processor: Optional[Processor] = None,
        verbose: bool = True,
    ):
        self.logger = logger
        self.config = runtime_config or get_runtime_config()
        self.database_url = database_url
        self.user_id = user_id
        self.processor = processor  # injected: always sequential, in this process
        self.verbose = verbose
        self.logger.debug(f"BatchProcessingService initialized with {self.config.get_summary()}")

    def process_batch(self, image_files: List[Path]) -> Tuple[int, int, TokenUsage, BatchObservability]:
        """Process images. Returns (successful, failed, token_usage, observability).

        successful counts SUCCESS results; failed counts FAILURE. Partial saves and
        duplicates are reported in the observability object.
        """
        start = time.time()
        paths = [str(p) for p in image_files]
        if not paths:
            self.logger.warning("No images to process")

        if self.processor is not None:
            results = self._process_sequential(paths, self.processor)
        elif self.config.max_workers > 1 and len(paths) > 1:
            results = self._process_parallel(paths)
        elif paths:
            _set_worker_thread_limits(self.config.ocr_threads)
            results = self._process_sequential(paths, build_processor(self.database_url, self.user_id))
        else:
            results = []

        observability = self._summarize(results, (time.time() - start) * 1000)
        self._log_batch_summary(observability)
        return observability.successful, observability.failed, observability.total_tokens, observability

    def _process_parallel(self, paths: List[str]) -> List[PipelineResult]:
        results: Dict[str, PipelineResult] = {}
        with ProcessPoolExecutor(
            max_workers=self.config.max_workers,
            initializer=_init_worker,
            initargs=(self.config.ocr_threads, self.database_url, self.user_id),
        ) as executor:
            futures = {executor.submit(_process_in_worker, path): path for path in paths}
            for future in as_completed(futures):
                path = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # worker crashed or failed to start
                    self.logger.error(f"Failed to process {path}: {e}")
                    result = PipelineResult(image_path=path, status=PipelineStatus.FAILURE,
                                            error=f"Worker error: {e}", ocr_method="error")
                results[path] = result
                self._report(result)
        return [results[path] for path in paths]

    def _process_sequential(self, paths: List[str], processor: Processor) -> List[PipelineResult]:
        results = []
        for path in paths:
            if self.verbose:
                self._print_processing_header(path)
            result = processor.process(path)
            results.append(result)
            self._report(result)
        return results

    def _summarize(self, results: List[PipelineResult], total_ms: float) -> BatchObservability:
        def count(status):
            return sum(1 for r in results if r.status == status)

        tokens = TokenUsage()
        ocr_breakdown: Dict[str, int] = {}
        for r in results:
            tokens.add_usage(r.token_usage.input_tokens, r.token_usage.output_tokens)
            if r.status != PipelineStatus.DUPLICATED:
                ocr_breakdown[r.ocr_method] = ocr_breakdown.get(r.ocr_method, 0) + 1

        return BatchObservability(
            total_images=len(results),
            successful=count(PipelineStatus.SUCCESS),
            failed=count(PipelineStatus.FAILURE),
            partial=count(PipelineStatus.PARTIAL),
            duplicates=count(PipelineStatus.DUPLICATED),
            total_time_ms=total_ms,
            avg_time_per_image_ms=total_ms / len(results) if results else 0.0,
            total_tokens=tokens,
            ocr_breakdown=ocr_breakdown,
            results=results,
        )

    def _report(self, result: PipelineResult) -> None:
        if self.verbose:
            self._print_result(result)

    def _print_processing_header(self, image_path) -> None:
        """Print structured header before processing a receipt"""
        from pathlib import Path
        # Handle both Path objects and strings
        if isinstance(image_path, str):
            filename = Path(image_path).name
        else:
            filename = image_path.name
        print(f"\n{'='*60}")
        print(f"PROCESSING: {filename}")
        print(f"{'='*60}")
        print("PIPELINE:")
        print("- OCR → Parsing → Validation")

    def _print_result(self, result: PipelineResult) -> None:
        """Print formatted result for a single image"""
        formatted = {
            'image_path': result.image_path,
            'status': result.status.value,
            'success': result.status == PipelineStatus.SUCCESS,
            'parsed_receipt': result.receipt_data,
            'retries': result.retries,
            'validation_error': result.error,
            'token_usage': {
                'input_tokens': result.token_usage.input_tokens,
                'output_tokens': result.token_usage.output_tokens,
                'total_tokens': result.token_usage.get_total_tokens(),
                'vision_input_tokens': result.vision_input_tokens,
                'vision_output_tokens': result.vision_output_tokens,
            },
            'processing_time_ms': round(result.duration_ms, 1),
            'ocr_method': result.ocr_method,
            'ocr_duration_ms': round(result.ocr_duration_ms, 1),
            'ocr_attempted_methods': result.ocr_attempted_methods,
            'ocr_quality_score': result.ocr_quality,
        }
        print(format_receipt_result(formatted))

    def _log_batch_summary(self, obs: BatchObservability) -> None:
        """Log detailed batch summary at debug level to reduce output noise"""
        logger.debug(f"Batch done: {obs.to_dict()}")

    def validate_image_files(self, imgs_dir: Path) -> List[Path]:
        """Validate and get list of image files to process"""
        if not imgs_dir.exists():
            logger.error(f"Directory 'imgs' not found: {imgs_dir}")
            return []

        image_files = get_image_files(imgs_dir)

        if not image_files:
            logger.warning(f"No image files found in {imgs_dir}")
            return []

        logger.info(f"Found {len(image_files)} image files to process")
        return image_files

    def print_batch_summary_clean(self, observability: BatchObservability) -> None:
        """Print clean, readable batch summary"""
        total = observability.total_images
        successful = observability.successful
        failed = observability.failed
        success_rate = (successful / total * 100) if total > 0 else 0

        # Format times
        total_time_s = observability.total_time_ms / 1000
        avg_time_s = observability.avg_time_per_image_ms / 1000

        # Format OCR breakdown
        ocr_lines = []
        for method, count in sorted(observability.ocr_breakdown.items()):
            ocr_lines.append(f"  {method}: {count}")

        print()
        print("=" * 50)
        print("BATCH SUMMARY")
        print("=" * 50)
        print()
        print(f"Total: {total}")
        print(f"Success: {successful}")
        print(f"Partial (saved for review): {observability.partial}")
        print(f"Duplicates (skipped): {observability.duplicates}")
        print(f"Failed: {failed}")
        print(f"Success Rate: {success_rate:.0f}%")
        print()
        print("Performance:")
        print(f"  Total Time: {total_time_s:.1f}s")
        print(f"  Avg/Image: {avg_time_s:.1f}s")
        print()
        print("OCR Usage:")
        if ocr_lines:
            for line in ocr_lines:
                print(line)
        else:
            print("  N/A")
        print()
        print("Tokens (this run):")
        print(f"  Total: {observability.total_tokens.get_total_tokens():,}")
        vision_in = sum(r.vision_input_tokens for r in observability.results)
        vision_out = sum(r.vision_output_tokens for r in observability.results)
        if vision_in or vision_out:
            print(f"  Vision OCR (included above): {vision_in:,} input / {vision_out:,} output")
        print(f"  Estimated cost: ${observability.total_tokens.get_estimated_cost():.4f}")
        print()
        print("=" * 50)
