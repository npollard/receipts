"""The receipt pipeline: duplicate check -> OCR -> parse -> validate -> persist.

`Processor.process(image_path)` is the single real path an image takes, used by
the batch service and by tests (with fakes only at the edges: OCR, LLM, DB).
"""

import logging
import os
import time
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional

from core.exceptions import DatabaseConnectionError, ImageProcessingError
from core.hashing import calculate_image_hash
from domain.models.receipt import Receipt
from tracking.usage import TokenUsage

logger = logging.getLogger(__name__)

# PipelineStatus -> processing_runs.outcome
RUN_OUTCOMES = {"SUCCESS": "success", "PARTIAL": "partial", "FAILURE": "failure", "DUPLICATED": "duplicate"}

DEFAULT_MAX_OCR_ATTEMPTS = 3
DEFAULT_MAX_PERSIST_ATTEMPTS = 3

# Persistence errors worth retrying: lost connections, locked SQLite files.
# Integrity / validation errors fail immediately.
TRANSIENT_PERSIST_ERRORS = (DatabaseConnectionError,)


class PipelineStatus(str, Enum):
    SUCCESS = "SUCCESS"        # valid receipt (saved, if a repository is configured)
    PARTIAL = "PARTIAL"        # invalid but useful data kept for review
    FAILURE = "FAILURE"        # nothing usable, or a stage failed
    DUPLICATED = "DUPLICATED"  # this user already has this image or this receipt content


@dataclass
class TraceEntry:
    stage: str            # DEDUP, OCR, PARSE, VALIDATE, PERSIST
    success: bool
    attempt: int = 1
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    image_path: str
    status: PipelineStatus = PipelineStatus.FAILURE
    image_hash: Optional[str] = None
    receipt_id: Optional[str] = None
    receipt: Optional[Receipt] = None             # set when the parse validated
    raw_data: Optional[Dict[str, Any]] = None     # best parsed JSON, valid or not
    ocr_text: str = ""
    error: Optional[str] = None
    retries: List[str] = field(default_factory=list)  # parser retry strategies used
    token_usage: TokenUsage = field(default_factory=TokenUsage)  # parse calls + Vision OCR calls
    vision_input_tokens: int = 0    # the Vision share of token_usage
    vision_output_tokens: int = 0
    vision_truncated: bool = False  # a Vision OCR reply (OCR stage or parser re-OCR) hit max_tokens
    vision_strips: int = 0          # images (receipt strips) sent to Vision OCR, all calls
    total_grounded: Optional[bool] = None  # the parse's total is printed in its OCR text (None: no total)
    ocr_method: str = "none"
    ocr_quality: float = 0.0
    ocr_attempted_methods: List[str] = field(default_factory=list)
    ocr_duration_ms: float = 0.0
    duration_ms: float = 0.0
    was_duplicate: bool = False
    persisted: bool = False
    trace: List[TraceEntry] = field(default_factory=list)

    @property
    def retry_count(self) -> int:
        return len(self.retries)

    @property
    def receipt_data(self) -> Dict[str, Any]:
        """Plain dict of the receipt for display: validated data, else the best attempt."""
        if self.receipt is not None:
            return self.receipt.to_plain_dict()
        return dict(self.raw_data or {})


class Processor:
    """Runs one image through the pipeline. Never raises for per-image problems."""

    def __init__(
        self,
        ocr_service=None,
        parser=None,
        validator=None,
        repository=None,
        *,
        max_ocr_attempts: int = DEFAULT_MAX_OCR_ATTEMPTS,
        max_persist_attempts: int = DEFAULT_MAX_PERSIST_ATTEMPTS,
    ):
        if ocr_service is None:
            from services.ocr_service import OCRService
            ocr_service = OCRService()
        if parser is None:
            from domain.parsing.receipt_parser import ReceiptParser
            parser = ReceiptParser(ocr_service=ocr_service)
        if validator is None:
            from domain.validation.validation_service import ValidationService
            validator = ValidationService()

        self.ocr_service = ocr_service
        self.parser = parser
        self.validator = validator
        self.repository = repository  # None: process without saving or duplicate checks
        self.max_ocr_attempts = max_ocr_attempts
        self.max_persist_attempts = max_persist_attempts

    def process(self, image_path: str) -> PipelineResult:
        start = time.time()
        result = PipelineResult(image_path=str(image_path))
        try:
            self._run(result)
        except Exception as e:  # last-resort guard: one bad image must not stop a batch
            result.status = PipelineStatus.FAILURE
            result.error = f"Unexpected pipeline error: {e}"
        self._record_run(result)
        result.duration_ms = (time.time() - start) * 1000
        return result

    def _record_run(self, result: PipelineResult) -> None:
        """Record what this image cost (processing_runs), whatever the outcome.

        Only images that reached OCR: a duplicate caught before OCR cost nothing. A failed
        write is logged and never changes the image's result.
        """
        if self.repository is None or not any(entry.stage == "OCR" for entry in result.trace):
            return
        usage = result.token_usage
        try:
            self.repository.record_run(
                image_hash=result.image_hash,
                outcome=RUN_OUTCOMES.get(result.status.name, "failure"),
                parse_input_tokens=usage.input_tokens - result.vision_input_tokens,
                parse_output_tokens=usage.output_tokens - result.vision_output_tokens,
                vision_input_tokens=result.vision_input_tokens,
                vision_output_tokens=result.vision_output_tokens,
                estimated_cost=Decimal(str(round(usage.get_estimated_cost(), 6))),
                error=result.error,
                receipt_id=result.receipt_id if result.persisted else None,
            )
        except Exception as e:
            logger.warning(f"Could not record processing run for {result.image_path}: {e}")

    # -- stages ----------------------------------------------------------------

    def _run(self, result: PipelineResult) -> None:
        path = result.image_path
        if not os.path.isfile(path):
            result.error = f"Image not found: {path}"
            return

        image_hash = calculate_image_hash(path)
        result.image_hash = image_hash

        if self.repository is not None:
            existing = self.repository.find_by_image_hash(image_hash)
            self._trace(result, "DEDUP", True, duplicate=existing is not None)
            if existing is not None:
                result.status = PipelineStatus.DUPLICATED
                result.was_duplicate = True
                result.receipt_id = _id_of(existing)
                return

        if not self._ocr(result):
            return

        parsing = self.parser.parse_with_validation_driven_retry(
            result.ocr_text, path, ocr_quality=result.ocr_quality, ocr_method=result.ocr_method)
        result.raw_data = parsing.raw_data
        result.retries = list(parsing.retries or [])
        parse_usage = parsing.token_usage or TokenUsage()
        result.token_usage.add_usage(parse_usage.input_tokens, parse_usage.output_tokens)
        if parsing.vision_usage is not None:
            self._add_vision_tokens(result, parsing.vision_usage.input_tokens,
                                    parsing.vision_usage.output_tokens)
        result.vision_truncated = result.vision_truncated or getattr(parsing, "vision_truncated", False) is True
        result.vision_strips += _count(getattr(parsing, "vision_strips", 0))
        grounded = getattr(parsing, "total_grounded", None)
        result.total_grounded = grounded if isinstance(grounded, bool) else None
        # The parser may have re-OCR'd the image (OCR_FALLBACK). Report it, and when the
        # result came from that text, store and report the text it was parsed from.
        result.ocr_attempted_methods.extend(parsing.reocr_methods or [])
        if parsing.ocr_text:
            result.ocr_text = parsing.ocr_text
            result.ocr_method = parsing.ocr_method or result.ocr_method
        self._trace(result, "PARSE", parsing.valid, retries=result.retries, error=parsing.error,
                    reocr_methods=list(parsing.reocr_methods or []))

        outcome = self.validator.validate_receipt(parsing)
        self._trace(result, "VALIDATE", outcome.is_valid, preserve_partial=outcome.preserve_partial,
                    errors=list(outcome.errors))
        if outcome.is_valid:
            result.receipt = parsing.parsed
            result.status = PipelineStatus.SUCCESS
        elif outcome.preserve_partial:
            result.status = PipelineStatus.PARTIAL
            result.error = "; ".join(outcome.errors) or "Validation failed"
        else:
            result.status = PipelineStatus.FAILURE
            result.error = "; ".join(outcome.errors) or "No receipt data could be extracted"
            return

        if self.repository is not None:
            self._persist(result, image_hash)

    def _ocr(self, result: PipelineResult) -> bool:
        last_error = "no text extracted"
        for attempt in range(1, self.max_ocr_attempts + 1):
            try:
                text, obs = self.ocr_service.extract_text_with_observability(result.image_path)
            except ImageProcessingError as e:  # unreadable image: retrying won't help
                self._trace(result, "OCR", False, attempt, error=str(e))
                result.status = PipelineStatus.FAILURE
                result.error = f"OCR failed: {e}"
                return False
            except Exception as e:
                last_error = str(e) or type(e).__name__
                self._trace(result, "OCR", False, attempt, error=last_error)
                continue

            if obs is not None:
                self._add_vision_tokens(result, getattr(obs, "vision_input_tokens", 0),
                                        getattr(obs, "vision_output_tokens", 0))
                result.ocr_method = obs.method
                result.ocr_quality = obs.quality_score
                result.ocr_attempted_methods = list(obs.attempted_methods or [])
                result.ocr_duration_ms += obs.duration_ms
                result.vision_truncated = result.vision_truncated or getattr(obs, "vision_truncated", False) is True
                result.vision_strips += _count(getattr(obs, "vision_strips", 0))
            if text and text.strip():
                if obs is None:  # no measurement from the OCR service: score the text here
                    result.ocr_quality = self.ocr_service.score_ocr_quality(text)
                result.ocr_text = text
                self._trace(result, "OCR", True, attempt, method=result.ocr_method, quality=result.ocr_quality)
                return True

            last_error = "no text extracted"
            self._trace(result, "OCR", False, attempt, error=last_error)

        result.status = PipelineStatus.FAILURE
        result.error = f"OCR failed after {self.max_ocr_attempts} attempts: {last_error}"
        return False

    def _persist(self, result: PipelineResult, image_hash: str) -> None:
        usage = result.token_usage
        kwargs = dict(
            status="success" if result.status == PipelineStatus.SUCCESS else "partial",
            raw_data=result.raw_data,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            estimated_cost=Decimal(str(round(usage.get_estimated_cost(), 6))),
            ocr_confidence=result.ocr_quality,
            image_hash=image_hash,
            retry_count=result.retry_count,
            processing_error=result.error,
        )

        for attempt in range(1, self.max_persist_attempts + 1):
            try:
                saved, outcome = self.repository.save_receipt(
                    result.image_path, result.ocr_text, result.receipt, **kwargs
                )
            except TRANSIENT_PERSIST_ERRORS as e:
                self._trace(result, "PERSIST", False, attempt, error=str(e), transient=True)
                if attempt == self.max_persist_attempts:
                    return self._persist_failed(result, e, attempt)
                continue
            except Exception as e:
                self._trace(result, "PERSIST", False, attempt, error=str(e), transient=False)
                return self._persist_failed(result, e, attempt)

            result.receipt_id = _id_of(saved)
            if outcome == "duplicate":
                result.status = PipelineStatus.DUPLICATED
                result.was_duplicate = True
            else:
                result.persisted = True
            self._trace(result, "PERSIST", True, attempt, outcome=outcome)
            return

    def _persist_failed(self, result: PipelineResult, error: Exception, attempts: int) -> None:
        result.status = PipelineStatus.FAILURE
        result.error = f"Saving failed after {attempts} attempt(s): {error}"

    @staticmethod
    def _add_vision_tokens(result: PipelineResult, input_tokens: int, output_tokens: int) -> None:
        """Vision calls are paid: count them in the image's usage, and separately."""
        input_tokens, output_tokens = input_tokens or 0, output_tokens or 0
        if input_tokens or output_tokens:
            result.vision_input_tokens += input_tokens
            result.vision_output_tokens += output_tokens
            result.token_usage.add_usage(input_tokens, output_tokens)

    @staticmethod
    def _trace(result: PipelineResult, stage: str, success: bool, attempt: int = 1, **data) -> None:
        result.trace.append(TraceEntry(stage, success, attempt, data))


def _count(value: Any) -> int:
    """An int count from an OCR/parse result field; anything else (e.g. a Mock) is 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _id_of(record: Any) -> Optional[str]:
    if record is None:
        return None
    if isinstance(record, dict):
        return record.get("id")
    value = getattr(record, "id", None)
    return str(value) if value is not None else None


# -----------------------------------------------------------------------------
# Image discovery
# -----------------------------------------------------------------------------

def validate_and_get_image_files(paths):
    """Image files (core.images.SUPPORTED_IMAGE_SUFFIXES, any case) from files and directories."""
    from pathlib import Path

    from core.images import find_images, is_supported_image

    # Handle single path (string or Path object)
    if isinstance(paths, (str, Path)):
        paths = [paths]

    # Collect all image files
    image_files = []
    for p in paths:
        # Convert to Path object if string
        path_obj = Path(p) if isinstance(p, str) else p

        if not path_obj.exists():
            continue

        # If it's a directory, scan it (not recursively) for images, sorted by name
        if path_obj.is_dir():
            image_files.extend(find_images(path_obj))
        # If it's a file with a supported suffix, add it
        elif path_obj.is_file() and is_supported_image(path_obj):
            image_files.append(path_obj)

    # Return list of strings for compatibility
    return [str(p) for p in image_files]


# Alias for legacy imports
ReceiptProcessor = Processor
