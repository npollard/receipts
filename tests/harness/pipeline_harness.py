"""PipelineHarness: the real Processor with fakes only at the edges.

Real: Processor, ReceiptParser (prompts, validation, retry strategies),
ValidationService, ReceiptRepository on a temporary SQLite file, hashing.
Fake: OCR (`ScriptedOCR`) and the LLM (`ScriptedLLM`), both scripted call by call.

    harness = PipelineHarness(tmp_path)
    image = harness.image("receipt.jpg")
    harness.ocr.then_text("MILK 3.49\\nTOTAL 3.49")
    harness.llm.then_json(receipt_json(3.49, 3.49))
    result = harness.run(image)
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Union

from domain.parsing.receipt_parser import ReceiptParser
from domain.validation.validation_service import ValidationService
from infrastructure.database import ReceiptRepository, UserRepository
from infrastructure.database.models import (
    ProcessingRun as OrmProcessingRun, Receipt as OrmReceipt, ReceiptItem as OrmReceiptItem,
)
from infrastructure.database.session import create_tables, get_read_session
from pipeline.processor import PipelineResult, Processor
from services.ocr_service import OCRObservability


def receipt_json(total: Optional[float], *prices: float, date: str = "2026-01-15") -> Dict[str, Any]:
    """The JSON object the LLM is asked to return."""
    return {
        "date": date,
        "total": total,
        "items": [{"description": f"Item {i}", "price": p} for i, p in enumerate(prices, start=1)],
    }


class ScriptedOCR:
    """OCR edge fake. Each call to extract_text_with_observability takes the next step.

    A step is a string (text, method "easyocr"), a tuple (text, method, quality[, vision
    tokens as (input, output)]) or an exception to raise. When the script runs out, the
    default step repeats. A call with use_vision_fallback=True is the parser's re-OCR: it
    returns `vision_text` and reports `vision_usage` tokens, without taking a step.
    """

    def __init__(self, default: Union[str, tuple, Exception, None] = None):
        self._steps: List[Any] = []
        self.default = default
        self.calls: List[str] = []
        self.vision_calls: List[str] = []
        self.vision_text = ""
        self.vision_usage = (0, 0)
        self.vision_truncated = False   # the re-OCR reply stopped at max_tokens
        self.quality = 0.9

    def then_text(self, text: str, method: str = "easyocr", quality: float = 0.9,
                  vision_tokens: tuple = (0, 0)) -> "ScriptedOCR":
        self._steps.append((text, method, quality, vision_tokens))
        return self

    def then_raise(self, error: Exception) -> "ScriptedOCR":
        self._steps.append(error)
        return self

    def extract_text_with_observability(self, image_path: str, use_vision_fallback: bool = False):
        if use_vision_fallback:
            self.vision_calls.append(image_path)
            obs = self._obs(self.vision_text, "vision", 0.0, self.vision_usage)
            obs.vision_truncated = self.vision_truncated
            return self.vision_text, obs
        self.calls.append(image_path)
        step = self._steps.pop(0) if self._steps else self.default
        if step is None:
            raise AssertionError("ScriptedOCR has no step left for this call")
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            step = (step, "easyocr", self.quality)
        text, method, quality = step[:3]
        vision_tokens = step[3] if len(step) > 3 else (0, 0)
        self.quality = quality
        return text, self._obs(text, method, quality, vision_tokens)

    @staticmethod
    def _obs(text, method, quality, vision_tokens):
        return OCRObservability(method=method, start_time=0.0, end_time=0.01, quality_score=quality,
                                text_length=len(text), confidence_threshold=0.7, attempted_methods=[method],
                                vision_input_tokens=vision_tokens[0], vision_output_tokens=vision_tokens[1])

    # Used by the parser's OCR-fallback retry strategy
    def extract_text(self, image_path: str, use_vision_fallback: bool = False) -> str:
        self.vision_calls.append(image_path)
        return self.vision_text

    def score_ocr_quality(self, text: str) -> float:
        return self.quality


class ScriptedLLM:
    """LLM edge fake. Each invoke() returns the next scripted reply (or raises it)."""

    def __init__(self):
        self._replies: List[Any] = []
        self.prompts: List[str] = []
        self.usage = {"input_tokens": 100, "output_tokens": 20}

    def then_json(self, data: Dict[str, Any]) -> "ScriptedLLM":
        self._replies.append(json.dumps(data))
        return self

    def then_text(self, text: str) -> "ScriptedLLM":
        self._replies.append(text)
        return self

    def then_raise(self, error: Exception) -> "ScriptedLLM":
        self._replies.append(error)
        return self

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        if not self._replies:
            raise AssertionError("ScriptedLLM has no reply left for this call")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply, usage_metadata=dict(self.usage))


class FlakyRepository:
    """Wraps the real repository; the next N saves (or run records) raise the given errors first."""

    def __init__(self, inner: ReceiptRepository):
        self.inner = inner
        self.failures: List[Exception] = []
        self.run_record_failures: List[Exception] = []
        self.save_attempts = 0

    def fail_next_run_records(self, *errors: Exception) -> "FlakyRepository":
        self.run_record_failures.extend(errors)
        return self

    def record_run(self, **kwargs):
        if self.run_record_failures:
            raise self.run_record_failures.pop(0)
        return self.inner.record_run(**kwargs)

    def get_usage_totals(self):
        return self.inner.get_usage_totals()

    def fail_next_saves(self, *errors: Exception) -> "FlakyRepository":
        self.failures.extend(errors)
        return self

    def find_by_image_hash(self, image_hash: str):
        return self.inner.find_by_image_hash(image_hash)

    def save_receipt(self, *args, **kwargs):
        self.save_attempts += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.inner.save_receipt(*args, **kwargs)


class PipelineHarness:
    def __init__(self, tmp_path: Path, user_email: str = "harness@example.com", persist: bool = True):
        self.tmp_path = Path(tmp_path)
        self.database_url = f"sqlite:///{self.tmp_path / 'receipts.db'}"
        create_tables(self.database_url)
        self.user = UserRepository(self.database_url).get_or_create_user(user_email)

        self.ocr = ScriptedOCR()
        self.llm = ScriptedLLM()
        self.parser = ReceiptParser(llm=self.llm, ocr_service=self.ocr)
        self.repository = FlakyRepository(ReceiptRepository(self.user.id, self.database_url)) if persist else None
        self.processor = Processor(
            ocr_service=self.ocr,
            parser=self.parser,
            validator=ValidationService(),
            repository=self.repository,
        )
        self._images = 0

    def image(self, name: Optional[str] = None, content: Optional[bytes] = None) -> str:
        """Create an image file; distinct content per call unless `content` is given."""
        self._images += 1
        path = self.tmp_path / (name or f"receipt_{self._images}.jpg")
        path.write_bytes(content if content is not None else f"image-{self._images}".encode())
        return str(path)

    def run(self, image_path: str) -> PipelineResult:
        return self.processor.process(image_path)

    def stages(self, result: PipelineResult) -> List[str]:
        return [entry.stage for entry in result.trace]

    def saved_receipts(self) -> List[OrmReceipt]:
        with get_read_session(self.database_url) as session:
            return session.query(OrmReceipt).order_by(OrmReceipt.created_at).all()

    def saved_runs(self) -> List[OrmProcessingRun]:
        with get_read_session(self.database_url) as session:
            return session.query(OrmProcessingRun).order_by(OrmProcessingRun.created_at).all()

    def saved_items(self) -> List[OrmReceiptItem]:
        with get_read_session(self.database_url) as session:
            return session.query(OrmReceiptItem).order_by(OrmReceiptItem.line_number).all()
