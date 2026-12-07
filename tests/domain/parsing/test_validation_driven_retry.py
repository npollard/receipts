"""End-to-end tests of ReceiptParser's validation-driven retries.

Only the LLM is faked (scripted JSON replies); response parsing, Pydantic validation,
error classification and the retry strategies are the real code.
"""

import json
from decimal import Decimal
from types import SimpleNamespace

from domain.models.receipt import Receipt
from domain.parsing.receipt_parser import ReceiptParser

OCR_TEXT = "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"


class ScriptedLLM:
    """Returns the scripted replies in order and records every prompt."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(content=content, usage_metadata={"input_tokens": 100, "output_tokens": 20})


def _receipt(total, *prices):
    return {
        "date": "2026-01-15",
        "total": total,
        "items": [{"description": f"Item {i}", "price": p} for i, p in enumerate(prices, start=1)],
    }


def test_parse_text_reports_the_real_validation_message_and_keeps_raw_data():
    parser = ReceiptParser(llm=ScriptedLLM(_receipt(6.49, 3.49, 2.50)))

    result = parser.parse_text(OCR_TEXT)

    assert result.valid is False
    assert result.parsed is None
    assert "does not match sum of items" in result.error
    assert result.raw_data["total"] == 6.49


def test_parse_text_success_returns_receipt_model():
    parser = ReceiptParser(llm=ScriptedLLM(_receipt(5.99, 3.49, 2.50)))

    result = parser.parse_text(OCR_TEXT)

    assert result.valid is True
    assert isinstance(result.parsed, Receipt)
    assert result.parsed.total == Decimal("5.99")
    assert result.raw_data["total"] == 5.99


def test_small_total_mismatch_triggers_llm_self_correction():
    llm = ScriptedLLM(_receipt(6.49, 3.49, 2.50), _receipt(5.99, 3.49, 2.50))
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is True
    assert isinstance(result.parsed, Receipt)
    assert result.retries == ["LLM_SELF_CORRECTION"]
    assert parser.get_current_retries() == ["LLM_SELF_CORRECTION"]
    assert "does not match sum of items" in llm.prompts[1]
    assert result.token_usage.input_tokens == 200
    assert result.token_usage.output_tokens == 40


def test_large_total_mismatch_goes_to_focused_context_retry():
    llm = ScriptedLLM(_receipt(50.00, 3.49, 2.50), _receipt(5.99, 3.49, 2.50))
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is True
    assert isinstance(result.parsed, Receipt)
    assert result.retries == ["RAG_FOCUSED_CONTEXT"]


def test_medium_mismatch_tries_self_correction_then_focused_context():
    # 8.99 vs 5.99 is a medium mismatch: both text-only strategies apply
    llm = ScriptedLLM(_receipt(8.99, 3.49, 2.50), _receipt(8.99, 3.49, 2.50), _receipt(5.99, 3.49, 2.50))
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is True
    assert result.retries == ["LLM_SELF_CORRECTION", "RAG_FOCUSED_CONTEXT"]
    assert result.token_usage.input_tokens == 300


def test_small_mismatch_only_gets_self_correction():
    llm = ScriptedLLM(_receipt(6.49, 3.49, 2.50), _receipt(6.49, 3.49, 2.50))
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is False
    assert result.retries == ["LLM_SELF_CORRECTION"]
    assert len(llm.prompts) == 2


def test_exhausted_retries_return_best_attempt_as_raw_data_only():
    llm = ScriptedLLM(_receipt(8.99, 3.49, 2.50), _receipt(8.99, 3.49, 2.50), _receipt(8.99, 3.49, 2.50))
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is False
    assert result.parsed is None
    assert result.raw_data["total"] == 8.99
    assert "does not match sum of items" in result.error
    assert result.retries == ["LLM_SELF_CORRECTION", "RAG_FOCUSED_CONTEXT"]


def test_unparseable_reply_never_raises():
    parser = ReceiptParser(llm=ScriptedLLM("not json", "still not json", "nope"))

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is False
    assert result.parsed is None


def test_llm_exception_never_raises():
    parser = ReceiptParser(llm=ScriptedLLM(RuntimeError("API down"), RuntimeError("API down"), RuntimeError("API down")))

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is False
    assert "API down" in result.error


class _LowQualityOCR:
    def __init__(self, vision_text):
        self.vision_text = vision_text
        self.vision_calls = 0

    def score_ocr_quality(self, text):
        return 0.1

    def extract_text(self, image_path, use_vision_fallback=False):
        self.vision_calls += 1
        return self.vision_text


def test_empty_extraction_is_not_valid():
    parser = ReceiptParser(llm=ScriptedLLM({"date": None, "total": None, "items": []}))

    result = parser.parse_text(OCR_TEXT)

    assert result.valid is False
    assert result.parsed is None
    assert result.error.startswith("No receipt data extracted")


def test_empty_extraction_from_low_quality_ocr_goes_straight_to_vision():
    ocr = _LowQualityOCR(vision_text=OCR_TEXT)
    llm = ScriptedLLM({"date": None, "total": None, "items": []}, _receipt(5.99, 3.49, 2.50))
    parser = ReceiptParser(llm=llm, ocr_service=ocr)

    result = parser.parse_with_validation_driven_retry("M1LK ?? T0T", image_path="receipt.jpg")

    assert result.valid is True
    assert result.retries == ["OCR_FALLBACK"]
    assert ocr.vision_calls == 1


def test_empty_extraction_from_good_ocr_is_not_retried():
    llm = ScriptedLLM({"date": None, "total": None, "items": []})
    parser = ReceiptParser(llm=llm)

    result = parser.parse_with_validation_driven_retry(OCR_TEXT)

    assert result.valid is False
    assert result.retries == []
    assert len(llm.prompts) == 1
