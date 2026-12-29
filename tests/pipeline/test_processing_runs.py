"""Every image that reaches OCR is recorded in processing_runs with what it cost, whatever the outcome.

Saved usage answers "what has running this app cost", so failed parses and Vision calls count.
"""

import pytest
from sqlalchemy.exc import OperationalError

from core.exceptions import ImageProcessingError
from pipeline.processor import PipelineStatus
from tests.harness.pipeline_harness import PipelineHarness, receipt_json
from tracking import TokenUsage

OCR_TEXT = "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"


@pytest.fixture
def harness(tmp_path):
    return PipelineHarness(tmp_path)


def cost(input_tokens, output_tokens):
    usage = TokenUsage()
    usage.add_usage(input_tokens, output_tokens)
    return usage.get_estimated_cost()


def test_failure_is_recorded_with_its_tokens(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9)
    harness.llm.then_text("{}")   # empty extraction from good OCR: no retry

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert harness.saved_receipts() == []
    [run] = harness.saved_runs()
    assert run.outcome == "failure"
    assert (run.parse_input_tokens, run.parse_output_tokens) == (100, 20)
    assert (run.vision_input_tokens, run.vision_output_tokens) == (0, 0)
    assert float(run.estimated_cost) == pytest.approx(cost(100, 20), abs=1e-6)
    assert "No receipt data extracted" in run.error
    assert run.receipt_id is None
    assert run.user_id == str(harness.user.id)
    assert run.image_hash and len(run.image_hash) == 64


def test_success_is_recorded_with_its_receipt(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    [receipt] = harness.saved_receipts()
    [run] = harness.saved_runs()
    assert result.status == PipelineStatus.SUCCESS
    assert run.outcome == "success" and run.error is None
    assert run.receipt_id == receipt.id == result.receipt_id


def test_partial_is_recorded_with_its_receipt(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(6.49, 3.49, 2.50)).then_json(receipt_json(6.49, 3.49, 2.50))

    result = harness.run(image)

    [receipt] = harness.saved_receipts()
    [run] = harness.saved_runs()
    assert result.status == PipelineStatus.PARTIAL
    assert run.outcome == "partial"
    assert run.receipt_id == receipt.id
    assert (run.parse_input_tokens, run.parse_output_tokens) == (200, 40)   # parse + self-correction


def test_duplicate_caught_before_ocr_is_not_recorded(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    harness.run(image)

    again = harness.run(image)

    assert again.status == PipelineStatus.DUPLICATED
    assert len(harness.saved_runs()) == 1


def test_vision_tokens_land_in_the_vision_columns(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, method="vision", quality=0.8, vision_tokens=(25_000, 300))
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    harness.run(image)

    [run] = harness.saved_runs()
    assert (run.parse_input_tokens, run.parse_output_tokens) == (100, 20)
    assert (run.vision_input_tokens, run.vision_output_tokens) == (25_000, 300)
    assert float(run.estimated_cost) == pytest.approx(cost(25_100, 320), abs=1e-6)


def test_failed_run_record_does_not_change_the_outcome(harness, caplog):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    harness.repository.fail_next_run_records(OperationalError("INSERT", {}, Exception("database is locked")))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert len(harness.saved_receipts()) == 1
    assert harness.saved_runs() == []
    assert "processing run" in caplog.text.lower()


def test_unreadable_image_is_recorded_as_a_failure(harness):
    image = harness.image()
    harness.ocr.then_raise(ImageProcessingError("corrupt image"))

    harness.run(image)

    [run] = harness.saved_runs()
    assert run.outcome == "failure"
    assert (run.parse_input_tokens, run.vision_input_tokens) == (0, 0)


def test_usage_totals_include_failures(harness):
    failed, saved = harness.image(), harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9).then_text(OCR_TEXT, method="vision", vision_tokens=(25_000, 300))
    harness.llm.then_text("{}").then_json(receipt_json(5.99, 3.49, 2.50))
    harness.run(failed)
    harness.run(saved)

    totals = harness.repository.get_usage_totals()

    assert totals["runs"] == 2
    assert totals["by_outcome"] == {"failure": 1, "success": 1}
    assert (totals["parse_input_tokens"], totals["parse_output_tokens"]) == (200, 40)
    assert (totals["vision_input_tokens"], totals["vision_output_tokens"]) == (25_000, 300)
    assert (totals["input_tokens"], totals["output_tokens"]) == (25_200, 340)
    assert totals["total_tokens"] == 25_540
    assert float(totals["estimated_cost"]) == pytest.approx(cost(100, 20) + cost(25_100, 320), abs=1e-6)


def test_without_a_repository_nothing_is_recorded(tmp_path):
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_text("{}")

    result = harness.run(harness.image())

    assert result.status == PipelineStatus.FAILURE
    assert harness.saved_runs() == []


def test_ocr_text_from_vision_is_not_sent_to_vision_again(harness):
    """OCRService already fell back to Vision; low-quality Vision text must not trigger OCR_FALLBACK."""
    image = harness.image()
    harness.ocr.then_text("M1LK 3.4? T0TAL", method="vision", quality=0.1, vision_tokens=(25_000, 300))
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))   # large mismatch
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))   # focused-context retry

    result = harness.run(image)

    assert harness.ocr.vision_calls == []              # no second Vision call from the parser
    assert "OCR_FALLBACK" not in result.retries
    assert result.ocr_attempted_methods == ["vision"]   # the OCR stage's one Vision call
    assert result.vision_input_tokens == 25_000
