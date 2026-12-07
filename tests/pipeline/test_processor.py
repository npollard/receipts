"""Pipeline scenarios against the real Processor (fakes only for OCR and the LLM).

These replace the scenario files that ran on the old test-only pipeline copy
(harness/, pipeline_tests/, pipeline/test_*). See NOTES.md "Test suite audit".
"""

import pytest

from core.exceptions import DatabaseConnectionError, DataIntegrityError
from pipeline.processor import PipelineStatus
from tests.harness.pipeline_harness import PipelineHarness, receipt_json

OCR_TEXT = "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"


@pytest.fixture
def harness(tmp_path):
    return PipelineHarness(tmp_path)


# -- happy path ----------------------------------------------------------------

def test_happy_path_saves_receipt_and_items(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert result.persisted is True
    assert result.receipt_id is not None
    assert harness.stages(result) == ["DEDUP", "OCR", "PARSE", "VALIDATE", "PERSIST"]
    [row] = harness.saved_receipts()
    assert row.status == "success"
    assert str(row.id) == result.receipt_id
    assert str(row.user_id) == str(harness.user.id)
    assert row.merchant_name == "CORNER GROCERY"
    assert row.input_tokens == 100 and row.output_tokens == 20
    assert [i.description for i in harness.saved_items()] == ["Item 1", "Item 2"]


def test_result_carries_ocr_and_token_details(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, method="vision", quality=0.42)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.ocr_method == "vision"
    assert result.ocr_quality == 0.42
    assert result.token_usage.get_total_tokens() == 120
    assert result.receipt_data["total"] == 5.99


def test_without_repository_nothing_is_saved_or_deduplicated(tmp_path):
    harness = PipelineHarness(tmp_path, persist=False)
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT).then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(5.99, 3.49, 2.50))

    first = harness.run(image)
    second = harness.run(image)

    assert first.status == second.status == PipelineStatus.SUCCESS
    assert first.receipt_id is None and first.persisted is False
    assert "DEDUP" not in harness.stages(first)
    assert harness.saved_receipts() == []


# -- OCR ------------------------------------------------------------------------

def test_missing_image_fails_without_calling_ocr(harness):
    result = harness.run(str(harness.tmp_path / "does-not-exist.jpg"))

    assert result.status == PipelineStatus.FAILURE
    assert "Image not found" in result.error
    assert harness.ocr.calls == []


def test_ocr_retries_until_it_succeeds(harness):
    image = harness.image()
    harness.ocr.then_raise(RuntimeError("camera glitch")).then_text("   ").then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    ocr = [e for e in result.trace if e.stage == "OCR"]
    assert [(e.attempt, e.success) for e in ocr] == [(1, False), (2, False), (3, True)]


def test_ocr_gives_up_after_three_attempts_and_never_calls_the_llm(harness):
    image = harness.image()
    harness.ocr.default = RuntimeError("unreadable")

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert "OCR failed after 3 attempts: unreadable" == result.error
    assert len(harness.ocr.calls) == 3
    assert harness.llm.prompts == []
    assert harness.saved_receipts() == []


def test_unreadable_image_is_not_retried(harness):
    from core.exceptions import ImageProcessingError

    image = harness.image()
    harness.ocr.default = ImageProcessingError("Invalid or corrupted image file")

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert len(harness.ocr.calls) == 1


# -- duplicates -------------------------------------------------------------------

def test_same_image_twice_is_a_duplicate_before_any_paid_call(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    first = harness.run(image)

    second = harness.run(image)

    assert second.status == PipelineStatus.DUPLICATED
    assert second.was_duplicate is True
    assert second.receipt_id == first.receipt_id
    assert harness.stages(second) == ["DEDUP"]
    assert len(harness.ocr.calls) == 1 and len(harness.llm.prompts) == 1
    assert len(harness.saved_receipts()) == 1


def test_same_receipt_content_from_another_photo_is_a_duplicate(harness):
    harness.ocr.then_text(OCR_TEXT).then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(5.99, 3.49, 2.50))
    first = harness.run(harness.image())

    second = harness.run(harness.image())

    assert second.status == PipelineStatus.DUPLICATED
    assert second.receipt_id == first.receipt_id
    assert len(harness.saved_receipts()) == 1


def test_different_receipts_are_saved_separately(harness):
    harness.ocr.then_text(OCR_TEXT).then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(7.00, 4.00, 3.00))

    results = [harness.run(harness.image()), harness.run(harness.image())]

    assert [r.status for r in results] == [PipelineStatus.SUCCESS, PipelineStatus.SUCCESS]
    assert len({r.receipt_id for r in results}) == 2
    assert len(harness.saved_receipts()) == 2


# -- parsing, retries, validation ------------------------------------------------

def test_total_mismatch_is_self_corrected_and_retry_is_recorded(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(6.49, 3.49, 2.50)).then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert result.retries == ["LLM_SELF_CORRECTION"]
    assert result.token_usage.input_tokens == 200
    [row] = harness.saved_receipts()
    assert row.retry_count == 1
    assert row.input_tokens == 200


def test_unresolved_mismatch_is_kept_as_partial(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    for _ in range(3):
        harness.llm.then_json(receipt_json(8.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.PARTIAL
    assert result.receipt is None
    assert "does not match sum of items" in result.error
    [row] = harness.saved_receipts()
    assert row.status == "partial"
    assert row.retry_count == 2
    assert "does not match" in row.processing_error
    assert harness.saved_items() == []


def test_low_quality_ocr_retries_with_vision_text(harness):
    image = harness.image()
    harness.ocr.then_text("M1LK 3.4? T0TAL", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_text("{}").then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert result.retries == ["OCR_FALLBACK"]
    assert harness.ocr.vision_calls == [image]


@pytest.mark.parametrize("reply", [receipt_json(None), "not json at all"])
def test_nothing_usable_is_a_failure_and_not_saved(harness, reply):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    for _ in range(3):
        if isinstance(reply, dict):
            harness.llm.then_json(reply)
        else:
            harness.llm.then_text(reply)

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert "PERSIST" not in harness.stages(result)
    assert harness.saved_receipts() == []


def test_llm_outage_is_a_failure_not_a_crash(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    for _ in range(3):
        harness.llm.then_raise(RuntimeError("API down"))

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert "API down" in result.error
    assert harness.saved_receipts() == []


# -- persistence ------------------------------------------------------------------

def test_transient_save_errors_are_retried(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    harness.repository.fail_next_saves(DatabaseConnectionError("locked"), DatabaseConnectionError("locked"))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert harness.repository.save_attempts == 3
    assert len(harness.saved_receipts()) == 1


def test_persistent_save_errors_fail_after_three_attempts(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    harness.repository.fail_next_saves(*[DatabaseConnectionError("disk full")] * 3)

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert result.error.startswith("Saving failed after 3 attempt(s)")
    assert result.receipt is not None  # the parsed data is still reported
    assert harness.repository.save_attempts == 3


def test_integrity_errors_are_not_retried(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    harness.repository.fail_next_saves(DataIntegrityError("constraint"))

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert harness.repository.save_attempts == 1


# -- termination -------------------------------------------------------------------

def test_worst_case_is_bounded(harness):
    """Everything fails: at most 3 OCR calls; nothing else runs."""
    image = harness.image()
    harness.ocr.default = RuntimeError("nope")

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert len(result.trace) == 4  # DEDUP + 3 OCR


def test_llm_calls_are_bounded_per_image(harness):
    """1 parse + at most 2 validation-driven retries."""
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    for _ in range(5):
        harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))

    harness.run(image)

    assert len(harness.llm.prompts) == 3
