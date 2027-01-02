"""Pipeline scenarios against the real Processor (fakes only for OCR and the LLM).

These replace the scenario files that ran on the old test-only pipeline copy
(harness/, pipeline_tests/, pipeline/test_*). See NOTES.md "Test suite audit".
"""

from decimal import Decimal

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
    harness.ocr.then_text(OCR_TEXT).then_text("STORE\nTEA 4.00\nJAM 3.00\nTOTAL 7.00")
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


def test_parser_reocr_is_reported_and_its_text_stored(harness):
    """OCR_FALLBACK calls Vision from inside the parser; the result must say so."""
    image = harness.image()
    harness.ocr.then_text("M1LK 3.4? T0TAL", method="easyocr", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_text("{}").then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.ocr_attempted_methods == ["easyocr", "vision"]
    assert result.ocr_method == "vision"
    assert result.ocr_text == OCR_TEXT
    [row] = harness.saved_receipts()
    assert row.raw_ocr_text == OCR_TEXT


def test_failed_parser_reocr_is_still_reported(harness):
    """Vision was called (and paid for) even when its text doesn't parse."""
    image = harness.image()
    harness.ocr.then_text("M1LK 3.4? T0TAL", method="easyocr", quality=0.1)
    harness.ocr.vision_text = ""
    harness.llm.then_text("{}")

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert harness.ocr.vision_calls == [image]
    assert result.ocr_attempted_methods == ["easyocr", "vision"]
    assert result.ocr_method == "easyocr"  # the only text we have is still EasyOCR's
    assert result.ocr_text == "M1LK 3.4? T0TAL"


def test_no_reocr_leaves_ocr_report_alone(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, method="easyocr", quality=0.9)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.ocr_attempted_methods == ["easyocr"]
    assert result.ocr_method == "easyocr"


def test_worse_later_attempt_does_not_replace_a_better_one(harness):
    """Small mismatch first; self-correction and Vision re-OCR both come back worse."""
    image = harness.image()
    harness.ocr.then_text("M1LK 3.49 BREAD 2.50 T0TAL 6.49", method="easyocr", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(6.49, 3.49, 2.50))   # off by 0.50
    harness.llm.then_json(receipt_json(30.00, 3.49))        # self-correction: off by 26.51
    harness.llm.then_json(receipt_json(50.00, 1.00))        # after OCR_FALLBACK: off by 49

    result = harness.run(image)

    assert result.retries == ["LLM_SELF_CORRECTION", "OCR_FALLBACK"]
    assert result.status == PipelineStatus.PARTIAL
    assert result.raw_data["total"] == 6.49
    assert "does not match sum of items" in result.error
    # The kept attempt came from EasyOCR text, so that's what is reported and stored
    assert result.ocr_attempted_methods == ["easyocr", "vision"]
    assert result.ocr_method == "easyocr"
    assert result.ocr_text == "M1LK 3.49 BREAD 2.50 T0TAL 6.49"
    [row] = harness.saved_receipts()
    assert float(row.total_amount) == 6.49
    assert row.raw_ocr_text == "M1LK 3.49 BREAD 2.50 T0TAL 6.49"


def test_better_vision_attempt_is_kept_with_its_ocr_text(harness):
    image = harness.image()
    harness.ocr.then_text("M1LK 3.49 BREAD 2.50 T0TAL 30", method="easyocr", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))  # off by 24.01 (large)
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))  # focused-context retry: worse
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.00))   # after OCR_FALLBACK: printed total, off by 0.50

    result = harness.run(image)

    assert result.retries == ["RAG_FOCUSED_CONTEXT", "OCR_FALLBACK"]
    assert result.status == PipelineStatus.PARTIAL
    assert result.raw_data["total"] == 5.99
    assert result.ocr_method == "vision"
    assert result.ocr_text == OCR_TEXT


def test_vision_tokens_from_ocr_stage_are_counted(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, method="vision", quality=0.8, vision_tokens=(25_000, 300))
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))   # LLM usage: 100 in / 20 out

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert (result.vision_input_tokens, result.vision_output_tokens) == (25_000, 300)
    assert (result.token_usage.input_tokens, result.token_usage.output_tokens) == (25_100, 320)
    [row] = harness.saved_receipts()
    assert (row.input_tokens, row.output_tokens) == (25_100, 320)
    assert float(row.estimated_cost) == pytest.approx(result.token_usage.get_estimated_cost(), abs=1e-6)


def test_vision_tokens_from_parser_reocr_are_counted(harness):
    image = harness.image()
    harness.ocr.then_text("M1LK 3.4? T0TAL", method="easyocr", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.ocr.vision_usage = (25_000, 300)
    harness.llm.then_text("{}").then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.status == PipelineStatus.SUCCESS
    assert (result.vision_input_tokens, result.vision_output_tokens) == (25_000, 300)
    assert (result.token_usage.input_tokens, result.token_usage.output_tokens) == (25_200, 340)


def test_no_vision_means_no_vision_tokens(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert (result.vision_input_tokens, result.vision_output_tokens) == (0, 0)
    assert (result.token_usage.input_tokens, result.token_usage.output_tokens) == (100, 20)


def test_good_ocr_with_invalid_parse_does_not_call_vision(harness):
    """Vision costs ~10x a parse; with good OCR text, text-only retries are all we try."""
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))   # off by 24.01: large
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))   # focused-context retry: still wrong

    result = harness.run(image)

    assert harness.ocr.vision_calls == []
    assert result.retries == ["RAG_FOCUSED_CONTEXT"]
    assert "OCR_FALLBACK" not in result.retries
    assert len(harness.llm.prompts) == 2
    assert result.status == PipelineStatus.PARTIAL
    assert result.ocr_attempted_methods == ["easyocr"]


def test_quality_exactly_at_the_threshold_does_not_call_vision(harness):
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.25)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))

    result = harness.run(image)

    assert harness.ocr.vision_calls == []
    assert "OCR_FALLBACK" not in result.retries


def test_low_quality_ocr_with_invalid_parse_still_calls_vision(harness):
    image = harness.image()
    harness.ocr.then_text("M1LK 3.49 BREAD 2.50 T0TAL 30", quality=0.1)
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))   # large
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))   # focused-context retry
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))    # after Vision: valid

    result = harness.run(image)

    assert harness.ocr.vision_calls == [image]
    assert result.retries == ["RAG_FOCUSED_CONTEXT", "OCR_FALLBACK"]
    assert result.status == PipelineStatus.SUCCESS


def test_parser_uses_the_quality_the_ocr_stage_measured(harness):
    """The processor passes the OCR stage's quality in; the parser doesn't re-score the text."""
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9)
    harness.ocr.score_ocr_quality = lambda text: 0.0   # a re-score would say "low"
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_text("{}")                         # empty extraction

    result = harness.run(image)

    assert harness.ocr.vision_calls == []
    assert result.retries == []


@pytest.mark.parametrize("score, vision_called", [(0.9, False), (0.1, True)])
def test_ocr_without_observability_is_scored_by_the_processor(harness, score, vision_called):
    image = harness.image()
    harness.ocr.extract_text_with_observability = (
        lambda path, use_vision_fallback=False: (harness.ocr.vision_text, None) if use_vision_fallback
        else ("M1LK 3.49 BREAD 2.50 T0TAL 30", None))
    harness.ocr.score_ocr_quality = lambda text: score
    harness.ocr.vision_text = OCR_TEXT
    harness.llm.then_json(receipt_json(30.00, 3.49, 2.50))
    harness.llm.then_json(receipt_json(40.00, 3.49, 2.50))
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(image)

    assert result.ocr_quality == score
    assert ("OCR_FALLBACK" in result.retries) is vision_called


def test_empty_reply_with_zero_total_is_a_failure_and_not_saved(harness):
    """{"items": [], "total": 0} used to be saved as PARTIAL while saying nothing was extracted."""
    image = harness.image()
    harness.ocr.then_text(OCR_TEXT, quality=0.9)
    harness.llm.then_json({"date": None, "total": 0, "items": []})

    result = harness.run(image)

    assert result.status == PipelineStatus.FAILURE
    assert "No receipt data extracted" in result.error
    assert harness.saved_receipts() == []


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


# -- grounded totals --------------------------------------------------------------------------

GROUNDED_TEXT = "STORE\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"


def test_self_correction_that_changes_the_total_to_the_items_sum_is_rejected(harness):
    harness.ocr.then_text(GROUNDED_TEXT)
    # (off by 5 cents: the items-sum check lets a difference of one cent through)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.45))   # printed total; a price misread
    harness.llm.then_json(receipt_json(5.94, 3.49, 2.45))   # "fixed" by changing the total

    result = harness.run(harness.image())

    assert result.retries == ["LLM_SELF_CORRECTION"]
    assert result.status == PipelineStatus.PARTIAL
    assert result.raw_data["total"] == 5.99                  # the first parse is the best attempt
    assert result.total_grounded is True


def test_the_self_correction_prompt_says_the_printed_total_is_ground_truth(harness):
    harness.ocr.then_text(GROUNDED_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.45)).then_json(receipt_json(5.94, 3.49, 2.45))

    harness.run(harness.image())

    prompt = harness.llm.prompts[1]
    assert "TOTAL printed on the receipt is the ground truth" in prompt
    assert "keep it exactly as printed" in prompt
    assert "fix item prices, missing items, savings or deposits instead" in prompt
    assert "Never change the total, and never drop a printed item line" in prompt
    assert "Fix output so that TOTAL matches sum of items" not in prompt


def test_a_grounded_first_parse_that_validates_is_an_unchanged_success(harness):
    harness.ocr.then_text(GROUNDED_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    result = harness.run(harness.image())

    assert result.status == PipelineStatus.SUCCESS and result.retries == []
    assert result.receipt.total == Decimal("5.99") and result.total_grounded is True
    assert len(harness.llm.prompts) == 1


def test_an_unprinted_first_total_is_retried_and_a_grounded_correction_wins(harness):
    harness.ocr.then_text(GROUNDED_TEXT)
    harness.llm.then_json(receipt_json(5.90, 3.40, 2.50))   # validates, but 5.90 isn't printed
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))   # self-correction: printed total

    result = harness.run(harness.image())

    assert result.retries == ["LLM_SELF_CORRECTION"]
    assert result.status == PipelineStatus.SUCCESS and result.total_grounded is True
