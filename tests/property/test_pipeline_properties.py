"""Property-based tests of the real Processor (fakes only for OCR and the LLM)."""

import tempfile

import pytest

try:
    from hypothesis import given, settings, strategies as st
except ImportError:
    pytest.skip("Hypothesis not installed", allow_module_level=True)

from pipeline.processor import PipelineStatus
from tests.harness.pipeline_harness import PipelineHarness, receipt_json

money = st.floats(min_value=0, max_value=10_000, allow_nan=False, allow_infinity=False).map(lambda x: round(x, 2))
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | money | st.text(max_size=20),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=12,
)
llm_reply = st.one_of(
    st.text(max_size=200),  # arbitrary text, usually not JSON
    st.dictionaries(st.sampled_from(["date", "total", "items", "merchant"]), json_values, max_size=4),
    st.builds(lambda total, prices: receipt_json(total, *prices), money, st.lists(money, max_size=5)),
)


def _harness(directory):
    return PipelineHarness(directory)


@given(ocr_text=st.text(max_size=500), replies=st.lists(llm_reply, min_size=3, max_size=3), quality=st.floats(0, 1))
@settings(max_examples=60, deadline=None)
def test_any_ocr_text_and_llm_replies_end_in_a_valid_state(ocr_text, replies, quality):
    with tempfile.TemporaryDirectory() as directory:
        harness = _harness(directory)
        image = harness.image()
        harness.ocr.default = (ocr_text, "easyocr", quality)
        harness.ocr.vision_text = ocr_text
        for reply in replies:
            harness.llm.then_json(reply) if isinstance(reply, dict) else harness.llm.then_text(reply)

        result = harness.run(image)

        assert isinstance(result.status, PipelineStatus)
        assert not (result.error or "").startswith("Unexpected pipeline error"), result.error
        assert not (result.error or "").startswith("Saving failed"), result.error
        rows = harness.saved_receipts()
        if result.status in (PipelineStatus.SUCCESS, PipelineStatus.PARTIAL):
            assert len(rows) == 1 and rows[0].status == result.status.value.lower()
        else:
            assert rows == []
        if result.status == PipelineStatus.SUCCESS:
            assert result.receipt is not None and result.receipt.items and result.receipt.total is not None
        assert len(harness.llm.prompts) <= 3


@given(errors=st.lists(st.sampled_from([RuntimeError, ValueError, OSError, TimeoutError]), min_size=3, max_size=3))
@settings(max_examples=20, deadline=None)
def test_ocr_exceptions_always_end_in_failure(errors):
    with tempfile.TemporaryDirectory() as directory:
        harness = _harness(directory)
        image = harness.image()
        for error in errors:
            harness.ocr.then_raise(error("boom"))

        result = harness.run(image)

        assert result.status == PipelineStatus.FAILURE
        assert harness.llm.prompts == []


@given(runs=st.integers(min_value=2, max_value=5), total=money.filter(lambda x: x > 0))
@settings(max_examples=15, deadline=None)
def test_reprocessing_an_image_saves_it_once(runs, total):
    with tempfile.TemporaryDirectory() as directory:
        harness = _harness(directory)
        image = harness.image()
        harness.ocr.default = f"STORE\nITEM {total:.2f}\nTOTAL {total:.2f}"   # the total is printed
        harness.llm.then_json(receipt_json(total, total))

        statuses = [harness.run(image).status for _ in range(runs)]

        assert statuses[0] == PipelineStatus.SUCCESS
        assert set(statuses[1:]) == {PipelineStatus.DUPLICATED}
        assert len(harness.saved_receipts()) == 1
