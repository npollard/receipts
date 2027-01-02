"""The Vision OCR request (max_tokens, detail, prompt) and truncated replies. No API calls."""

import logging
from types import SimpleNamespace

import pytest
from PIL import Image

from config.ocr_config import OCRConfig
from services.ocr_service import VISION_OCR_PROMPT, OCRService
from tests.harness.pipeline_harness import PipelineHarness, receipt_json

INVENTED = "CORNER GROCERY\nMILK 3.49\nMILK 3.49\nTOTAL 6.98"


class FakeVisionLLM:
    def __init__(self, finish_reason="stop", content=INVENTED):
        self.finish_reason, self.content, self.messages = finish_reason, content, []

    def invoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(content=self.content, response_metadata={"finish_reason": self.finish_reason},
                               usage_metadata={"input_tokens": 900, "output_tokens": 2048})


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "r.png"
    Image.new("RGB", (20, 30), "white").save(path, format="PNG")
    return str(path)


def service_with(llm, **kwargs):
    service = OCRService(ocr_mode="vision", **kwargs)
    service.vision_llm = llm
    return service


def test_vision_client_has_max_tokens_from_config(monkeypatch):
    assert OCRService().vision_llm.max_tokens == 2048
    assert OCRService(config=OCRConfig(vision_max_tokens=512)).vision_llm.max_tokens == 512
    monkeypatch.setenv("OCR_VISION_MAX_TOKENS", "1024")
    assert OCRConfig.from_environment().vision_max_tokens == 1024
    assert OCRConfig.from_dict({}).vision_max_tokens == 2048
    assert OCRConfig().override(vision_max_tokens=300).vision_max_tokens == 300


def test_request_uses_detail_high_and_the_line_by_line_prompt(image):
    llm = FakeVisionLLM()

    service_with(llm).extract_text_with_observability(image)

    content = llm.messages[0][0].content
    assert content[0]["text"] == VISION_OCR_PROMPT
    assert content[1]["image_url"]["detail"] == "high"
    for phrase in ("line by line", "one output line per printed line", "top to bottom",
                   "name, quantity and price on the same line",
                   "as many times as it is printed and no more", "no markdown, no commentary"):
        assert phrase in VISION_OCR_PROMPT, phrase
    assert "layout" not in VISION_OCR_PROMPT


def test_a_length_reply_is_kept_flagged_and_logged(image, caplog):
    service = service_with(FakeVisionLLM(finish_reason="length"))

    with caplog.at_level(logging.WARNING):
        text, obs = service.extract_text_with_observability(image)

    assert text == INVENTED
    assert obs.vision_truncated is True and obs.to_dict()["vision_truncated"] is True
    assert any("stopped at max_tokens (2048)" in r.getMessage() for r in caplog.records)
    assert all("MILK" not in r.getMessage() for r in caplog.records)


def test_a_normal_reply_is_not_flagged_and_the_flag_resets(image):
    llm = FakeVisionLLM(finish_reason="length")
    service = service_with(llm)
    service.extract_text_with_observability(image)

    llm.finish_reason = "stop"
    text, obs = service.extract_text_with_observability(image)

    assert obs.vision_truncated is False


def test_auto_mode_fallback_uses_the_same_call(image):
    llm = FakeVisionLLM(finish_reason="length")
    service = OCRService()
    service.vision_llm = llm
    service._extract_easyocr_text = lambda path: "#@!"      # low quality: falls back to Vision

    text, obs = service.extract_text_with_observability(image)

    assert obs.method == "vision" and obs.vision_truncated is True
    assert llm.messages[0][0].content[1]["image_url"]["detail"] == "high"


def test_truncation_reaches_the_pipeline_result_from_the_ocr_stage(tmp_path):
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.then_text(INVENTED, method="vision", quality=0.8)
    harness.llm.then_json(receipt_json(6.98, 3.49, 3.49))
    original = harness.ocr._obs

    def truncated_obs(*args):
        obs = original(*args)
        obs.vision_truncated = True
        return obs

    harness.ocr._obs = truncated_obs

    result = harness.run(harness.image())

    assert result.vision_truncated is True


def test_truncation_reaches_the_pipeline_result_from_the_parser_reocr(tmp_path):
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.then_text("#@!", quality=0.1)                  # low quality: the parser re-OCRs
    harness.ocr.vision_text, harness.ocr.vision_truncated = INVENTED, True
    harness.llm.then_json(receipt_json(99.0, 3.49)).then_json(receipt_json(99.0, 3.49))
    harness.llm.then_json(receipt_json(6.98, 3.49, 3.49))

    result = harness.run(harness.image())

    assert "OCR_FALLBACK" in result.retries and result.vision_truncated is True


def test_no_truncation_by_default(tmp_path):
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.then_text(INVENTED)
    harness.llm.then_json(receipt_json(6.98, 3.49, 3.49))

    assert harness.run(harness.image()).vision_truncated is False
