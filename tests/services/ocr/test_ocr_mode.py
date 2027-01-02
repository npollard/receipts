"""OCR modes: auto (unchanged), easyocr (never Vision), vision (never EasyOCR).

Engines are stubbed per instance, as in test_ocr_routing; routing and scoring are real.
"""

import pytest

from core.exceptions import OCRError, TextExtractionError
from domain.parsing.receipt_parser import ReceiptParser
from domain.validation.validation_service import ValidationService
from pipeline.processor import Processor
from services.ocr_service import OCRService
from tests.harness.pipeline_harness import ScriptedLLM, receipt_json
from tests.services.ocr.test_ocr_routing import GOOD_TEXT, Engines, make

LOW_QUALITY = "#@!"


def no_reader(service):
    def fail():
        raise AssertionError("the EasyOCR reader must not be created")
    service._get_reader = fail
    return service


def test_auto_is_the_default_and_unchanged():
    engines = Engines(easyocr=LOW_QUALITY, vision=GOOD_TEXT)
    service = make(engines)

    text, obs = service.extract_text_with_observability("r.jpg")

    assert service.ocr_mode == "auto"
    assert engines.calls == ["easyocr", "vision"] and obs.method == "vision"


def test_vision_mode_never_runs_easyocr():
    engines = Engines(easyocr=GOOD_TEXT, vision=GOOD_TEXT)
    service = no_reader(make(engines, ocr_mode="vision"))

    text, obs = service.extract_text_with_observability("r.jpg")

    assert text == GOOD_TEXT and engines.calls == ["vision"]
    assert obs.method == "vision" and obs.attempted_methods == ["vision"]
    assert obs.quality_score >= 0.25       # scored like any OCR result


def test_vision_mode_does_not_touch_the_easyocr_engine_even_unstubbed(monkeypatch):
    service = no_reader(OCRService(ocr_mode="vision"))
    service._extract_vision_text = lambda path: GOOD_TEXT
    monkeypatch.setattr("services.ocr_service.easyocr.Reader",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Reader constructed")))

    text, obs = service.extract_text_with_observability("r.jpg")

    assert obs.attempted_methods == ["vision"]


def test_easyocr_mode_never_calls_vision_at_low_quality():
    engines = Engines(easyocr=LOW_QUALITY, vision=GOOD_TEXT)

    text, obs = make(engines, ocr_mode="easyocr").extract_text_with_observability("r.jpg")

    assert text == LOW_QUALITY and engines.calls == ["easyocr"]
    assert obs.method == "easyocr" and obs.attempted_methods == ["easyocr"]
    assert obs.quality_score < 0.25


def test_easyocr_mode_never_calls_vision_on_an_error():
    engines = Engines(easyocr_error=RuntimeError("model crashed"), vision=GOOD_TEXT)

    with pytest.raises(TextExtractionError, match="no Vision"):
        make(engines, ocr_mode="easyocr").extract_text_with_observability("r.jpg")
    assert engines.calls == ["easyocr"]


def test_easyocr_mode_refuses_a_direct_vision_request():
    engines = Engines(easyocr=GOOD_TEXT, vision=GOOD_TEXT)

    with pytest.raises(OCRError, match="ocr_mode is 'easyocr'"):
        make(engines, ocr_mode="easyocr").extract_text_with_observability("r.jpg", use_vision_fallback=True)
    assert engines.calls == []


def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="ocr_mode"):
        OCRService(ocr_mode="tesseract")


def test_build_processor_passes_the_mode_and_easyocr_turns_off_the_parser_reocr():
    from services.batch_service import build_processor

    auto, easy, vision = (build_processor(ocr_mode=mode) for mode in ("auto", "easyocr", "vision"))

    assert build_processor().ocr_service.ocr_mode == "auto"
    assert [p.ocr_service.ocr_mode for p in (auto, easy, vision)] == ["auto", "easyocr", "vision"]
    assert auto.parser.ocr_service is auto.ocr_service
    assert easy.parser.ocr_service is None
    assert vision.parser.ocr_service is vision.ocr_service


def test_easyocr_mode_end_to_end_never_uses_vision_even_when_retries_would(tmp_path):
    image = tmp_path / "r.jpg"
    image.write_bytes(b"invented image")
    engines = Engines(easyocr=LOW_QUALITY, vision=GOOD_TEXT)   # low quality: auto would use Vision
    service = make(engines, ocr_mode="easyocr")
    llm = ScriptedLLM()
    for _ in range(3):   # a large mismatch every time, so every retry strategy is eligible
        llm.then_json(receipt_json(99.99, 3.49, 2.50))
    processor = Processor(ocr_service=service, parser=ReceiptParser(llm=llm, ocr_service=None),
                          validator=ValidationService())

    result = processor.process(str(image))

    assert engines.calls == ["easyocr"]
    assert result.ocr_method == "easyocr" and result.ocr_quality < 0.25
    assert result.ocr_attempted_methods == ["easyocr"] and "OCR_FALLBACK" not in result.retries
    assert result.vision_input_tokens == 0
