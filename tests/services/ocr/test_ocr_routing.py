"""OCRService routing: EasyOCR first, Vision when quality is low or EasyOCR fails.

The engines are stubbed per instance (`_extract_easyocr_text`, `_extract_vision_text`);
the routing, scoring and observability code is real.
"""

import pytest

from core.exceptions import ImageProcessingError, TextExtractionError
from services.ocr_service import OCRService, image_mime_type

GOOD_TEXT = "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nEGGS 4.29\nSUBTOTAL 10.28\nTAX 0.82\nTOTAL 11.10\nTHANK YOU"


class Engines:
    def __init__(self, easyocr="", vision="", easyocr_error=None, vision_error=None):
        self.easyocr, self.vision = easyocr, vision
        self.easyocr_error, self.vision_error = easyocr_error, vision_error
        self.calls = []

    def install(self, service):
        def easy(path):
            self.calls.append("easyocr")
            if self.easyocr_error:
                raise self.easyocr_error
            return self.easyocr

        def vision(path):
            self.calls.append("vision")
            if self.vision_error:
                raise self.vision_error
            return self.vision

        service._extract_easyocr_text = easy
        service._extract_vision_text = vision
        return service


def make(engines, **kwargs):
    return engines.install(OCRService(**kwargs))


def test_good_easyocr_text_is_used_without_calling_vision():
    engines = Engines(easyocr=GOOD_TEXT, vision="unused")

    text, obs = make(engines).extract_text_with_observability("r.jpg")

    assert text == GOOD_TEXT
    assert engines.calls == ["easyocr"]
    assert obs.method == "easyocr" and obs.attempted_methods == ["easyocr"]
    assert obs.quality_score >= 0.25


def test_low_quality_easyocr_text_falls_back_to_vision():
    engines = Engines(easyocr="#@!", vision=GOOD_TEXT)

    text, obs = make(engines).extract_text_with_observability("r.jpg")

    assert text == GOOD_TEXT
    assert engines.calls == ["easyocr", "vision"]
    assert obs.method == "vision" and obs.attempted_methods == ["easyocr", "vision"]


def test_quality_threshold_controls_the_fallback():
    engines = Engines(easyocr=GOOD_TEXT, vision="vision text")

    text, obs = make(engines, quality_threshold=1.0).extract_text_with_observability("r.jpg")

    assert text == "vision text" and obs.method == "vision"


def test_easyocr_error_gets_one_vision_attempt():
    engines = Engines(easyocr_error=RuntimeError("model crashed"), vision=GOOD_TEXT)

    text, obs = make(engines).extract_text_with_observability("r.jpg")

    assert text == GOOD_TEXT
    assert engines.calls == ["easyocr", "vision"]
    assert obs.method == "vision"


def test_both_engines_failing_raises_text_extraction_error():
    engines = Engines(easyocr_error=RuntimeError("model crashed"), vision_error=RuntimeError("API down"))

    with pytest.raises(TextExtractionError, match="API down"):
        make(engines).extract_text_with_observability("r.jpg")
    assert engines.calls == ["easyocr", "vision"]


def test_unreadable_image_never_reaches_vision():
    engines = Engines(easyocr_error=ImageProcessingError("Invalid or corrupted image file"), vision=GOOD_TEXT)

    with pytest.raises(ImageProcessingError):
        make(engines).extract_text_with_observability("r.jpg")
    assert engines.calls == ["easyocr"]


def test_forced_vision_skips_easyocr():
    engines = Engines(easyocr=GOOD_TEXT, vision="vision text")

    assert make(engines).extract_text("r.jpg", use_vision_fallback=True) == "vision text"
    assert engines.calls == ["vision"]


@pytest.mark.parametrize("path, mime", [
    ("a.jpg", "image/jpeg"), ("a.JPEG", "image/jpeg"), ("a.png", "image/png"),
    ("a.webp", "image/webp"), ("a.gif", "image/gif"), ("noext", "image/jpeg"), ("a.txt", "image/jpeg"),
])
def test_vision_mime_type_follows_the_file_extension(path, mime):
    assert image_mime_type(path) == mime


def test_vision_request_uses_the_files_mime_type(tmp_path):
    png = tmp_path / "receipt.png"
    png.write_bytes(b"\x89PNG fake")
    service = OCRService()
    sent = []

    class LLM:
        def invoke(self, messages):
            sent.append(messages[0].content[1]["image_url"]["url"])
            from types import SimpleNamespace
            return SimpleNamespace(content=" text ")

    service.vision_llm = LLM()

    assert service._extract_vision_text(str(png)) == "text"
    assert sent[0].startswith("data:image/png;base64,")
