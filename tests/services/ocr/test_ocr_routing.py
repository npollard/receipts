"""OCRService routing: EasyOCR first, Vision when quality is low or EasyOCR fails.

The engines are stubbed per instance (`_extract_easyocr_text`, `_extract_vision_text`);
the routing, scoring and observability code is real.
"""

import pytest

from core.exceptions import ImageProcessingError, TextExtractionError
from services.ocr_service import OCRService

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


@pytest.mark.parametrize("name, save", [
    ("receipt.png", lambda image, path: image.save(path, format="PNG")),
    ("receipt.HEIC", lambda image, path: __import__("pillow_heif").from_pillow(image).save(path)),
])
def test_vision_request_sends_the_decoded_image_as_jpeg(tmp_path, name, save):
    import base64, io
    from PIL import Image

    path = tmp_path / name
    save(Image.new("RGB", (40, 24), "white"), str(path))
    service = OCRService()
    sent = []

    class LLM:
        def invoke(self, messages):
            sent.append(messages[0].content[1]["image_url"]["url"])
            from types import SimpleNamespace
            return SimpleNamespace(content=" text ")

    service.vision_llm = LLM()

    assert service._extract_vision_text(str(path)) == "text"
    assert sent[0].startswith("data:image/jpeg;base64,")
    sent_image = Image.open(io.BytesIO(base64.b64decode(sent[0].split(",", 1)[1])))
    assert sent_image.format == "JPEG" and sent_image.size == (40, 24)


def test_vision_with_an_unreadable_file_is_an_image_error_not_an_api_error(tmp_path):
    from core.exceptions import ImageProcessingError

    bad = tmp_path / "receipt.jpg"
    bad.write_bytes(b"not an image")
    service = OCRService()
    service.vision_llm = None   # must not be reached

    with pytest.raises(ImageProcessingError):
        service._extract_vision_text(str(bad))
