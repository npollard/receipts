"""Vision OCR reports the tokens its API call used, on every path that calls it."""

from types import SimpleNamespace

from services.ocr_service import OCRService

GOOD_TEXT = "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nEGGS 4.29\nSUBTOTAL 10.28\nTAX 0.82\nTOTAL 11.10\nTHANK YOU"


class FakeVisionLLM:
    def __init__(self, text=GOOD_TEXT, input_tokens=25_000, output_tokens=300):
        self.text, self.usage = text, {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.text, usage_metadata=dict(self.usage))


def service_with(tmp_path, easyocr_text=None, easyocr_error=None):
    service = OCRService()
    service.vision_llm = FakeVisionLLM()

    def easy(path):
        if easyocr_error:
            raise easyocr_error
        return easyocr_text
    service._extract_easyocr_text = easy
    image = tmp_path / "r.png"
    from PIL import Image
    Image.new("RGB", (8, 8), "white").save(image, format="PNG")   # Vision now decodes the file
    return service, str(image)


def test_direct_vision_call_reports_its_tokens(tmp_path):
    service, image = service_with(tmp_path)

    text, obs = service.extract_text_with_observability(image, use_vision_fallback=True)

    assert text == GOOD_TEXT
    assert (obs.vision_input_tokens, obs.vision_output_tokens) == (25_000, 300)


def test_low_quality_fallback_reports_vision_tokens(tmp_path):
    service, image = service_with(tmp_path, easyocr_text="#@!")

    text, obs = service.extract_text_with_observability(image)

    assert obs.method == "vision"
    assert (obs.vision_input_tokens, obs.vision_output_tokens) == (25_000, 300)


def test_easyocr_error_fallback_reports_vision_tokens(tmp_path):
    service, image = service_with(tmp_path, easyocr_error=RuntimeError("boom"))

    _, obs = service.extract_text_with_observability(image)

    assert obs.method == "vision"
    assert obs.vision_input_tokens == 25_000


def test_easyocr_only_reports_no_vision_tokens(tmp_path):
    service, image = service_with(tmp_path, easyocr_text=GOOD_TEXT)

    _, obs = service.extract_text_with_observability(image)

    assert service.vision_llm.calls == 0
    assert (obs.vision_input_tokens, obs.vision_output_tokens) == (0, 0)


def test_vision_tokens_do_not_leak_into_the_next_call(tmp_path):
    service, image = service_with(tmp_path, easyocr_text=GOOD_TEXT)
    service.extract_text_with_observability(image, use_vision_fallback=True)

    _, obs = service.extract_text_with_observability(image)

    assert obs.vision_input_tokens == 0
