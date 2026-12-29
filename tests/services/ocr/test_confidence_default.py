"""EasyOCR boxes are kept from confidence 0.3 by default; OCR_CONFIDENCE_THRESHOLD overrides it.

At 0.7 the filter dropped many item-name boxes while keeping their prices.
"""

import numpy as np

from config.ocr_config import OCRConfig
from services.ocr_service import OCRService


def test_default_confidence_threshold_is_0_3(monkeypatch):
    monkeypatch.delenv("OCR_CONFIDENCE_THRESHOLD", raising=False)

    assert OCRConfig().confidence_threshold == 0.3
    assert OCRConfig.from_environment().confidence_threshold == 0.3
    assert OCRConfig.from_dict({}).confidence_threshold == 0.3


def test_environment_still_overrides_the_default(monkeypatch):
    monkeypatch.setenv("OCR_CONFIDENCE_THRESHOLD", "0.6")

    assert OCRConfig.from_environment().confidence_threshold == 0.6


def test_quality_threshold_for_vision_routing_is_unchanged(monkeypatch):
    monkeypatch.delenv("OCR_QUALITY_THRESHOLD", raising=False)

    assert OCRConfig().quality_threshold == 0.25
    assert OCRConfig.from_environment().quality_threshold == 0.25


def box(x, y, w=80, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class MixedConfidenceReader:
    def readtext(self, image_array, **kwargs):
        return [
            (box(10, 100), "MILK", 0.45),    # item names often come back below 0.7
            (box(300, 100), "3.49", 0.95),
            (box(10, 140), "TOTAL", 0.9),
            (box(300, 140), "3.49", 0.9),
            (box(10, 180), "~", 0.1),        # noise stays out
        ]


def test_mid_confidence_item_names_are_kept_by_default():
    service = OCRService(config=OCRConfig())
    service._get_reader = lambda: MixedConfidenceReader()
    processed = {"image_path": "r.jpg", "image_array": np.zeros((400, 400, 3), dtype=np.uint8)}

    text = service._extract_easyocr_text(processed)

    assert text.split("\n") == ["MILK 3.49", "TOTAL 3.49"]
