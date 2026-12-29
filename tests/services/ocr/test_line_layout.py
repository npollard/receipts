"""EasyOCR boxes are rebuilt into receipt lines, and normalization keeps those lines.

Normalization used to rejoin every word with a single space, so the reconstructed rows
were collapsed into one line before the text reached the LLM.
"""

import numpy as np

from services.ocr_service import OCRService


def box(x, y, w=80, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class RowsReader:
    """Stand-in EasyOCR reader: three receipt rows, returned out of order."""

    def readtext(self, image_array, **kwargs):
        return [
            (box(300, 100), "3.49", 0.95),
            (box(10, 100), "MILK", 0.95),
            (box(10, 140), "BREAD", 0.95),
            (box(300, 141), "2.50", 0.95),
            (box(10, 180), "TOTAL", 0.95),
            (box(300, 181), "5.99", 0.95),
        ]


def test_easyocr_text_keeps_one_line_per_receipt_row():
    service = OCRService()
    service._get_reader = lambda: RowsReader()
    processed = {"image_path": "r.jpg", "image_array": np.zeros((400, 400, 3), dtype=np.uint8)}

    text = service._extract_easyocr_text(processed)

    assert text.split("\n") == ["MILK 3.49", "BREAD 2.50", "TOTAL 5.99"]


def test_normalization_keeps_line_breaks_and_fixes_words():
    service = OCRService()

    text = service._normalize_text("MILK   3.49\n\n  T0TAL 3.49\n")

    assert text == "MILK 3.49\nTOTAL 3.49"
