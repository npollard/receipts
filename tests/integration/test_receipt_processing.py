from pathlib import Path
from api_response import APIResponse
from domain.models.receipt import Receipt
from pipeline.processor import PipelineStatus, Processor
from domain.parsing.receipt_parser import ReceiptParser


def _build_receipt(date: str, items: list[dict], total: float, input_tokens: int, output_tokens: int) -> dict:
    return {
        "date": date,
        "items": items,
        "total": total,
        "_token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def test_processor_returns_expected_receipt_and_token_usage(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "receipt.png"
    image_path.write_bytes(b"fake-image-bytes")

    expected_ocr = "MILK 4.50\nBREAD 3.00\nTOTAL 7.50"
    expected_receipt = _build_receipt(
        date="2026-03-30",
        items=[
            {"description": "Milk", "price": 4.50},
            {"description": "Bread", "price": 3.00},
        ],
        total=7.50,
        input_tokens=120,
        output_tokens=45,
    )

    def fake_extract_text(self, path: str) -> str:
        assert path == str(image_path)
        return expected_ocr

    def fake_parse_text(self, text: str):
        assert text == expected_ocr
        from domain.parsing.receipt_parser import ParsingResult
        result = ParsingResult()
        result.parsed = Receipt(**{k: v for k, v in expected_receipt.items() if k != "_token_usage"})
        result.valid = True
        result.error = None
        result.token_usage.add_usage(
            expected_receipt["_token_usage"]["input_tokens"],
            expected_receipt["_token_usage"]["output_tokens"],
        )
        return result

    def fake_extract_text_with_obs(self, path: str):
        from services.ocr_service import OCRObservability
        text = fake_extract_text(self, path)
        obs = OCRObservability(
            method="test",
            start_time=0.0,
            end_time=1.0,
            quality_score=0.95,
            text_length=len(text),
            confidence_threshold=0.5,
            attempted_methods=["test"]
        )
        return text, obs

    monkeypatch.setattr("services.ocr_service.OCRService.extract_text_with_observability", fake_extract_text_with_obs)
    monkeypatch.setattr(
        "domain.parsing.receipt_parser.ReceiptParser.parse_text",
        fake_parse_text,
    )

    processor = Processor()
    result = processor.process(str(image_path))

    assert result.status == PipelineStatus.SUCCESS
    assert result.ocr_text == expected_ocr
    assert result.receipt_data == {k: v for k, v in expected_receipt.items() if k != "_token_usage"}
    assert (result.token_usage.input_tokens, result.token_usage.output_tokens) == (120, 45)
    assert result.ocr_method == "test"
