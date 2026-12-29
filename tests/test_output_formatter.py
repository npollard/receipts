"""The per-receipt printout shows Vision tokens separately (they're included in the totals)."""

from utils.output_formatter import format_receipt_result


def result(**token_usage):
    return {"image_path": "r.jpg", "status": "SUCCESS", "success": True, "parsed_receipt": {},
            "retries": [], "validation_error": None, "token_usage": token_usage}


def test_vision_tokens_are_shown_when_vision_ran():
    text = format_receipt_result(result(input_tokens=25_100, output_tokens=320, total_tokens=25_420,
                                        vision_input_tokens=25_000, vision_output_tokens=300))

    assert "- Total: 25420" in text
    assert "- Vision (included above): 25000 input / 300 output" in text


def test_no_vision_line_without_vision():
    text = format_receipt_result(result(input_tokens=100, output_tokens=20, total_tokens=120,
                                        vision_input_tokens=0, vision_output_tokens=0))

    assert "Vision" not in text
