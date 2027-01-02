from unittest.mock import Mock, patch

from api_response import APIResponse
from contracts.interfaces import ImageProcessingInterface
from domain.parsing.retry_strategies import ParserRetryStrategies
from tracking import TokenUsage


def _strategies(llm=None, ocr_service=None):
    retries = []
    usage = TokenUsage()
    return ParserRetryStrategies(
        llm=llm or Mock(),
        system_prompt="system",
        token_usage=usage,
        current_retries=retries,
        ocr_service=ocr_service,
    ), retries, usage


def test_classifies_total_mismatch_by_size():
    strategies, _, _ = _strategies()

    assert strategies.classify_validation_error(
        "Total 7.50 does not match sum of items 7.00"
    )["severity"] == "small"
    assert strategies.classify_validation_error(
        "Total 12.00 does not match sum of items 8.00"
    )["severity"] == "medium"
    assert strategies.classify_validation_error(
        "Total 30.00 does not match sum of items 8.00"
    )["severity"] == "large"


def test_classifies_non_total_validation_errors():
    strategies, _, _ = _strategies()

    assert strategies.classify_validation_error("Missing date")["severity"] == "medium"
    assert strategies.classify_validation_error("Invalid price")["severity"] == "small"
    assert strategies.classify_validation_error("Could not parse")["severity"] == "unknown"


def test_llm_self_correction_invokes_model_and_tracks_retry():
    response = Mock(usage_metadata={"input_tokens": 11, "output_tokens": 7})
    llm = Mock()
    llm.invoke.return_value = response
    strategies, retries, usage = _strategies(llm=llm)

    with patch(
        "domain.parsing.retry_strategies.validate_response_content",
        return_value=APIResponse.success({"date": "2026-03-30", "total": 7.5, "items": [{"description": "Milk", "price": 7.5}]}),
    ), patch(
        "domain.parsing.retry_strategies.validate_with_pydantic",
        return_value=APIResponse.success({"date": "2026-03-30", "total": 7.5, "items": [{"description": "Milk", "price": 7.5}]}),
    ):
        result = strategies.llm_self_correction_retry(
            "MILK 7.50\nTOTAL 7.50",   # the corrected total is printed in the text
            {"total": 7.0},
            {"severity": "small", "error_message": "Invalid total"},
        )

    assert result.valid is True
    assert retries == ["LLM_SELF_CORRECTION"]
    assert usage.input_tokens == 11
    assert usage.output_tokens == 7


def test_rag_retry_uses_focused_context_and_tracks_retry():
    response = Mock(usage_metadata={"input_tokens": 5, "output_tokens": 3})
    llm = Mock()
    llm.invoke.return_value = response
    strategies, retries, _ = _strategies(llm=llm)

    with patch(
        "domain.parsing.retry_strategies.validate_response_content",
        return_value=APIResponse.failure("bad json", data={"raw": True}),
    ):
        result = strategies.rag_retry_with_focused_context(
            "HEADER\nAPPLES 3.00\nTOTAL 3.00",
            {"severity": "large", "error_message": "Total mismatch"},
        )

    assert result.valid is False
    assert result.parsed is None
    assert result.raw_data == {"raw": True}
    assert result.error == "RAG retry failed: bad json"
    assert retries == ["RAG_FOCUSED_CONTEXT"]
    sent_prompt = llm.invoke.call_args[0][0][1].content
    assert "TOTAL 3.00" in sent_prompt


def test_ocr_fallback_requires_ocr_service():
    strategies, retries, _ = _strategies()

    result = strategies.ocr_fallback_retry("receipt.jpg", {"severity": "large"})

    assert result.valid is False
    assert result.error == "OCR service not available for fallback"
    assert retries == []


def test_ocr_fallback_invokes_vision_ocr_then_model():
    response = Mock(usage_metadata={"input_tokens": 4, "output_tokens": 2})
    llm = Mock()
    llm.invoke.return_value = response
    ocr = Mock(spec=ImageProcessingInterface)  # interface only: no Vision token report
    ocr.extract_text.return_value = "VISION TOTAL 9.00"
    strategies, retries, _ = _strategies(llm=llm, ocr_service=ocr)

    with patch(
        "domain.parsing.retry_strategies.validate_response_content",
        return_value=APIResponse.success({"date": "2026-03-30", "total": 9.0, "items": [{"description": "Cheese", "price": 9.0}]}),
    ), patch(
        "domain.parsing.retry_strategies.validate_with_pydantic",
        return_value=APIResponse.success({"date": "2026-03-30", "total": 9.0, "items": [{"description": "Cheese", "price": 9.0}]}),
    ):
        result = strategies.ocr_fallback_retry("receipt.jpg", {"severity": "large"})

    assert result.valid is True
    assert retries == ["OCR_FALLBACK"]
    ocr.extract_text.assert_called_once_with("receipt.jpg", use_vision_fallback=True)


def test_every_retry_prompt_keeps_the_printed_total():
    from prompts.retry_prompts import get_llm_fix_prompt, get_rag_prompt, get_vision_reparse_prompt

    for prompt in (get_llm_fix_prompt("Total 5.98 does not match sum of items 5.99", "TOTAL 5.99", {}),
                   get_rag_prompt("TOTAL 5.99", "TOTAL 5.99"),
                   get_vision_reparse_prompt("TOTAL 5.99")):
        assert "ground truth" in prompt and "Never change the total" in prompt
        assert "never drop a printed item line" in prompt
        assert "matches items" not in prompt and "consistency between total and item sum" not in prompt


def test_an_unprinted_total_is_a_medium_error_so_retries_run():
    strategies, _, _ = _strategies()
    assert strategies.classify_validation_error("Total 5.98 not found in OCR text")["severity"] == "medium"


def test_the_ocr_fallback_grounds_against_the_re_ocr_text():
    llm = Mock()
    llm.invoke.return_value = Mock(usage_metadata={"input_tokens": 1, "output_tokens": 1})
    ocr = Mock(spec=["extract_text_with_observability"])
    ocr.extract_text_with_observability.return_value = (
        "MILK 7.50\nTOTAL 7.50", Mock(vision_input_tokens=0, vision_output_tokens=0,
                                       vision_truncated=False, vision_strips=1))
    strategies, _, _ = _strategies(llm=llm)
    strategies.ocr_service = ocr
    reply = {"date": "2026-03-30", "total": 7.5, "items": [{"description": "Milk", "price": 7.5}]}

    with patch("domain.parsing.retry_strategies.validate_response_content", return_value=APIResponse.success(reply)), \
         patch("domain.parsing.retry_strategies.validate_with_pydantic", return_value=APIResponse.success(reply)):
        result = strategies.ocr_fallback_retry("receipt.jpg", {"severity": "large", "error_message": "x"})

    assert result.valid is True and result.total_grounded is True
