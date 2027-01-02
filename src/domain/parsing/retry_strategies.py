import re
from decimal import Decimal
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from domain.parsing.parsing_result import ParsingResult
from domain.validation.grounding import TOTAL_NOT_IN_TEXT, total_is_grounded
from domain.validation.validation_utils import validate_response_content, validate_with_pydantic
from prompts.retry_prompts import get_llm_fix_prompt, get_rag_prompt, get_vision_reparse_prompt
from tracking import TokenUsage, extract_token_usage


EMPTY_EXTRACTION = "No receipt data extracted (needs at least one item and a total)"


def receipt_from_validated(data: Dict[str, Any]):
    """Build a Receipt from validate_with_pydantic's success payload."""
    from domain.models.receipt import Receipt

    payload = {key: value for key, value in data.items() if key != "_token_usage"}
    return Receipt(**payload)


def accept_validated(result: ParsingResult, data: Dict[str, Any]) -> ParsingResult:
    """Fill `result` from a payload that passed Pydantic validation.

    A schema-valid reply with no items or no total (e.g. the model's "nothing found"
    answer) is not a usable receipt: it is reported as an EMPTY_EXTRACTION failure so
    the retry logic can try a better OCR source.
    """
    from domain.validation.validation_service import has_meaningful_receipt_data

    receipt = receipt_from_validated(data)
    result.raw_data = receipt.to_plain_dict()
    if has_meaningful_receipt_data(result.raw_data):
        result.parsed = receipt
        result.valid = True
        result.error = None
    else:
        result.parsed = None
        result.valid = False
        result.error = EMPTY_EXTRACTION
    return result


def ground_total(result: ParsingResult, source_text: Optional[str]) -> ParsingResult:
    """Check the attempt's total against the OCR text it was parsed from.

    Sets `total_grounded` (None without a numeric total). A valid attempt whose total is not
    printed in the text becomes invalid with a "Total ... not found in OCR text" error: a
    retry must not make the items-sum check pass by changing the total.
    """
    raw = result.raw_data if isinstance(result.raw_data, dict) else None
    result.total_grounded = total_is_grounded(raw.get("total"), source_text) if raw else None
    if result.valid and result.total_grounded is False:
        result.valid = False
        result.parsed = None
        result.error = f"Total {raw.get('total')} {TOTAL_NOT_IN_TEXT}"
    return result


class ParserRetryStrategies:
    """Validation-driven parser retry strategies."""

    def __init__(
        self,
        llm: Any,
        system_prompt: str,
        token_usage: TokenUsage,
        current_retries: List[str],
        ocr_service: Optional[Any] = None,
    ):
        self.llm = llm
        self.system_prompt = system_prompt
        self.token_usage = token_usage
        self.current_retries = current_retries
        self.ocr_service = ocr_service

    def classify_validation_error(self, error_message: str) -> Dict[str, Any]:
        severity = "unknown"
        mismatch_amount = None

        total_mismatch_pattern = r"Total ([\d.,]+) does not match sum of items ([\d.,]+)"
        match = re.search(total_mismatch_pattern, error_message)

        if error_message.startswith(EMPTY_EXTRACTION) or EMPTY_EXTRACTION in error_message:
            severity = "empty"
        elif match:
            try:
                total = Decimal(match.group(1).replace(",", "."))
                items_sum = Decimal(match.group(2).replace(",", "."))
                mismatch_amount = abs(total - items_sum)

                if mismatch_amount < Decimal("1.00"):
                    severity = "small"
                elif mismatch_amount <= Decimal("5.00"):
                    severity = "medium"
                else:
                    severity = "large"
            except (ValueError, TypeError):
                pass
        elif TOTAL_NOT_IN_TEXT in error_message:
            severity = "medium"      # self-correction, then RAG, like a mid-sized mismatch
        elif "missing" in error_message.lower():
            severity = "medium"
        elif "invalid" in error_message.lower():
            severity = "small"

        return {
            "severity": severity,
            "mismatch_amount": float(mismatch_amount) if mismatch_amount else None,
            "error_message": error_message,
        }

    def llm_self_correction_retry(
        self,
        original_text: str,
        previous_result: dict,
        error_info: dict,
    ) -> ParsingResult:
        self.current_retries.append("LLM_SELF_CORRECTION")
        correction_prompt = get_llm_fix_prompt(
            error_info["error_message"],
            original_text,
            previous_result,
        )
        return self._invoke_and_validate(
            correction_prompt,
            original_text,
            "Self-correction",
            "Self-correction failed",
            "Self-correction validation failed",
        )

    def rag_retry_with_focused_context(self, original_text: str, error_info: dict) -> ParsingResult:
        self.current_retries.append("RAG_FOCUSED_CONTEXT")
        focused_context = self._extract_focused_context(original_text)
        rag_prompt = get_rag_prompt(focused_context, original_text)
        return self._invoke_and_validate(
            rag_prompt,
            original_text,
            "RAG",
            "RAG retry failed",
            "RAG validation failed",
        )

    def ocr_fallback_retry(self, image_path: str, error_info: dict) -> ParsingResult:
        result = ParsingResult()

        if self.ocr_service is None:
            result.error = "OCR service not available for fallback"
            return result

        self.current_retries.append("OCR_FALLBACK")
        # use_vision_fallback=True sends the image straight to Vision (no EasyOCR pass).
        result.ocr_method = "vision"

        try:
            fallback_text, vision_usage, truncated, strips = self._vision_reocr(image_path)
            result.vision_usage = vision_usage
            result.vision_truncated = truncated
            result.vision_strips = strips
            if not fallback_text or fallback_text.strip() == "":
                result.error = "OCR fallback returned empty text"
                return result

            vision_prompt = get_vision_reparse_prompt(fallback_text)
            parsed = self._invoke_and_validate(
                vision_prompt,
                fallback_text,
                "OCR fallback",
                "OCR fallback parsing failed",
                "OCR fallback validation failed",
            )
            parsed.ocr_text = fallback_text
            parsed.ocr_method = "vision"
            parsed.vision_usage = vision_usage
            parsed.vision_truncated = truncated
            parsed.vision_strips = strips
            return parsed
        except Exception as e:
            result.error = f"OCR fallback failed: {str(e)}"
            return result

    def _vision_reocr(self, image_path: str):
        """Vision OCR of the image: (text, TokenUsage of the Vision call, reply cut off at
        max_tokens, number of strips sent)."""
        usage = TokenUsage()
        extract = getattr(self.ocr_service, "extract_text_with_observability", None)
        if extract is None:
            return self.ocr_service.extract_text(image_path, use_vision_fallback=True), usage, False, 0
        text, obs = extract(image_path, use_vision_fallback=True)
        usage.add_usage(getattr(obs, "vision_input_tokens", 0) or 0,
                        getattr(obs, "vision_output_tokens", 0) or 0)
        strips = getattr(obs, "vision_strips", 0)
        return (text, usage, getattr(obs, "vision_truncated", False) is True,
                strips if isinstance(strips, int) else 0)

    def _invoke_and_validate(
        self,
        prompt: str,
        source_text: str,
        exception_prefix: str,
        parse_failure_prefix: str,
        validation_failure_prefix: str,
    ) -> ParsingResult:
        """One LLM call; the reply is validated, including its total against `source_text`."""
        result = self._invoke_and_validate_reply(
            prompt, exception_prefix, parse_failure_prefix, validation_failure_prefix)
        was_valid = result.valid
        ground_total(result, source_text)
        if was_valid and not result.valid:
            result.error = f"{validation_failure_prefix}: {result.error}"
        return result

    def _invoke_and_validate_reply(
        self,
        prompt: str,
        exception_prefix: str,
        parse_failure_prefix: str,
        validation_failure_prefix: str,
    ) -> ParsingResult:
        result = ParsingResult()

        try:
            response = self.llm.invoke([
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=prompt),
            ])
            input_tokens, output_tokens, _ = extract_token_usage(response)
            result.token_usage.add_usage(input_tokens, output_tokens)
            self.token_usage.add_usage(input_tokens, output_tokens)

            parsed_response = validate_response_content(response)
            if parsed_response.status == "failed":
                result.raw_data = parsed_response.data or None
                result.error = f"{parse_failure_prefix}: {parsed_response.error}"
                return result

            result.raw_data = parsed_response.data
            validated_response = validate_with_pydantic(
                parsed_response.data,
                input_tokens,
                output_tokens,
            )

            if validated_response.status == "failed":
                result.error = f"{validation_failure_prefix}: {validated_response.error}"
                return result

            accept_validated(result, validated_response.data)
            if not result.valid:
                result.error = f"{validation_failure_prefix}: {result.error}"
            return result

        except Exception as e:
            result.error = f"{exception_prefix} failed: {str(e)}"
            return result

    def _extract_focused_context(self, original_text: str) -> str:
        lines = original_text.split("\n")
        patterns = [
            r".*TOTAL.*",
            r".*AMOUNT.*",
            r".*BALANCE.*",
            r".*\$?\d+\.\d{2}.*",
            r".*\d+\.\d{2}.*",
        ]
        focused_lines = [
            line.strip()
            for line in lines
            if any(re.search(pattern, line.strip(), re.IGNORECASE) for pattern in patterns)
        ]

        if not focused_lines:
            focused_lines = lines[:3] + lines[-3:] if len(lines) > 6 else lines

        return "\n".join(focused_lines)
