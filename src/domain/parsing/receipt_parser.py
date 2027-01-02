"""Core receipt parsing functionality"""

from decimal import Decimal, InvalidOperation
from typing import Callable, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from contracts.interfaces import ImageProcessingInterface, LanguageModelInterface, ReceiptParsingInterface
from core.logging import get_parser_logger
from domain.parsing.parsing_result import ParsingResult
from domain.parsing.retry_strategies import ParserRetryStrategies, accept_validated, ground_total
from domain.validation.validation_utils import validate_response_content, validate_with_pydantic
from tracking import TokenUsage, extract_token_usage

logger = get_parser_logger(__name__)

MAX_VALIDATION_RETRIES = 2
LOW_OCR_QUALITY = 0.25


def _number(value) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def attempt_rank(result: ParsingResult) -> Tuple:
    """Sort key for parse attempts: lower is better.

    A valid attempt first; then, among attempts with at least one item and a numeric
    total, one whose total is printed in its OCR text (`total_grounded`) before one whose
    total isn't, then the smallest |total - sum of item prices| (ties: more items); then attempts
    with items but no comparable total, by item count; then JSON with nothing in it;
    then no JSON at all.
    """
    if result.valid:
        return (0,)
    raw = result.raw_data if isinstance(result.raw_data, dict) else None
    if raw is None:
        return (4,)
    items = raw.get("items")
    items = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    if not items:
        return (3,)
    total = _number(raw.get("total"))
    if total is not None:
        prices = sum((_number(item.get("price")) or Decimal("0")) for item in items)
        grounded = 0 if result.total_grounded is True else 1
        return (1, grounded, abs(total - prices), -len(items))
    return (2, -len(items))


def create_default_llm(model_name: str, temperature: float) -> LanguageModelInterface:
    from infrastructure.llm import create_openai_chat_llm

    return create_openai_chat_llm(model_name=model_name, temperature=temperature)


class ReceiptParser(ReceiptParsingInterface):
    """LLM-based receipt parser with validation-driven retries.

    `parse_text` makes one LLM call. `parse_with_validation_driven_retry` makes the
    first call and then, depending on how validation failed, up to
    MAX_VALIDATION_RETRIES more: LLM self-correction (small/medium total mismatch),
    a focused-context re-parse (medium/large), and re-OCR with Vision (only when OCR
    quality is below LOW_OCR_QUALITY). A reply with no items or total counts as an
    "empty" failure, retried only through re-OCR. Neither method raises.
    """

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0,
                 ocr_service: ImageProcessingInterface = None,
                 llm: Optional[LanguageModelInterface] = None,
                 llm_factory: Optional[Callable[..., LanguageModelInterface]] = None):
        factory = llm_factory or create_default_llm
        self.llm = llm or factory(model_name=model_name, temperature=temperature)
        self.token_usage = TokenUsage()
        self.ocr_service = ocr_service  # optional: enables the OCR-fallback retry
        self.current_retries: List[str] = []

        self._system_prompt = """
You are a receipt parser that returns ONLY valid JSON.

CRITICAL RULES:
- Return ONLY: JSON object
- No explanations, no markdown, no code blocks
- All prices must be numbers
- If you cannot extract data, return: {"date": null, "total": null, "items": []}

Expected JSON format:
{
    "date": "YYYY-MM-DD",
    "total": 123.45,
    "items": [
        {
            "description": "Item description",
            "price": 12.34
        }
    ]
}
"""
        logger.debug(f"Initialized ReceiptParser with model: {model_name}")

    def _retry_strategies(self) -> ParserRetryStrategies:
        return ParserRetryStrategies(
            llm=self.llm,
            system_prompt=self._system_prompt,
            token_usage=self.token_usage,
            current_retries=self.current_retries,
            ocr_service=self.ocr_service,
        )

    def parse_with_validation_driven_retry(self, ocr_text: str, image_path: str = None,
                                           ocr_quality: Optional[float] = None,
                                           ocr_method: Optional[str] = None) -> ParsingResult:
        """Parse, then retry according to the validation error. Never raises.

        Returns the first valid result. Otherwise returns the best invalid attempt by
        `attempt_rank` (`valid=False`, `parsed=None`, `raw_data` set when the model produced
        any JSON; `ocr_text` / `ocr_method` set when that attempt was parsed from re-OCR text).
        `token_usage` covers every parse call, `vision_usage` every Vision re-OCR
        (`vision_truncated` if one of those replies stopped at its max_tokens limit);
        `retries` lists the strategies used.

        `ocr_quality` is the score the OCR stage measured for `ocr_text`; when it isn't
        given, the text is scored here. Vision re-OCR (OCR_FALLBACK) runs only when it is
        below LOW_OCR_QUALITY, and never when `ocr_method` says the text already came from
        Vision (sending the same image to Vision again would only pay twice).
        """
        self.current_retries = []
        strategies = self._retry_strategies()
        usage = TokenUsage()
        vision_usage = TokenUsage()
        best: Optional[ParsingResult] = None
        reocr_methods: List[str] = []
        vision_truncated = False
        vision_strips = 0

        def finish(result: ParsingResult) -> ParsingResult:
            result.token_usage = usage
            result.vision_usage = vision_usage
            result.vision_truncated = vision_truncated
            result.vision_strips = vision_strips
            result.retries = list(self.current_retries)
            result.reocr_methods = list(reocr_methods)
            return result

        def record(result: ParsingResult) -> bool:
            nonlocal best, vision_truncated, vision_strips
            vision_truncated = vision_truncated or result.vision_truncated
            vision_strips += result.vision_strips
            if result.ocr_method:
                reocr_methods.append(result.ocr_method)
            usage.add_usage(result.token_usage.input_tokens, result.token_usage.output_tokens)
            vision_usage.add_usage(result.vision_usage.input_tokens, result.vision_usage.output_tokens)
            # Keep the best attempt so far; on a tie the earlier one stays.
            if best is None or attempt_rank(result) < attempt_rank(best):
                best = result
            return result.valid

        try:
            first = self.parse_text(ocr_text)
            if record(first):
                return finish(first)

            error_info = strategies.classify_validation_error(first.error or "Validation failed")
            severity = error_info["severity"]
            retries_left = MAX_VALIDATION_RETRIES
            logger.debug(f"Validation error classified: {error_info}")

            if retries_left and severity in ("small", "medium"):
                retries_left -= 1
                result = strategies.llm_self_correction_retry(ocr_text, first.raw_data or {}, error_info)
                if record(result):
                    return finish(result)

            if retries_left and severity in ("medium", "large"):
                retries_left -= 1
                result = strategies.rag_retry_with_focused_context(ocr_text, error_info)
                if record(result):
                    return finish(result)

            if retries_left and image_path and self.ocr_service and ocr_method != "vision":
                # Re-OCR with Vision only when the OCR text is poor. A Vision call costs
                # about 10x a parse, so with good text (whatever the error, including an
                # empty extraction) the text-only retries above are all we try.
                if ocr_quality is None:
                    ocr_quality = self.ocr_service.score_ocr_quality(ocr_text)
                if ocr_quality < LOW_OCR_QUALITY:
                    retries_left -= 1
                    result = strategies.ocr_fallback_retry(image_path, error_info)
                    if record(result):
                        return finish(result)

            logger.warning("Validation-driven retries exhausted; returning best attempt")
            return finish(ParsingResult(
                valid=False,
                raw_data=best.raw_data,
                error=best.error or "Validation failed",
                ocr_text=best.ocr_text,
                ocr_method=best.ocr_method,
                total_grounded=best.total_grounded,
            ))
        except Exception as e:  # defensive: never raise to the pipeline
            logger.error(f"Unexpected error in validation-driven retry: {e}")
            return finish(ParsingResult(
                valid=False,
                raw_data=best.raw_data if best else None,
                error=f"Retry strategy failed: {e}",
            ))

    def get_current_retries(self) -> list:
        """Retry strategies used by the last parse_with_validation_driven_retry call."""
        return self.current_retries.copy()

    def build_prompt(self, ocr_text: str) -> str:
        """Build parsing prompt from OCR text"""
        return f"""
Extract receipt data from this OCR text and return ONLY valid JSON:

OCR TEXT:
{ocr_text}

Remember: Return ONLY: JSON object, nothing else.
"""

    def parse_text(self, text: str) -> ParsingResult:
        """One LLM call: OCR text -> ParsingResult, its total checked against the text.

        Never raises.
        """
        return ground_total(self._parse_reply(text), text)

    def _parse_reply(self, text: str) -> ParsingResult:
        result = ParsingResult()

        if not text or not text.strip():
            result.error = "Empty text provided for parsing"
            return result

        try:
            response = self.llm.invoke([
                SystemMessage(content=self._system_prompt),
                HumanMessage(content=self.build_prompt(text)),
            ])
        except Exception as e:
            result.error = f"Failed to invoke AI model: {e}"
            return result

        try:
            input_tokens, output_tokens, _ = extract_token_usage(response)
            result.token_usage.add_usage(input_tokens, output_tokens)
            self.token_usage.add_usage(input_tokens, output_tokens)

            content = validate_response_content(response)
            if content.status == "failed":
                result.raw_data = content.data or None
                result.error = f"Response content validation failed: {content.error}"
                return result

            result.raw_data = content.data
            validated = validate_with_pydantic(content.data, input_tokens, output_tokens)
            if validated.status == "failed":
                result.error = validated.error or "Validation failed"
                return result

            return accept_validated(result, validated.data)
        except Exception as e:
            result.error = f"Unexpected error during receipt parsing: {e}"
            return result

    def get_token_usage(self) -> TokenUsage:
        """Token usage accumulated by this parser instance."""
        return self.token_usage
