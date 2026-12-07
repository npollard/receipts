"""Core receipt parsing functionality"""

from typing import Callable, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from contracts.interfaces import ImageProcessingInterface, LanguageModelInterface, ReceiptParsingInterface
from core.logging import get_parser_logger
from domain.parsing.parsing_result import ParsingResult
from domain.parsing.retry_strategies import ParserRetryStrategies, accept_validated
from domain.validation.validation_utils import validate_response_content, validate_with_pydantic
from tracking import TokenUsage, extract_token_usage

logger = get_parser_logger(__name__)

MAX_VALIDATION_RETRIES = 2
LOW_OCR_QUALITY = 0.25


def create_default_llm(model_name: str, temperature: float) -> LanguageModelInterface:
    from infrastructure.llm import create_openai_chat_llm

    return create_openai_chat_llm(model_name=model_name, temperature=temperature)


class ReceiptParser(ReceiptParsingInterface):
    """LLM-based receipt parser with validation-driven retries.

    `parse_text` makes one LLM call. `parse_with_validation_driven_retry` makes the
    first call and then, depending on how validation failed, up to
    MAX_VALIDATION_RETRIES more: LLM self-correction (small/medium total mismatch),
    a focused-context re-parse (medium/large), and re-OCR with Vision (low OCR
    quality, or medium/large errors). A reply with no items or total counts as an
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

    def parse_with_validation_driven_retry(self, ocr_text: str, image_path: str = None) -> ParsingResult:
        """Parse, then retry according to the validation error. Never raises.

        Returns the first valid result. Otherwise returns the best invalid attempt
        (`valid=False`, `parsed=None`, `raw_data` set when the model produced any JSON).
        Token usage covers every attempt; `retries` lists the strategies used.
        """
        self.current_retries = []
        strategies = self._retry_strategies()
        usage = TokenUsage()
        best: Optional[ParsingResult] = None

        def finish(result: ParsingResult) -> ParsingResult:
            result.token_usage = usage
            result.retries = list(self.current_retries)
            return result

        def record(result: ParsingResult) -> bool:
            nonlocal best
            usage.add_usage(result.token_usage.input_tokens, result.token_usage.output_tokens)
            if result.raw_data is not None or best is None:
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

            if retries_left and image_path and self.ocr_service:
                # Re-OCR with Vision when the text is poor, or when text-only retries
                # could not fix a medium/large error. An "empty" extraction from good
                # OCR text is not retried: the image probably isn't a receipt.
                low_quality = self.ocr_service.score_ocr_quality(ocr_text) < LOW_OCR_QUALITY
                if low_quality or severity in ("medium", "large"):
                    retries_left -= 1
                    result = strategies.ocr_fallback_retry(image_path, error_info)
                    if record(result):
                        return finish(result)

            logger.warning("Validation-driven retries exhausted; returning best attempt")
            return finish(ParsingResult(
                valid=False,
                raw_data=best.raw_data,
                error=best.error or "Validation failed",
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
        """One LLM call: OCR text -> ParsingResult. Never raises."""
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
