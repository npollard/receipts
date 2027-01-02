from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from domain.models.receipt import Receipt
from tracking import TokenUsage


@dataclass
class ParsingResult:
    """Outcome of parsing OCR text into a receipt.

    `parsed` is a validated `Receipt` and is set only when `valid` is True.
    `raw_data` is the best JSON object the model produced (valid or not), so a
    failed parse can still be retried, inspected or saved as a partial result.
    """

    parsed: Optional[Receipt] = None
    valid: bool = False
    error: Optional[str] = None
    token_usage: TokenUsage = None
    raw_data: Optional[Dict[str, Any]] = None
    retries: List[str] = field(default_factory=list)
    # Set when this result was parsed from text the parser re-OCR'd itself (OCR_FALLBACK):
    # that text and the method that produced it, so the pipeline can report and store them.
    ocr_text: Optional[str] = None
    ocr_method: Optional[str] = None
    # Every OCR method the parser ran itself during retries, in order (e.g. ["vision"]).
    reocr_methods: List[str] = field(default_factory=list)
    # Tokens of Vision OCR calls the parser made during retries (kept apart from token_usage,
    # which counts parse calls only).
    vision_usage: TokenUsage = field(default_factory=TokenUsage)
    # True when one of those Vision OCR replies stopped at its max_tokens limit
    vision_truncated: bool = False
    # Images (receipt strips) those Vision OCR calls sent
    vision_strips: int = 0
    # Whether the total is an amount printed in the OCR text this attempt was parsed from
    # (domain.validation.grounding); None when there is no numeric total. An ungrounded total
    # makes the attempt invalid.
    total_grounded: Optional[bool] = None

    def __post_init__(self):
        if self.token_usage is None:
            self.token_usage = TokenUsage()
