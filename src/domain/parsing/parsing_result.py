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

    def __post_init__(self):
        if self.token_usage is None:
            self.token_usage = TokenUsage()
