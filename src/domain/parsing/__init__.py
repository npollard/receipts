"""Domain parsing module for receipt processing"""

from .receipt_parser import ReceiptParser
from .parsing_result import ParsingResult

__all__ = [
    "ReceiptParser",
    "ParsingResult",
]
