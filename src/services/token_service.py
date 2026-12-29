"""Token usage service for managing and aggregating token usage data"""

import logging
from typing import Dict, Any, Optional, List
from tracking import TokenUsage
from api_response import APIResponse

logger = logging.getLogger(__name__)


class TokenUsageService:
    """Service for managing token usage extraction and aggregation"""

    def __init__(self):
        self.logger = logger

    def extract_token_usage_from_result(self, result: APIResponse) -> Optional[Dict[str, int]]:
        """Extract token usage data from API response result"""
        if not result.data:
            return None

        data = result.data
        if hasattr(data, "model_dump"):
            data = data.model_dump()

        if not isinstance(data, dict):
            return None

        token_usage = data.get("_token_usage")
        if not isinstance(token_usage, dict):
            return None

        return {
            "input_tokens": int(token_usage.get("input_tokens", 0)),
            "output_tokens": int(token_usage.get("output_tokens", 0)),
            "total_tokens": int(
                token_usage.get(
                    "total_tokens",
                    token_usage.get("input_tokens", 0) + token_usage.get("output_tokens", 0),
                )
            ),
        }

    def aggregate_usage(self, usage_list: List[TokenUsage]) -> TokenUsage:
        """Aggregate multiple token usage objects"""
        total_usage = TokenUsage()
        for usage in usage_list:
            total_usage.add_usage(usage.input_tokens, usage.output_tokens)
        return total_usage

    def format_usage_summary(self, totals: Dict[str, Any], heading: str = "USAGE SUMMARY") -> str:
        """Text summary of ReceiptRepository.get_usage_totals() (processed images, failures included)."""
        by_outcome = ", ".join(f"{k}: {v}" for k, v in sorted(totals.get("by_outcome", {}).items())) or "none"
        separator = "=" * 50
        lines = [
            separator,
            heading,
            separator,
            f"Runs: {totals.get('runs', 0)} ({by_outcome})",
            f"Parse tokens: {totals.get('parse_input_tokens', 0):,} input / {totals.get('parse_output_tokens', 0):,} output",
            f"Vision tokens: {totals.get('vision_input_tokens', 0):,} input / {totals.get('vision_output_tokens', 0):,} output",
            f"Total tokens: {totals.get('total_tokens', 0):,}",
            f"Estimated cost: ${float(totals.get('estimated_cost', 0)):.4f}",
            separator,
        ]
        return "\n".join(lines)
