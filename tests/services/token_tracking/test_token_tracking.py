"""Unit tests for TokenUsage"""

import pytest
from api_response import APIResponse
from services.token_service import TokenUsageService
from tracking import TokenUsage


def test_token_usage_initialization():
    """Test TokenUsage initialization"""
    token_usage = TokenUsage()

    assert token_usage.input_tokens == 0
    assert token_usage.output_tokens == 0
    assert token_usage.get_total_tokens() == 0


def test_token_usage_add_usage():
    """Test adding token usage"""
    token_usage = TokenUsage()
    token_usage.add_usage(100, 50)

    assert token_usage.input_tokens == 100
    assert token_usage.output_tokens == 50
    assert token_usage.get_total_tokens() == 150


def test_token_usage_add_multiple_uses():
    """Test adding multiple token usage entries"""
    token_usage = TokenUsage()
    token_usage.add_usage(100, 50)
    token_usage.add_usage(200, 75)

    assert token_usage.input_tokens == 300
    assert token_usage.output_tokens == 125
    assert token_usage.get_total_tokens() == 425


def test_token_usage_get_total_tokens():
    """Test getting total tokens"""
    token_usage = TokenUsage()
    token_usage.add_usage(150, 75)

    assert token_usage.get_total_tokens() == 225


def test_token_usage_get_summary():
    """Test getting usage summary"""
    token_usage = TokenUsage()
    token_usage.add_usage(1000, 500)

    summary = token_usage.get_summary()

    assert "Input Tokens: 1,000" in summary
    assert "Output Tokens: 500" in summary
    assert "Total Tokens: 1,500" in summary
    assert "Estimated Cost: $" in summary


def test_token_usage_reset():
    """Test resetting token usage"""
    token_usage = TokenUsage()
    token_usage.add_usage(100, 50)
    token_usage.reset()

    assert token_usage.input_tokens == 0
    assert token_usage.output_tokens == 0
    assert token_usage.get_total_tokens() == 0


def test_token_usage_to_dict():
    """Test TokenUsage to_dict conversion"""
    token_usage = TokenUsage()
    token_usage.add_usage(100, 50)

    data = token_usage.to_dict()

    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 50
    assert data["total_tokens"] == 150
    assert "estimated_cost" in data


def test_token_usage_get_estimated_cost():
    """Test getting estimated cost"""
    token_usage = TokenUsage()
    token_usage.add_usage(1_000_000, 500_000)

    cost = token_usage.get_estimated_cost()

    # gpt-4o-mini is priced per 1M tokens: 1M * $0.15 + 0.5M * $0.60 = $0.45
    assert abs(cost - 0.45) < 1e-9


def test_typical_receipt_costs_a_fraction_of_a_cent():
    token_usage = TokenUsage()
    token_usage.add_usage(1_000, 200)

    # 1000 * 0.15e-6 + 200 * 0.60e-6 = $0.00027
    assert abs(token_usage.get_estimated_cost() - 0.00027) < 1e-12


def test_token_usage_service_extracts_usage_from_response_data():
    service = TokenUsageService()
    result = APIResponse.success({
        "_token_usage": {
            "input_tokens": 12,
            "output_tokens": 8,
            "total_tokens": 20,
        }
    })

    assert service.extract_token_usage_from_result(result) == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
    }


def test_token_usage_service_derives_total_when_missing():
    service = TokenUsageService()
    result = APIResponse.success({
        "_token_usage": {
            "input_tokens": 12,
            "output_tokens": 8,
        }
    })

    assert service.extract_token_usage_from_result(result)["total_tokens"] == 20
