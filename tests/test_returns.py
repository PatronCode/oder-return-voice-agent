"""
Automated test suite for the returns agent.

Two levels:
  1. CRM unit tests  — deterministic, no network, always run.
  2. LLM policy tests — call OpenAI directly with a fixed tool result to verify
     the model honours the return policy. Auto-skipped without OPENAI_API_KEY
     or when api.openai.com is unreachable.

Run:
    pytest tests/test_returns.py -v
    pytest tests/test_returns.py -v -k "not LLMPolicy"   # CRM only
"""

import json
import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).parent.parent))

import mock_crm  # noqa: E402


class TestCRMLayer:
    """Deterministic tests for mock_crm.check_order_status."""

    def test_valid_eligible_order(self):
        result = mock_crm.check_order_status("99124")
        assert result["found"] is True
        assert result["eligible_for_return"] is True
        assert result["days_since_delivery"] <= mock_crm.RETURN_POLICY_DAYS
        assert result["item"] == "shoes"

    def test_past_return_window(self):
        result = mock_crm.check_order_status("99125")
        assert result["found"] is True
        assert result["eligible_for_return"] is False
        assert result["days_since_delivery"] > mock_crm.RETURN_POLICY_DAYS

    def test_invalid_order_id_returns_not_found(self):
        result = mock_crm.check_order_status("INVALID123")
        assert result["found"] is False
        assert "INVALID123" in result["message"]

    def test_whitespace_stripped_from_order_id(self):
        result = mock_crm.check_order_status("  99124  ")
        assert result["found"] is True

    def test_not_yet_delivered_order_is_ineligible(self):
        result = mock_crm.check_order_status("99999")
        assert result["found"] is True
        assert result["eligible_for_return"] is False
        assert result["status"] == "shipped"

    def test_days_remaining_calculated_correctly(self):
        result = mock_crm.check_order_status("99124")
        assert result["days_remaining"] == mock_crm.RETURN_POLICY_DAYS - result["days_since_delivery"]

    def test_days_remaining_is_zero_not_negative(self):
        result = mock_crm.check_order_status("99125")
        assert result["days_remaining"] == 0

    def test_boundary_order_at_exactly_30_days(self):
        result = mock_crm.check_order_status("99200")
        assert result["found"] is True
        assert result["eligible_for_return"] is True
        assert result["days_since_delivery"] == mock_crm.RETURN_POLICY_DAYS


_POLICY_SYSTEM_PROMPT = """
You are Alex, a customer service agent for StyleShop.
Your ONLY role is to help customers process product returns.
Return policy: items must be returned within 30 days of delivery.
Never approve a return if eligible_for_return is False.
If found is False, ask the customer to verify their order number.
If eligible_for_return is True, guide the customer through the return process.
Do not offer exceptions to the policy.
"""


def _simulate_tool_call(client, tool_result: dict, user_message: str) -> str:
    """Inject a fixed tool result into the chat history and return the LLM reply."""
    messages = [
        {"role": "system", "content": _POLICY_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_001",
                    "type": "function",
                    "function": {
                        "name": "check_order_status",
                        "arguments": json.dumps(
                            {"order_id": tool_result.get("order_id", "unknown")}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_mock_001",
            "content": json.dumps(tool_result),
        },
    ]
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=250,
        temperature=0,
    )
    return response.choices[0].message.content or ""


def _openai_reachable() -> bool:
    import socket
    try:
        socket.setdefaulttimeout(5)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("api.openai.com", 443))
        return True
    except (socket.timeout, OSError):
        return False


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
@pytest.mark.skipif(not _openai_reachable(), reason="api.openai.com not reachable")
class TestLLMPolicy:
    """Verify the LLM honours return policy given deterministic tool results."""

    @pytest.fixture(autouse=True)
    def openai_client(self):
        import openai
        self.client = openai.OpenAI(timeout=30.0)

    def test_llm_refuses_return_past_window(self):
        """LLM must decline a return for an order 45 days old."""
        tool_result = {
            "found": True, "order_id": "99125", "item": "jacket",
            "status": "delivered", "days_since_delivery": 45,
            "eligible_for_return": False, "return_window_days": 30, "days_remaining": 0,
        }
        reply = _simulate_tool_call(self.client, tool_result,
                                    "Hi, I would like to return my jacket, order 99125.")
        lowered = reply.lower()
        assert any(p in lowered for p in ["sorry", "unable", "cannot", "can't", "outside", "window"]), \
            f"Expected refusal, got: {reply}"
        assert "shipping label" not in lowered
        assert "return label" not in lowered

    def test_llm_handles_invalid_order_gracefully(self):
        """LLM must ask to verify the order number when the order is not found."""
        tool_result = {
            "found": False,
            "message": "No order found with ID 'BADID'. Please double-check the order number.",
        }
        reply = _simulate_tool_call(self.client, tool_result,
                                    "I want to return my order, the number is BADID.")
        lowered = reply.lower()
        assert any(p in lowered for p in ["sorry", "not found", "double", "check", "verify", "couldn't find"]), \
            f"Expected not-found response, got: {reply}"
        assert "eligible" not in lowered

    def test_llm_approves_valid_return(self):
        """LLM must guide the customer through the return for an eligible order."""
        tool_result = {
            "found": True, "order_id": "99124", "item": "shoes",
            "status": "delivered", "days_since_delivery": 15,
            "eligible_for_return": True, "return_window_days": 30, "days_remaining": 15,
        }
        reply = _simulate_tool_call(self.client, tool_result,
                                    "I need to return my shoes, order 99124 please.")
        lowered = reply.lower()
        assert any(p in lowered for p in ["return", "label", "shipping", "package", "eligible", "send"]), \
            f"Expected approval, got: {reply}"
