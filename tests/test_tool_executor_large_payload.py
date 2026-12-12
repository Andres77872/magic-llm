"""Tests for ToolExecutor max_content_size enforcement — Task 1.1.

Tests cover:
- Content under limit passes through unchanged
- Content over limit is never cut: a ToolOutputLimitError result with the sizes
- Per-tool name override takes precedence over global limit
"""

import json

import pytest

from magic_llm.agent.tool_executor import ToolExecutor
from magic_llm.agent.types import CanonicalToolCall


def _make_call(name: str, args: dict | None = None, id: str = "call_1") -> CanonicalToolCall:
    return CanonicalToolCall(id=id, name=name, arguments=args or {})


class TestMaxContentSize:
    """Task 1.1: max_content_size enforcement in ToolExecutor."""

    def test_content_under_limit_passes_through(self):
        """Content <= limit passes unchanged, is_error=False.

        NOTE: _serialize_output uses json.dumps which wraps strings in quotes,
        so for a string return value, the content is the JSON string.
        """
        executor = ToolExecutor(max_content_size=50)

        def small_tool():
            return {"status": "ok", "value": "hello"}  # dict, JSON-serialized ~30 chars

        executor.register("small", small_tool)
        result = executor.execute(_make_call("small"))

        assert result.is_error is False and not result.output_limit_exceeded
        parsed = json.loads(result.content)
        assert parsed["status"] == "ok"

    def test_oversized_output_is_never_cut_and_says_how_large_it_was(self):
        """Content > limit: no part of it is sent; the model reads the sizes and what to do."""
        executor = ToolExecutor(max_content_size=500)

        def large_tool():
            return {"data": "x" * 1000}

        executor.register("large", large_tool)
        result = executor.execute(_make_call("large"))

        full = len(json.dumps({"data": "x" * 1000}))
        assert result.is_error is True
        assert result.error_type == "ToolOutputLimitError"
        assert (result.output_limit_exceeded, result.output_chars, result.output_limit_chars) == (True, full, 500)
        assert "x" * 20 not in result.content
        assert len(result.content) <= 500
        sent = json.loads(result.content)
        assert sent["type"] == "ToolOutputLimitError"
        assert (sent["output_chars"], sent["limit_chars"]) == (full, 500)
        assert "context window" in sent["error"] and "narrower" in sent["error"]

    def test_max_content_size_per_tool_override(self):
        """Per-tool override takes precedence for a caller-owned generate_image tool."""
        executor = ToolExecutor(
            max_content_size=50000,
            max_content_sizes={"generate_image": 120},  # Small for test
        )

        def image_tool():
            # Generic caller-registered tool; not a Magic LLM image-generation API.
            return {"url": "/images/img.webp", "data": "x" * 100}

        executor.register("generate_image", image_tool)
        result = executor.execute(_make_call("generate_image"))

        # With json.dumps, the dict is ~130 chars: over the 120-character override.
        assert result.is_error is True and result.output_limit_exceeded
        assert result.output_limit_chars == 120
        assert len(result.content) <= 120
        assert json.loads(result.content)["type"] == "ToolOutputLimitError"

    def test_per_tool_override_does_not_affect_other_tools(self):
        """Per-tool override only affects the named tool, not others."""
        executor = ToolExecutor(
            max_content_size=120,  # Small global limit
            max_content_sizes={"generate_image": 500},  # Generous per-tool limit
        )

        def image_tool():
            # Generic caller-registered tool; not a Magic LLM image-generation API.
            return {"url": "/images/img.webp", "width": 1024, "height": 1024}
            # JSON: ~65 chars — under 500 per-tool limit

        def browse_tool():
            return {"results": [{"url": "https://example.com"}] * 20}
            # JSON: much larger than the 120 global limit

        executor.register("generate_image", image_tool)
        executor.register("search", browse_tool)

        image_result = executor.execute(_make_call("generate_image"))
        browse_result = executor.execute(_make_call("search"))

        # Image gen: uses per-tool override (500), so ~65 chars passes
        assert image_result.is_error is False and not image_result.output_limit_exceeded
        parsed = json.loads(image_result.content)
        assert "/images/img.webp" in parsed["url"]

        # Browsing: uses global (120): an error result, nothing of the output
        assert browse_result.is_error is True
        assert browse_result.output_limit_chars == 120
        assert "example.com" not in browse_result.content

    def test_max_content_size_async_execution(self):
        """Async execution also enforces max_content_size."""
        executor = ToolExecutor(max_content_size=500)

        async def large_tool():
            return {"data": "x" * 1000}

        executor.register("large", large_tool)

        import asyncio
        result = asyncio.run(executor.execute_async(_make_call("large")))

        assert result.is_error is True and result.error_type == "ToolOutputLimitError"
        assert result.output_limit_exceeded and result.output_chars > 1000
        assert "x" * 20 not in result.content and len(result.content) <= 500

    def test_a_limit_too_small_for_the_error_is_a_configuration_error(self):
        """The result never exceeds its limit, the error included: a tiny limit fails loudly."""
        executor = ToolExecutor(max_content_size=20)
        executor.register("large", lambda: {"data": "x" * 100})
        with pytest.raises(ValueError, match="cannot fit"):
            executor.execute(_make_call("large"))

    def test_max_content_size_default_50000(self):
        """Default max_content_size is 50000, so normal output passes."""
        executor = ToolExecutor()

        def normal_tool():
            return {"status": "ok"}

        executor.register("normal", normal_tool)
        result = executor.execute(_make_call("normal"))

        assert result.is_error is False
        assert result.content == json.dumps({"status": "ok"})
