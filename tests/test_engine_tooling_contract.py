"""Provider tool wire shapes owned by ``magic_llm.engine.tooling``.

Tool definitions are mapped to each provider's request shape, tool calls are
read back from normalized responses, and tool results are written into the
chat in the shape the provider expects.
"""

import pytest
from pydantic import BaseModel

from magic_llm.agent.types import CanonicalToolCall, ToolResult
from magic_llm.engine.tooling import (
    append_tool_results,
    extract_tool_calls,
    is_finished,
    map_request_tools,
    validate_tool_result_integrity,
)
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.model.ModelChatResponse import Choice, FunctionCall, Message, ToolCall


def _response(content=None, tool_calls=None, finish_reason="stop"):
    return ModelChatResponse(
        id="test-1",
        object="chat.completion",
        created=1700000000.0,
        model="test-model",
        choices=[Choice(index=0, message=Message(role="assistant", content=content, tool_calls=tool_calls),
                        finish_reason=finish_reason)],
    )


def _call(id="call_1", name="get_weather", arguments='{"city":"London"}'):
    return ToolCall(id=id, function=FunctionCall(name=name, arguments=arguments))


def get_weather(city: str) -> str:
    """Get weather for a city."""
    return "sunny"


SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}


def _chat_with_calls(*ids):
    chat = ModelChat()
    chat.add_user_message("Hello")
    chat.add_tool_call_message(tool_calls=[{"id": i, "function": {"name": f"tool_{i}"}} for i in ids])
    return chat


class TestRequestToolMapping:
    @pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
    def test_no_tools_maps_to_no_tools_and_no_choice(self, provider):
        mapped = map_request_tools(provider, [], "auto")
        assert mapped.tools is None and mapped.tool_choice is None

    def test_openai_callable_and_dict_spec(self):
        tools = map_request_tools("openai", [get_weather, SEARCH_SPEC], None).tools
        assert tools[0]["type"] == "function"
        assert tools[0]["function"]["name"] == "get_weather"
        assert tools[0]["function"]["description"] == "Get weather for a city."
        assert tools[0]["function"]["parameters"]["properties"]["city"]["type"] == "string"
        assert tools[1]["function"]["name"] == "search"

    def test_anthropic_callable_uses_input_schema(self):
        tool = map_request_tools("anthropic", [get_weather], None).tools[0]
        assert tool["name"] == "get_weather"
        assert tool["description"] == "Get weather for a city."
        assert tool["input_schema"]["properties"]["city"]["type"] == "string"

    def test_gemini_callable_and_dict_spec_use_closed_json_schema(self):
        tools = map_request_tools("google", [get_weather, SEARCH_SPEC], None).tools
        assert len(tools) == 1
        weather, search = tools[0]["functionDeclarations"]
        schema = weather["parametersJsonSchema"]
        assert weather["name"] == "get_weather"
        assert weather["description"] == "Get weather for a city."
        assert schema["type"] == "object"
        assert schema["properties"]["city"]["type"] == "string"
        assert "city" in schema["required"]
        assert schema["additionalProperties"] is False
        assert search["name"] == "search"
        assert search["parametersJsonSchema"]["additionalProperties"] is False

    def test_gemini_pydantic_tool_inlines_nested_definitions(self):
        class Address(BaseModel):
            """Address details."""
            street: str
            city: str

        class Person(BaseModel):
            """A person with an address."""
            name: str
            address: Address

        decl = map_request_tools("google", [Person], None).tools[0]["functionDeclarations"][0]
        schema = decl["parametersJsonSchema"]
        assert decl["name"] == "Person"
        assert "$defs" not in schema and "definitions" not in schema
        assert schema["properties"]["address"]["type"] == "object"
        assert set(schema["properties"]["address"]["properties"]) == {"street", "city"}
        assert schema["additionalProperties"] is False


class TestToolCallExtraction:
    def test_calls_are_parsed_in_order(self):
        calls = extract_tool_calls(_response(tool_calls=[
            _call("call_0_1", "get_weather", '{"city":"London"}'),
            _call("call_1_2", "search", '{"q":"hello"}'),
        ]))
        assert all(isinstance(call, CanonicalToolCall) for call in calls)
        assert [(c.id, c.name, c.arguments) for c in calls] == [
            ("call_0_1", "get_weather", {"city": "London"}),
            ("call_1_2", "search", {"q": "hello"}),
        ]
        assert all(c.arguments_error is None for c in calls)

    def test_no_tool_calls_is_empty(self):
        assert extract_tool_calls(_response(content="Hello!")) == []

    def test_malformed_arguments_are_reported_not_guessed(self):
        [call] = extract_tool_calls(_response(tool_calls=[_call("call_1", "bad_tool", "not json")]))
        assert call.arguments == {}
        assert "bad_tool" in call.arguments_error


class TestCompletion:
    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_finish_reason_decides_for_openai_and_anthropic(self, provider):
        assert is_finished(provider, _response(finish_reason="stop")) is True
        assert is_finished(provider, _response(finish_reason="tool_calls")) is False

    def test_gemini_decides_on_tool_calls_because_it_always_says_stop(self):
        assert is_finished("google", _response(content="Hello!")) is True
        assert is_finished("google", _response(tool_calls=[_call()])) is False
        assert is_finished("google", _response(content="Let me check...", tool_calls=[_call()])) is False


class TestToolResults:
    def test_openai_writes_one_tool_message_per_result_verbatim(self):
        chat = ModelChat()
        chat.add_user_message("Hello")
        results = [
            ToolResult(tool_call_id="call_1", name="tool_a", content='{"city": "Montevideo"}'),
            ToolResult(tool_call_id="call_2", name="tool_b", content='{"error": "fail_b"}', is_error=True,
                       error="fail_b", error_type="TimeoutError"),
            ToolResult(tool_call_id="call_3", name="missing", content="", is_error=True,
                       error="Unknown tool: missing", error_type="UnknownToolError"),
        ]

        append_tool_results("openai", chat, results)

        assert [m["role"] for m in chat.messages] == ["user", "tool", "tool", "tool"]
        assert [(m["tool_call_id"], m["content"], m["is_error"]) for m in chat.messages[1:]] == [
            ("call_1", '{"city": "Montevideo"}', False),
            ("call_2", '{"error": "fail_b"}', True),
            ("call_3", "", True),
        ]

    def test_anthropic_bundles_tool_result_blocks_in_one_user_message(self):
        chat = _chat_with_calls("toolu_1", "toolu_2")
        append_tool_results("anthropic", chat, [
            ToolResult(tool_call_id="toolu_1", name="tool_toolu_1", content='{"city": "Montevideo"}'),
            ToolResult(tool_call_id="toolu_2", name="tool_toolu_2", content="API unreachable", is_error=True),
        ])
        assert len(chat.messages) == 3
        assert chat.messages[-1] == {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"city": "Montevideo"}', "is_error": False},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "API unreachable", "is_error": True},
        ]}

    def test_gemini_bundles_function_responses_in_one_user_message(self):
        chat = _chat_with_calls("call_1", "call_2")
        append_tool_results("google", chat, [
            ToolResult(tool_call_id="call_1", name="tool_a", content="result_a"),
            ToolResult(tool_call_id="call_2", name="tool_b", content="Error: timeout", is_error=True),
        ])
        assert len(chat.messages) == 3
        assert chat.messages[-1] == {"role": "user", "content": [
            {"functionResponse": {"id": "call_1", "name": "tool_a", "response": {"output": "result_a"}}},
            {"functionResponse": {"id": "call_2", "name": "tool_b", "response": {"error": "Error: timeout"}}},
        ]}

    @pytest.mark.parametrize("provider", ["anthropic", "google"])
    def test_bundling_providers_refuse_incomplete_results(self, provider):
        chat = _chat_with_calls("call_1", "call_2")
        with pytest.raises(ValueError, match="missing"):
            append_tool_results(provider, chat, [ToolResult(tool_call_id="call_1", name="tool_a", content="a")])
        assert len(chat.messages) == 2


class TestResultIntegrity:
    def test_openai_requires_a_tool_message_for_every_call(self):
        chat = _chat_with_calls("call_1", "call_2")
        chat.add_tool_result(tool_call_id="call_1", content="result_a")
        assert validate_tool_result_integrity("openai", chat) is False
        chat.add_tool_result(tool_call_id="call_2", content="result_b")
        assert validate_tool_result_integrity("openai", chat) is True

    @pytest.mark.parametrize("provider,part", [
        ("anthropic", lambda i: {"type": "tool_result", "tool_use_id": i, "content": "x"}),
        ("google", lambda i: {"functionResponse": {"id": i, "name": "t", "response": {"output": "x"}}}),
    ])
    def test_bundling_providers_require_every_call_answered(self, provider, part):
        partial = _chat_with_calls("call_1", "call_2")
        partial.add_tool_messages([{"role": "user", "content": [part("call_1")]}])
        assert validate_tool_result_integrity(provider, partial) is False

        complete = _chat_with_calls("call_1", "call_2")
        complete.add_tool_messages([{"role": "user", "content": [part("call_1"), part("call_2")]}])
        assert validate_tool_result_integrity(provider, complete) is True

    def test_history_without_tool_calls_is_valid(self):
        chat = ModelChat()
        chat.add_user_message("Hello")
        chat.add_assistant_message("Hi there!")
        assert validate_tool_result_integrity("google", chat) is True


class TestToolCallMessageContent:
    @pytest.mark.parametrize("content", [None, ""])
    def test_tool_call_message_keeps_content_as_given(self, content):
        calls = [
            {"id": "call_a", "type": "function", "function": {"name": "search"}},
            {"id": "call_b", "type": "function", "function": {"name": "compute"}},
        ]
        chat = ModelChat()
        chat.add_tool_call_message(tool_calls=calls, content=content)
        msg = chat.messages[0]
        assert msg["role"] == "assistant"
        assert msg["content"] == content and type(msg["content"]) is type(content)
        assert msg["tool_calls"] == calls
