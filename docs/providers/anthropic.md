# Anthropic

Use `engine="anthropic"` for Claude models.

```python
from magic_llm import MagicLLM

client = MagicLLM(
    engine="anthropic",
    model="claude-3-haiku-20240307",
    private_key="sk-ant-your-key",
)
```

## Notes

- Chat, streaming, async chat, and async streaming are supported through the native Messages API (`https://api.anthropic.com/v1/messages`).
- Tool calling is supported through Magic LLM's normalized tooling layer.
- Vision input is supported through `ModelChat.add_user_message(..., image=...)` for vision-capable Claude models.
- Model discovery is supported through `client.list_models()` and `client.async_list_models()`.
- When `max_tokens` is not supplied, the Anthropic engine sets a default of `4096`.
- The Messages API has no system role inside `messages`; the top-level `system` holds the system prompt ([Messages API](https://platform.claude.com/docs/en/api/messages)). Every `system` and `developer` message, wherever it appears, is joined into `system` in order, with a blank line between them; a later one loses its position in the conversation. List content gives the text of its `text` parts; any other part in a system or developer message raises `RequestOptionsError` (`INVALID_REQUEST_OPTIONS`) before any request.
- A text block must contain at least one character ([Messages API](https://platform.claude.com/docs/en/api/messages)). Empty text is not sent: an assistant message with `content=None` or `""` and tool calls is sent as its `tool_use` blocks only, and a tool result with `content=None` is sent without `content`. A message left with nothing to send raises `ChatException` with `EMPTY_MESSAGE_CONTENT` before any request; it is not retried.
- `stop_reason` becomes `finish_reason`: `end_turn`, `stop_sequence` and `pause_turn` → `stop`; `max_tokens` and `model_context_window_exceeded` → `length`; `tool_use` → `tool_calls`; `refusal` → `content_filter` ([handling stop reasons](https://platform.claude.com/docs/en/api/handling-stop-reasons)). The original value is `native_finish_reason`.
- A stream ends with `message_stop` ([streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)). A stream that closes before it fails with `ProviderProtocolError` (as `PROVIDER_STREAM_INTERRUPTED` once text went out). The final chunk's usage is `message_start`'s usage updated by each `message_delta`, whose counts are cumulative; `usage.provider_usage` holds that merged object.
- Audio is unsupported, and TTS/STT methods raise `UNSUPPORTED_MEDIA_OPERATION`.
- Embeddings are not implemented: `embedding()` and `async_embedding()` return `None`.

## Forced tool choice

`tool_choice="required"` (sent as `{"type": "any"}`) and a named tool (sent as `{"type": "tool", "name": ...}`) force a tool call. Anthropic rejects both with a 400 in two cases and says to send `auto` instead. Magic LLM sends `{"type": "auto"}` in those cases and leaves the tools and their schemas unchanged:

| Case | Reason code |
| --- | --- |
| Claude Opus and Sonnet 5.5 and 5.6, Fable and Mythos 5.1 and 5.2 | `model_rejects_forced_tool_use` |
| Manual extended thinking: `thinking={"type": "enabled", ...}` or `reasoning_config=ReasoningConfig(budget_tokens=...)`, on any model | `extended_thinking_rejects_forced_tool_use` |

Sources: [Forced tool use not supported](https://platform.claude.com/docs/en/api/errors#forced-tool-use-not-supported), [Forcing tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use), and [Thinking with tool use](https://platform.claude.com/docs/en/build-with-claude/thinking#thinking-with-tool-use) (checked 2026-12-27).

Magic LLM carries `auto` forward from the first affected release in each family, 5.5 for Opus and Sonnet and 5.1 for Fable and Mythos. This is a compatibility policy for later versions. Revisit it if Anthropic restores forced tool use. Dates on model snapshots do not count as minor versions. Haiku 5.5, Opus 5 and Sonnet 5 accept forced choice. Explicit `auto` and `none` always pass through.

The change is reported, never silent:

- `generate` / `async_generate`: `response.provider_extra["request_adjustments"]`.
- `stream_generate` / `async_stream_generate`: `extras["request_adjustments"]` on the first chunk.
- An INFO log line from `magic_llm.engine.request_adjustments` with the option, model, and reason.

Each entry looks like this:

```python
{"option": "tool_choice", "requested": {"type": "any"}, "sent": {"type": "auto"},
 "reason": "model_rejects_forced_tool_use"}
```

`auto` does not guarantee a tool call, so check `response.tool_calls`. Anthropic recommends `auto` together with `strict: true` tool definitions, a prompt that says when to use the tool, or `structured_output` when you need the reply itself as JSON.

The same rule applies to these models through OpenRouter and other OpenAI-compatible endpoints; see [OpenRouter](openai.md#openrouter).

## Example

```python
from magic_llm.model import ModelChat

chat = ModelChat(system="Answer in plain English.")
chat.add_user_message("What is a context window?")

response = client.llm.generate(chat)
print(response.content)
```
