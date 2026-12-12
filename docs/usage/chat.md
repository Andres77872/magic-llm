# Chat

The chat API is centered on `ModelChat` and `client.llm`.

## Build a chat

```python
from magic_llm.model import ModelChat

chat = ModelChat(system="You are helpful and concise.")
chat.add_user_message("What is retrieval augmented generation?")
chat.add_assistant_message("RAG combines search with generation.")
chat.add_user_message("Give me one concrete use case.")
```

### History window

```python
chat = ModelChat(system="You are helpful.", max_input_tokens=8000, max_messages=40)
```

`max_input_tokens` bounds the estimated tokens a request carries and
`max_messages` how many messages other than system messages it carries.
`chat.get_messages()`, which every engine calls, applies both: over either
limit, whole older turns are left out, oldest first, and no message is ever
shortened. A turn is a user message and the messages after it, so a tool call
stays with its results. System messages and the current turn (the last user
message and everything after it) are always sent; when they alone exceed a
limit, the request is rejected before it is sent with
`COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT` or
`COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT` (`RequestValidationError`). After
`chat.require_complete_context()` nothing is left out and any overflow is
rejected with the same codes. A limit below 1 raises `INVALID_TOKEN_LIMIT` /
`INVALID_MESSAGE_LIMIT`.

`str(chat)` and `chat.generic_chat()` render every stored message and never
apply the window, so they do not raise for a chat that does not fit a request.
`chat.generic_chat(format, messages=chat.get_messages())` renders what a request
would send.

## Generate

```python
response = client.llm.generate(chat)
print(response.content)
print(response.finish_reason)
```

`ModelChatResponse` exposes convenience properties such as `content`, `role`, `tool_calls`, and `finish_reason`.

### Finish reason

Every engine reports `finish_reason` as one of the OpenAI Chat Completions
values: `stop`, `length`, `tool_calls` or `content_filter` (`None` on stream
chunks before the end). `response.choices[0].native_finish_reason` (and
`chunk.choices[0].native_finish_reason`) keeps the value the provider sent,
such as Anthropic `refusal`, Gemini `STOP` or Cohere `MAX_TOKENS`; it is `None`
when the provider sends none (Workers AI, which is reported as `stop`). A
provider value with no OpenAI equivalent is reported as `stop`. Gemini ends a
reply that calls functions with `STOP`; it is reported as `tool_calls`. Values
that mean the generation failed raise instead (see
[error handling](error-handling.md#a-finish-value-that-means-failure)).

### Usage

`response.usage` (and the usage of the last stream chunk) is a `UsageModel`:

| Field | Meaning |
| --- | --- |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | As the provider counts them. Anthropic `prompt_tokens` includes cache reads and writes; Gemini `completion_tokens` excludes thinking tokens, which are in `total_tokens` and `completion_tokens_details.reasoning_tokens` |
| `total_tokens_source` | `"provider"`: `total_tokens` is the total the provider reported, kept as sent and never recomputed (even when it is not `prompt_tokens + completion_tokens`, as with Gemini thinking). `"derived"`: the provider reported no total (Anthropic, Cohere v1, Bedrock Titan and Llama, Bedrock invocation metrics, a Chat Completions usage without `total_tokens`), so `total_tokens` is `prompt_tokens + completion_tokens`. `None` when no tokens were reported |
| `prompt_tokens_details.cached_tokens`, `.audio_tokens` | Cache reads, input audio |
| `completion_tokens_details.reasoning_tokens`, `.audio_tokens`, `.accepted_prediction_tokens`, `.rejected_prediction_tokens` | Where the provider reports them |
| `cached_tokens_write` | Cache writes (Anthropic `cache_creation_input_tokens`, OpenRouter) |
| `provider_extra` | Other provider accounting (OpenRouter `cost`), without content |
| `provider_usage` | The usage object exactly as the provider sent it, untouched: OpenAI-style `usage`, Anthropic `usage` (for a stream, `message_start`'s updated by each `message_delta`), Gemini `usageMetadata`, Cohere `meta`, Workers AI `result.usage`, Responses `usage`, Bedrock Nova `usage` (on a stream, its `metadata` event's; the stream's `amazon-bedrock-invocationMetrics` only when the model reported none). Bedrock Titan and Llama send no usage object: their count fields by wire name. `None` when the provider reported nothing |

## Stream

```python
for chunk in client.llm.stream_generate(chat):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Stream chunks use `ChatCompletionModel`, with OpenAI-style `choices` and optional usage/meta data.

## Async generate

```python
response = await client.llm.async_generate(chat)
print(response.content)
```

## Async stream

```python
async for chunk in client.llm.async_stream_generate(chat):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Provider kwargs

Extra keyword arguments pass through to the provider transformation layer:

```python
response = client.llm.generate(
    chat,
    temperature=0.2,
    max_tokens=512,
    json_output=True,
)
```

Important: on official OpenAI only, `max_tokens` is converted to `max_completion_tokens`. See [OpenAI provider notes](../providers/openai.md).

## Fallback clients

```python
backup = MagicLLM(engine="openai", model="gpt-4o-mini", private_key="sk-backup")
client = MagicLLM(
    engine="openai",
    model="primary-model",
    private_key="sk-primary",
    fallback=backup,
)
```

If the primary request fails, Magic LLM can delegate to the fallback client.
