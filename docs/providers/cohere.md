# Cohere

Use `engine="cohere"` for Cohere chat models.

```python
from magic_llm import MagicLLM

client = MagicLLM(
    engine="cohere",
    model="command-light",
    private_key="cohere-api-key",
)
```

## Notes

- Chat, streaming, async chat, and async streaming are supported through the v1 chat API (`https://api.cohere.ai/v1/chat`).
- Messages are sent in the v1 shape ([v1 chat](https://docs.cohere.com/v1/reference/chat)): the last message, which must be a `user` message, is `message`; the turns before it are `chat_history`, each `{"role", "message"}` with `user` → `USER`, `assistant` → `CHATBOT`, and `system` / `developer` → `SYSTEM`; `system` and `developer` messages at the start are joined into `preamble`. A later system or developer message stays in `chat_history` as a `SYSTEM` turn in its place. Text content parts are joined with a blank line. A conversation that does not end with a user message, a `tool` message, an assistant turn with `tool_calls`, a non-text content part or an unknown role raises `UnsupportedFeatureError` (`PROVIDER_FEATURE_UNSUPPORTED`) before any request.
- Streams read `text-generation` events for text and `stream-end` for the finish reason and usage ([v1 chat stream](https://docs.cohere.com/v1/reference/chat-stream)); other events (`search-queries-generation`, `search-results`, `citation-generation`, `debug` and any new kind) carry no answer text and are skipped. A `tool-calls-generation` or `tool-calls-chunk` event, which a request without tools cannot get, raises `ProviderProtocolError`.
- Options given to the constructor are sent with every request; an option given to the call replaces the constructor's.
- `prompt_truncation` is sent as `OFF`: Cohere's `AUTO` drops chat history to fit the context, while `OFF` fails the request with a TooManyTokens error ([v1 chat](https://docs.cohere.com/v1/reference/chat)). A caller may pass another value explicitly.
- `finish_reason`: `COMPLETE` and `STOP_SEQUENCE` → `stop`, `MAX_TOKENS` and `ERROR_LIMIT` → `length`, `ERROR_TOXIC` → `content_filter`, `USER_CANCEL` → `stop`; the original value is `native_finish_reason`, and a stream reports it on its final chunk. `ERROR` and `TIMEOUT` raise an `HttpError` (retry class `unavailable` / `timeout`). `usage.provider_usage` is the response's `meta`; `meta.cached_tokens` is reported as `prompt_tokens_details.cached_tokens`.
- Tool calling is unsupported. Passing `tools` raises `TOOL_WIRING_NOT_IMPLEMENTED`.
- Vision input is unsupported. Images are rejected before any request is sent; see [unsupported-feature errors](index.md#unsupported-feature-errors).
- Model discovery is supported through `client.list_models()` and `client.async_list_models()`.
- Audio is unsupported, and TTS/STT methods raise `UNSUPPORTED_MEDIA_OPERATION`.
- Embeddings are not implemented: `embedding()` and `async_embedding()` return `None`.

## Example

```python
from magic_llm.model import ModelChat

chat = ModelChat(system="Answer as a senior engineer.")
chat.add_user_message("What should I log around LLM retries?")

response = client.llm.generate(chat)
print(response.content)
```
