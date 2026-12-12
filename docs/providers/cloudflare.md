# Cloudflare Workers AI

Use `engine="cloudflare"` for Cloudflare Workers AI.

```python
from magic_llm import MagicLLM

client = MagicLLM(
    engine="cloudflare",
    model="@cf/meta/llama-2-7b-chat-int8",
    private_key="cloudflare-api-token",
    account_id="cloudflare-account-id",
)
```

## Notes

- `account_id` is required. Requests go to `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}`.
- Chat, streaming, async chat, and async streaming are supported.
- Options given to the constructor are sent with every request; an option given to the call replaces the constructor's.
- Workers AI documents no finish reason. A successful run is reported as `finish_reason="stop"` with `native_finish_reason=None`; stream chunks carry no finish reason. A response with `success: false` raises an `HttpError` instead of returning an empty answer. `usage.provider_usage` is `result.usage`.
- Tool calling is unsupported. Passing `tools` raises `TOOL_WIRING_NOT_IMPLEMENTED`.
- Vision input is unsupported. Images are rejected before any request is sent; see [unsupported-feature errors](index.md#unsupported-feature-errors).
- Audio is unsupported, and TTS/STT methods raise `UNSUPPORTED_MEDIA_OPERATION`.
- Embeddings are not implemented: `embedding()` and `async_embedding()` return `None`.
- Model discovery is unsupported and raises `NotImplementedError`.

## Example

```python
from magic_llm.model import ModelChat

chat = ModelChat()
chat.add_user_message("Write a two-line project status update.")

response = client.llm.generate(chat)
print(response.content)
```
