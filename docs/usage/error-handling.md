# Error handling

Magic LLM normalizes provider failures through `ChatException` where possible and supports fallback clients, retry interception, metrics, and callbacks.

## Catch `ChatException`

```python
from magic_llm.exception.ChatException import ChatException

try:
    response = client.llm.generate(chat)
except ChatException as exc:
    print("LLM request failed:", exc)
```

Provider-specific HTTP errors may be wrapped by engine/adapters. Keep logs around provider, model, and request ID if your provider returns one.

## What an `HttpError` keeps

A provider's error body can echo the API key or the prompt, so it is never
kept, and no message is taken from it. The body is classified while it is in
hand, and the error keeps only:

| Attribute | Meaning |
| --- | --- |
| `status_code` | The HTTP status, when there was one |
| `code` | The classification: `PROVIDER_AUTHENTICATION_REJECTED`, `PROVIDER_QUOTA_EXCEEDED`, `PROVIDER_CONTEXT_EXCEEDED`, `PROVIDER_PERMISSION_DENIED`, `PROVIDER_RATE_LIMITED`, `PROVIDER_TIMEOUT` or `PROVIDER_UNAVAILABLE` |
| `error_type` | A recognized typed kind (`magic_llm.util.provider_errors.ERROR_TYPES`), such as OpenRouter's `context_length_exceeded` or Anthropic's `overloaded_error`. Unrecognized values are dropped |
| `provider_code` | A recognized auth, quota or rate-limit code |
| `retry_after` | A numeric `retry_after` the body gave, in seconds |

`PROVIDER_CONTEXT_EXCEEDED` covers HTTP 413, the typed context errors and a
plain 400 whose body names the context window, so a caller can retry with a
smaller request instead of giving up. A rejected key behind a plain 400
(Google's "API key not valid") is classified as an authentication failure.

A request that runs out of time is `PROVIDER_TIMEOUT` (`retry_class`
`"timeout"`) on both clients: the sync `HttpClient` gives `error_type`
`"timeout"` to a `requests` connect or read timeout (also when `requests`
wraps a `urllib3` timeout), as the async client already did; any other
transport failure stays `PROVIDER_UNAVAILABLE`. Anthropic's `timeout_error`
is a recognized type, so it is `PROVIDER_TIMEOUT` whatever the status (the
API sends it with 504 and also with 500), and its `billing_error` is
`PROVIDER_QUOTA_EXCEEDED`
([Anthropic errors](https://platform.claude.com/docs/en/api/errors)).

With a body, the text is the safe message for the classification and the
status; without one, it is the library's own wording. Errors the library
raises for a broken wire protocol are `ProviderProtocolError` (a
`ValueError`) and keep their wording through retries, as `ChatException`
does. `magic_llm.util.provider_errors.failure_message(exc)` gives the text
that is safe to log or show for any exception.

## OpenRouter

OpenRouter's usage, cache reads and writes (`cached_tokens_write`) and cost
(`usage.provider_extra["cost"]`, with a BYOK key's upstream charge added) are
read from the stream itself. A failure inside an HTTP 200 (a top-level
`error`, or a choice with `finish_reason: "error"`) fails the call with its
status and `error_type`.

## Retries

`generate`, `stream_generate`, `async_generate`, and `async_stream_generate` make up to `retries` attempts (constructor option, default 3), waiting 1 second between attempts. Each failed attempt calls the callback with `meta.status` set to `"ERROR: <message>"`.

How a failure is handled depends on the error:

| Error | Attempts | Fallback | What the caller gets |
| --- | --- | --- | --- |
| Transport failures, HTTP 408, 429, 5xx, and other errors | All `retries` | Yes | `ProviderGenerationError` (a `ChatException`) with `error_code="GENERATION_ERROR"` from `generate` / `async_generate`, `"STREAM_GENERATION_ERROR"` from `stream_generate` / `async_stream_generate` |
| Rejections no retry can change: `VISION_NOT_SUPPORTED`, `NotImplementedError` (chat on `engine="azure"`) | One | Yes | The same `ProviderGenerationError` |
| HTTP 4xx other than 408 and 429 | One | No | The `HttpError`, unwrapped, with no error callback |
| `TOOL_WIRING_NOT_IMPLEMENTED`, `PROVIDER_FEATURE_UNSUPPORTED`, `INVALID_REQUEST_OPTIONS`, `EMPTY_MESSAGE_CONTENT`, `RequestValidationError`, private-output rejections | One | No | The original exception, with no error callback |
| Any retryable error above, once a stream already yielded response data (text, reasoning, a tool call or a finish reason) | One | No | `ProviderStreamInterrupted` (a `ChatException`) with `error_code="PROVIDER_STREAM_INTERRUPTED"` |

In the `GENERATION_ERROR` and `STREAM_GENERATION_ERROR` cases, the last underlying error is the exception's `__cause__` and `attempts` is how many attempts were made; for `PROVIDER_STREAM_INTERRUPTED` the error is also the `__cause__`. Both stream calls raise `STREAM_GENERATION_ERROR` without yielding a chunk for the failure, so every `finish_reason` a stream carries is one of the standard set. The error's `usage` holds the usage the failed attempts reported (their record is in `usage.provider_extra["attempts"]`, each with `status` `"failed"`), or `None` when none reported any.

Earlier versions of `async_stream_generate` yielded one empty chunk whose `finish_reason` was `"error: <message>"` before raising; a caller that looked for that chunk catches the exception instead.

Earlier versions raised `STREAM_GENERATION_ERROR` from the non-stream calls too, with the last error only as the implicit `__context__`.

## What failed: `exc.failure`

Every `ChatException` and every `HttpError` has `failure`, a
`magic_llm.util.provider_errors.ProviderFailure` read from the exception's
`__cause__` chain (or from the exception itself when it has no cause). It
holds no provider text:

| Field | Meaning |
| --- | --- |
| `code` | The classification (a `MESSAGES` key such as `PROVIDER_RATE_LIMITED`), the library's own `error_code` for a refusal it made before any request (`VISION_NOT_SUPPORTED`, `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT`), or `NOT_IMPLEMENTED` |
| `retry_class` | `"rate_limit"` (`PROVIDER_RATE_LIMITED`), `"timeout"` (`PROVIDER_TIMEOUT`) or `"unavailable"` (`PROVIDER_UNAVAILABLE`) when the same request may succeed later; `None` for a library refusal and for an HTTP 4xx other than 408 and 429 |
| `status_code` | The provider's HTTP status, if there was one |
| `error_type` | The typed provider error kind (`ERROR_TYPES`), if recognized |
| `retry_after` | Seconds the provider asked to wait, if it said |
| `error_class` | Class name of the original exception |

```python
from magic_llm.exception.ChatException import ChatException
from magic_llm.util.http import HttpError

try:
    response = client.llm.generate(chat)
except (ChatException, HttpError) as exc:
    failure = exc.failure
    if failure.retry_class == "rate_limit":
        wait = failure.retry_after or 30
```

`provider_failure(exc)` in the same module computes it for any exception.

## A finish value that means failure

Some providers end a failed generation inside an HTTP 200. These raise an
`HttpError` (retried like a 5xx) instead of returning a partial answer:
Cohere `finish_reason` `ERROR` (`retry_class` `"unavailable"`) and `TIMEOUT`
(`"timeout"`); a Chat Completions `finish_reason` of `error` (Mistral,
OpenRouter), `insufficient_system_resource` or `aborted` (DeepSeek); a Workers
AI response with `success: false`.

## Library refusals with their own codes

| Code | Raised when |
| --- | --- |
| `COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT` | System messages and the current turn exceed `max_input_tokens`, or any overflow under `require_complete_context()` (`RequestValidationError`) |
| `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT` | System messages and the current turn exceed `max_messages`, or any overflow by count under `require_complete_context()` (`RequestValidationError`). With both limits over, the token code is used |
| `INVALID_TOKEN_LIMIT` / `INVALID_MESSAGE_LIMIT` | `max_input_tokens` / `max_messages` is below 1 |
| `EMPTY_MESSAGE_CONTENT` | Anthropic: a message has nothing to send (no non-empty text block, no other block, no tool call) |
| `INVALID_REQUEST_OPTIONS` | Options that contradict each other, such as an OpenRouter `reasoning_effort` that differs from `reasoning.effort` |

Both window codes have a safe message in `magic_llm.util.provider_errors.MESSAGES`, so `provider_error_detail(exc)` and `failure_message(exc)` give text that can be shown.

A stream is retried, or sent to the fallback, only while it has yielded no response data. After that, a retry or a fallback would start a second answer after the part the caller already has, so the stream ends with the error instead.

With `provider_attempt_control`, retries and fallback follow the control contract instead; see [reliable application integration](../agents/production-integration.md).

## Fallback chain

```python
backup = MagicLLM(engine="openai", model="gpt-4o-mini", private_key="sk-backup")

client = MagicLLM(
    engine="openai",
    model="primary-model",
    private_key="sk-primary",
    fallback=backup,
)

response = client.llm.generate(chat)
```

When the primary client ends a call on an error that allows a fallback (see the table above), the same chat and options go to the fallback client, and its result is returned.

## Callbacks

```python
def on_chunk(chat, content, usage, model_name, meta):
    print(model_name, usage, meta)

client = MagicLLM(
    engine="openai",
    model="gpt-4o-mini",
    private_key="sk-your-key",
    callback=on_chunk,
)
```

Callbacks are useful for logging, usage tracking, and UI updates. Keep callback code fast and defensive.

## Debug payload logging

Set these environment variables when you need request payload visibility:

- `MAGIC_LLM_DEBUG_PAYLOAD` — compact payload summary.
- `MAGIC_LLM_DEBUG_PAYLOAD_FULL` — full payload JSON.

Do not enable full payload logging in production if prompts or tool outputs contain sensitive data.
