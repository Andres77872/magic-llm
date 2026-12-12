# Google AI Studio

Use `engine="google"` for the native Gemini Developer API with an API key
created in Google AI Studio. The adapter authenticates using `x-goog-api-key`.

```python
from magic_llm import MagicLLM
import os

client = MagicLLM(
    engine="google",
    model="gemini-3.8-flash",
    private_key=os.environ["GEMINI_API_KEY"],
    # Optional transport settings; neither is sent in the JSON body.
    base_url="https://generativelanguage.googleapis.com/v1beta",
    timeout=60,
    max_tokens=1024,
    thinkingConfig={"thinkingLevel": "LOW"},
)
```

## Request options

The native endpoints are `/models/{model}:generateContent` and
`/models/{model}:streamGenerateContent?alt=sse`. Omit `base_url` to use the
default above. Bare API hosts and roots ending in `/models` are also accepted.
Model names may include the `models/` prefix.

Generation options go in `generationConfig`. Native names such as `topP`,
`maxOutputTokens`, `responseMimeType`, and `thinkingConfig` are preserved.
Common aliases are translated for models that support the corresponding setting:

| Client option | Gemini field |
| --- | --- |
| `top_p`, `top_k` | `topP`, `topK` |
| `max_tokens`, `max_completion_tokens`, `max_output_tokens` | `maxOutputTokens` |
| `stop`, `stop_sequences` | `stopSequences` (a string becomes a one-item list) |
| `presence_penalty`, `frequency_penalty` | `presencePenalty`, `frequencyPenalty` |

### Models with fixed sampling

Gemini 3.6 Flash, Gemini 3.5 Flash-Lite, and later model generations use fixed
sampling. They ignore `temperature`, `topP`, and `topK`, and reject penalty
parameters. The adapter omits these five settings for affected models, including
snake-case aliases and call-time overrides. This allows generic chat defaults
such as `frequency_penalty=1` to work with Gemini 3.8 Flash. The same rule applies
to the latest Flash aliases and to `gemini-3.5-flash`, which Google now routes to
3.6 Flash. Older models retain their sampling options.

Use `max_tokens`, model-supported `thinkingConfig`, and system instructions to
control Gemini 3.8 Flash output. The shared GenerationConfig schema alone does
not indicate whether a particular model supports a field.

### Hosted Gemma

AI Studio also serves `gemma-4-31b-it` and `gemma-4-26b-a4b-it` through the
same native Gemini API. Hosted Gemma rejects `presencePenalty` and
`frequencyPenalty`; the adapter omits both fields and their aliases, including
zero values and call-time overrides. Gemma's `temperature`, `topP`, and `topK`
sampling options remain available.

Gemma 4 supports system instructions and native function calls. Its thinking
levels are `HIGH` (enabled) and `MINIMAL` (disabled), rather than Gemini's
`LOW`/`MEDIUM` settings:

```python
gemma = MagicLLM(
    engine="google",
    model="gemma-4-31b-it",
    private_key=os.environ["GEMINI_API_KEY"],
    temperature=0.8,
    top_p=1,
    max_tokens=1024,
    thinkingConfig={"thinkingLevel": "MINIMAL"},
)
```

`safetySettings`/`safety_settings` and `cachedContent`/`cached_content` are sent
at the request's top level. Tools and tool choice are mapped separately.
Call-time generation options override constructor defaults, including across
aliases; `None` clears an optional default. A call-time `timeout` overrides
the constructor timeout for the HTTP request. Configure `base_url` when
constructing the client.

## OpenAI-compatible access

Google also exposes an OpenAI-compatible API. To use that protocol, choose
`engine="openai"` with
`base_url="https://generativelanguage.googleapis.com/v1beta/openai/"` and
the same Gemini API key. The native Google engine rejects `/openai` roots
with a configuration error so the two protocols cannot be mixed accidentally.

## Notes

- Chat, streaming, async chat, and async streaming are supported.
- Tool schemas are mapped into Gemini's expected format.
- Thought signatures ([Thought signatures](https://ai.google.dev/gemini-api/docs/thought-signatures)): a function call's `thoughtSignature` is on its tool call as `extra_content = {"google": {"thought_signature": ...}}` (Google's OpenAI-compatible shape; serialized only when present). Send the tool call back as received: the signature returns on its `functionCall` part. When no call of an assistant message carries a signature (calls another model made), the first gets Google's documented placeholder `context_engineering_is_the_way_to_go`, since Gemini 3 refuses an unsigned call of the current turn. Other engines never send `extra_content`.
- `system` and `developer` messages, wherever they appear, go to `systemInstruction` in order; `contents` holds only user and model turns, so a later system message loses its position in the conversation.
- Gemini finishes a candidate that calls functions with `STOP` ([FinishReason](https://aistudio.google.com/api-reference/generate-content)); Magic LLM reports `finish_reason="tool_calls"` for it, including when the call and the finish reason arrive in different stream chunks. `MAX_TOKENS` and `CONTINUATION` → `length`; the safety, recitation, blocklist, prohibited-content and image-safety reasons → `content_filter`; other values (`MALFORMED_FUNCTION_CALL`, `OTHER`...) → `stop`. The original value is `native_finish_reason`.
- Usage is kept as reported in `usageMetadata`: `completion_tokens` is `candidatesTokenCount` and excludes thinking tokens (`thoughtsTokenCount`, reported as `reasoning_tokens`), which `total_tokens` includes. `usage.provider_usage` is the `usageMetadata` object.
- Vision inputs are supported through `ModelChat.add_user_message(..., image=...)` where the model supports images.
- Gemini TTS is supported through both `audio_speech(...)` and `async_audio_speech(...)`, and returns WAV bytes. Requests always go to `models/gemini-2.5-flash-preview-tts:generateContent`; `AudioSpeechRequest.model` does not change the URL.
- STT/transcription is unsupported for the Google engine in core.
- Embeddings are not implemented: `embedding()` and `async_embedding()` return `None`.

## Model discovery

`client.list_models()` and `await client.async_list_models()` list `https://generativelanguage.googleapis.com/v1beta/models` using the configured Google API key.

## Example

```python
from magic_llm.model import ModelChat

chat = ModelChat(system="Be brief.")
chat.add_user_message("Summarize why streaming responses help UX.")

for chunk in client.llm.stream_generate(chat):
    print(chunk.choices[0].delta.content or "", end="")
```

## References

- [Native content generation and request schema](https://ai.google.dev/api/generate-content)
- [Gemini API authentication and endpoints](https://ai.google.dev/gemini-api/docs/api-overview)
- [OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)
- [Model-specific sampling and penalty restrictions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/content-generation-parameters)
- [Gemini 3.6 changes](https://ai.google.dev/gemini-api/docs/generate-content/whats-new-gemini-3.6)
- [Deprecated model redirects](https://ai.google.dev/gemini-api/docs/deprecations/)
- [Hosted Gemma models, thinking modes, and function calling](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api)
