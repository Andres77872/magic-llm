# Amazon Bedrock

Use `engine="amazon"` for AWS Bedrock.

```python
from magic_llm import MagicLLM

client = MagicLLM(
    engine="amazon",
    model="amazon.nova-pro-v1:0",
    private_key="AKIA-your-access-key-id",
    aws_secret_access_key="your-secret-access-key",
    region_name="us-east-1",
)
```

`private_key` is used as the AWS access key ID by the base constructor. Some existing examples may pass `aws_access_key_id`; prefer the shape above unless your wrapper maps that value into `private_key`. `region_name` defaults to `us-east-1`.

If either key is omitted, credentials come from botocore's ambient chain: `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, `~/.aws/credentials`, or an IAM role. Session tokens from that chain are included in signing.

## Model routing

The Bedrock model ID prefix selects the request format:

| Model ID prefix | Adapter |
| --- | --- |
| `amazon.nova...` or `arn:aws:...` | Nova |
| other `amazon...` | Titan |
| `anthropic...` | Anthropic on Bedrock |
| `meta...` | Meta Llama |

Any other prefix raises `ValueError("Unsupported model: ...")` at construction.

## Notes

- Chat, streaming, async chat, and async streaming are supported (`/invoke` and `/invoke-with-response-stream`).
- Amazon Polly sync TTS is supported through `client.llm.audio_speech(...)`.
- Async TTS and all STT methods are unsupported; Amazon Transcribe is not implemented in core.
- Vision input is disabled for every Bedrock adapter (Nova, Titan, Anthropic, Meta). Images are rejected before any request is sent; see [unsupported-feature errors](index.md#unsupported-feature-errors).
- Tool calling is not wired for the Amazon engine. Passing `tools` raises `TOOL_WIRING_NOT_IMPLEMENTED`.
- Embeddings are not implemented: `embedding()` and `async_embedding()` return `None`.
- Model discovery is unsupported and raises `NotImplementedError`.
- Requests use AWS Signature Version 4 through `botocore`-compatible signing utilities.
- `finish_reason` is normalized and the provider's value kept as `native_finish_reason`: Titan `completionReason` `FINISHED` / `STOP_CRITERIA_MET` → `stop`, `LENGTH` → `length`, `CONTENT_FILTERED` → `content_filter` ([Titan](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-text.html)); Llama `stop_reason` `stop` / `length` ([Meta](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-meta.html)); legacy Claude `stop_reason` as on the Anthropic engine. Nova `stopReason` uses the Converse values (`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `content_filtered`), which were not re-checked against current documentation.
- `usage.provider_usage`: Nova `usage`; Titan `{"inputTextTokenCount", "tokenCount"}` and Llama `{"prompt_token_count", "generation_token_count"}` (they send counts, not a usage object). On a Nova stream, usage is the `metadata` event's `usage` exactly as reported, `totalTokens` included ([Nova streaming](https://docs.aws.amazon.com/nova/latest/nova2-userguide/streaming-responses.html), [TokenUsage](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html)); the chunk's `amazon-bedrock-invocationMetrics` are used only for a chunk with no usage of its own (Titan, Llama, or a Nova stream without `metadata` usage). The metrics carry no total, so that `total_tokens` is marked `total_tokens_source="derived"`. Nova cache counts (`cacheReadInputTokenCount`, `cacheWriteInputTokenCount`) stay in `provider_usage` only. Legacy Claude reports no tokens, so its usage is an estimate and has none.
- Nova request messages: `system` and `developer` messages go to the top-level `system` list (`[{"text": ...}]`), in order, wherever they appear; `messages` holds only `user` and `assistant` turns with `role` and `content` ([Nova request schema](https://docs.aws.amazon.com/nova/latest/userguide/complete-request-schema.html)). Nova has no system turn inside `messages`, so a later system message loses its position. A `tool` message, an assistant turn with `tool_calls` or an unknown role raises `UnsupportedFeatureError` (`PROVIDER_FEATURE_UNSUPPORTED`) before any request.

## Example

```python
from magic_llm.model import ModelChat

chat = ModelChat(system="You are an AWS assistant.")
chat.add_user_message("Explain Bedrock model IDs in one paragraph.")

response = client.llm.generate(chat)
print(response.content)
```
