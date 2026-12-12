import json

from magic_llm.engine._usage_factory import build_usage_model
from magic_llm.engine.openai_adapters.base_provider import OpenAiBaseProvider
from magic_llm.model import ModelChat
from magic_llm.model.ModelChatStream import ChatCompletionModel


def _usage(payload: dict):
    """DeepSeek's ``usage`` as reported.

    https://api-docs.deepseek.com/api/create-chat-completion:
    ``prompt_cache_hit_tokens`` are the cached prompt tokens (``prompt_tokens``
    is hits plus misses) and ``completion_tokens_details.reasoning_tokens``
    the reasoning tokens.
    """
    u = payload['usage']
    usage = build_usage_model(
        prompt_tokens=u.get('prompt_tokens', 0),
        completion_tokens=u.get('completion_tokens', 0),
        total_tokens=u.get('total_tokens'),
        cached_tokens_read=u.get('prompt_cache_hit_tokens'),
        reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0),
        provider_request_id=payload.get('id'),
        provider_extra={
            'prompt_cache_miss_tokens': u.get('prompt_cache_miss_tokens')
        },
        provider_usage=u,
    )
    if 'prompt_cache_hit_tokens' not in u and usage.prompt_tokens_details:
        usage.prompt_tokens_details.cached_tokens = None
    return usage


class ProviderDeepseek(OpenAiBaseProvider):
    # https://api-docs.deepseek.com/api/create-chat-completion lists only
    # ``text`` and ``json_object`` for response_format.
    supports_structured_output = False
    structured_output_unsupported_reason = ("DeepSeek's response_format accepts only "
                                            "{'type': 'json_object'}, without a schema")

    def __init__(self, **kwargs):
        super().__init__(
            base_url="https://api.deepseek.com/v1",
            **kwargs
        )

    def transform_request(self, chat: ModelChat, **kwargs):
        """The base request, plus ``stream_options.include_usage`` on a stream.

        DeepSeek reports a stream's usage only with ``include_usage``: then
        "all chunks in the stream will include a ``usage`` field, whose value
        is ``null`` on every chunk except the last one"
        (https://api-docs.deepseek.com/api/create-chat-completion).
        ``stream_options`` is sent only with ``stream: true``, as the same
        page says to set it.
        """
        data, headers = super().transform_request(chat, **kwargs)
        data = json.loads(data)
        if data.get("stream"):
            # A caller's own stream_options keep their values.
            data["stream_options"] = {"include_usage": True, **(data.get("stream_options") or {})}
            chat.validate_provider_payload(data)
        return json.dumps(data).encode('utf-8'), headers

    def process_chunk(
        self, chunk: str,
        id_generation: str = '',
        last_chunk: ChatCompletionModel = None
    ) -> ChatCompletionModel:
        # Lines other than ``data:`` (SSE keep-alive comments) carry nothing.
        if not chunk.startswith('data: ') or '[DONE]' in chunk:
            return None
        # The base reads errors and choices, and keeps a frame that carries
        # only usage instead of dropping it.
        result = super().process_chunk(chunk, id_generation, last_chunk)
        payload = json.loads(chunk[5:])
        if result is not None and payload.get('usage'):
            result.usage = _usage(payload)
        return result

    def transform_response(self, raw):
        response = super().transform_response(raw)
        if raw.get('usage'):
            response.usage = _usage(raw)
        return response
