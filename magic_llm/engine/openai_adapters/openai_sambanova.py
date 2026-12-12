import json

from magic_llm.engine.openai_adapters.base_provider import OpenAiBaseProvider
from magic_llm.model import ModelChat


class ProviderSambaNova(OpenAiBaseProvider):
    def __init__(self,
                 **kwargs):
        super().__init__(
            base_url="https://api.sambanova.ai/v1",
            **kwargs
        )

    def transform_request(self, chat: ModelChat, **kwargs):
        """The base request, plus ``stream_options.include_usage`` on a stream.

        SambaNova sends a stream's usage in a final chunk only when
        ``include_usage`` is set ("Whether to include the usage metrics in a
        final chunk or not",
        https://docs.sambanova.ai/docs/api-reference/chat-completions/create-chat-based-completion).
        ``EngineOpenAI`` builds every request through ``transform_request``;
        ``prepare_data`` is the same method.
        """
        data, headers = super().transform_request(chat, **kwargs)
        data = json.loads(data)
        if data.get("stream"):
            # A caller's own stream_options keep their values.
            data["stream_options"] = {"include_usage": True, **(data.get("stream_options") or {})}
            chat.validate_provider_payload(data)
        return json.dumps(data).encode('utf-8'), headers
