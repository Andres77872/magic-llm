import json

from magic_llm.engine.openai_adapters.base_provider import OpenAiBaseProvider
from magic_llm.exception.ChatException import UnsupportedFeatureError
from magic_llm.engine._usage_factory import usage_from_openai_payload
from magic_llm.model.ModelChatStream import ChatCompletionModel
from magic_llm.util.response_mapping import normalize_openai_choices


class ProviderGroq(OpenAiBaseProvider):
    supports_vision = False
    supports_tts_sync = False
    supports_tts_async = False
    supports_stt_sync = False
    supports_stt_async = False

    def __init__(self, **kwargs):
        super().__init__(
            base_url="https://api.groq.com/openai/v1",
            **kwargs
        )

    def apply_structured_output(self, data, spec):
        # https://console.groq.com/docs/structured-outputs: "Streaming and tool
        # use are not currently supported with Structured Outputs."
        if data.get('stream') or data.get('tools'):
            raise UnsupportedFeatureError(
                'groq', 'structured_output with streaming or tools',
                'Groq documents that structured outputs support neither streaming nor tool use')
        super().apply_structured_output(data, spec)

    def process_chunk(
        self, chunk: str,
        id_generation: str = '',
        last_chunk: ChatCompletionModel = None
    ) -> ChatCompletionModel:
        if chunk.startswith('data: '):
            if '[DONE]' in chunk:
                return None
            chunk = json.loads(chunk[5:])
            usage = chunk.get('x_groq', {}).get('usage')
            chunk['usage'] = usage_from_openai_payload({'id': chunk.get('id'), 'usage': usage}) if usage else {}
            normalize_openai_choices(chunk['choices'])
            if len(chunk['choices']) == 0:
                return None
            chunk = ChatCompletionModel(**chunk)
            return chunk
