import base64

from magic_llm.engine.openai_adapters.base_provider import OpenAiBaseProvider
from magic_llm.model.ModelAudio import AudioSpeechRequest
from magic_llm.util.http import AsyncHttpClient


class ProviderDeepInfra(OpenAiBaseProvider):
    """DeepInfra's OpenAI-compatible endpoint.

    Chat requests are the base ``transform_request`` (``prepare_data`` is the
    same method), which ``EngineOpenAI`` calls for every request.
    """
    supports_tts_async = True

    def __init__(self,
                 base_url: str = "https://api.deepinfra.com/v1/openai",
                 **kwargs):
        super().__init__(
            base_url=base_url,
            **kwargs
        )

    async def async_audio_speech(self, data: AudioSpeechRequest, **kwargs):
        payload = {
            'text': data.input,
            **kwargs
        }

        if data.voice:
            payload['voice_id'] = data.voice

        url = self.base_url.replace('/openai', '') + '/inference/' + data.model
        async with AsyncHttpClient() as client:
            response = await client.post_json(url=url,
                                              json=payload,
                                              headers=self.headers)
            encoded_audio = response['audio']
            if encoded_audio and encoded_audio.startswith("data:audio/wav;base64,"):
                encoded_audio = encoded_audio.split(",")[1]
            audio_content = base64.b64decode(encoded_audio)
            return audio_content
