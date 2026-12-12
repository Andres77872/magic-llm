# https://developers.cloudflare.com/workers-ai/models/text-generation
import json
import time
from typing import Dict, Any, Tuple, Optional

from magic_llm.engine.base_chat import BaseChat
from magic_llm.engine._usage_factory import usage_from_openai_payload
from magic_llm.engine.openai_adapters.base_provider import _messages_for_wire
from magic_llm.engine.tooling import guard_tools_supported
from magic_llm.exception.ChatException import ChatException, RequestOptionsError, UnsupportedFeatureError
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.output_controls import OUTPUT_CONTROL_OPTIONS, cloudflare_response_format, pop_output_controls
from magic_llm.model.ModelChatStream import ChatCompletionModel, UsageModel
from magic_llm.util.http import AsyncHttpClient, HttpClient, HttpError
from magic_llm.util.response_mapping import (
    build_response,
    build_stream_chunk,
)


class EngineCloudFlare(BaseChat):
    engine = 'cloudflare'

    def __init__(self,
                 api_key: str,
                 account_id: str,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.url = f'https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{self.model}'
        self.api_key = api_key

    @staticmethod
    def _has_image_content(chat: ModelChat) -> bool:
        for msg in chat.get_messages():
            content = msg.get('content')
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get('type') == 'image_url':
                        return True
        return False

    def prepare_data(self, chat: ModelChat, **kwargs):
        structured_output, reasoning_config = pop_output_controls(kwargs, self.kwargs)
        if reasoning_config is not None:
            # Workers AI text models have no common reasoning parameter; each
            # model documents its own input, if any.
            raise UnsupportedFeatureError('cloudflare', 'reasoning_config')
        if structured_output is not None and kwargs.get('stream'):
            # Workers AI JSON mode documents that it does not support streaming.
            raise UnsupportedFeatureError('cloudflare', 'structured_output with streaming',
                                          'Workers AI JSON mode does not stream')
        if self._has_image_content(chat):
            raise ChatException(
                message=(
                    f"Provider 'Cloudflare' does not support image/vision inputs for model '{self.model}'. "
                    "Remove images or use a vision-capable provider."
                ),
                error_code='VISION_NOT_SUPPORTED',
            )
        guard_tools_supported(
            'Cloudflare',
            kwargs.get('tools', self.kwargs.get('tools')),
            kwargs.get('tool_choice', self.kwargs.get('tool_choice')),
        )
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            **self.headers
        }
        data = {
            # Standard message fields only: runtime replay state and another
            # provider's tool-call data (extra_content) are never sent.
            'messages': _messages_for_wire(chat.get_messages()),
            # Engine defaults first, call-time values second: a call overrides.
            **{k: v for k, v in self.kwargs.items() if k not in OUTPUT_CONTROL_OPTIONS},
            **kwargs,
        }
        data.pop('timeout', None)
        # Checked above: no tools are sent; an empty list or None is no option.
        data.pop('tools', None)
        data.pop('tool_choice', None)
        if structured_output is not None:
            if data.get('response_format') is not None:
                raise RequestOptionsError('structured_output cannot be combined with response_format')
            data['response_format'] = cloudflare_response_format(structured_output)
        json_data = json.dumps(data).encode('utf-8')
        return json_data, headers

    # ═══════════════════════════════════════════════════════════════════
    # TRANSFORMATION METHODS
    # ═══════════════════════════════════════════════════════════════════

    def transform_request(
        self,
        chat: ModelChat,
        **kwargs
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to Cloudflare request format.
        Alias for prepare_data for standardized interface.

        Note: Cloudflare Workers AI does not support image inputs.
        """
        return self.prepare_data(chat, **kwargs)

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform Cloudflare response to ModelChatResponse.
        Uses shared response_mapping utilities.
        """
        return self.process_generate(raw)

    def transform_stream_chunk(
        self,
        raw: Any,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform Cloudflare streaming chunk to ChatCompletionModel.

        Args:
            raw: Raw chunk string from Cloudflare stream
            context: Optional context dict (not used for Cloudflare)

        Returns:
            ChatCompletionModel
        """
        return self.prepare_stream_response(raw)

    def process_generate(self, r: dict) -> ModelChatResponse:
        """Process Cloudflare response and convert to ModelChatResponse"""

        if r.get('success', True) is False:
            # The v4 envelope reports a failed run with ``success: false``
            # and an ``errors`` list; there is no answer to return.
            raise HttpError('Provider generation failed', response_content=json.dumps(r).encode(),
                            error_type='server')

        # Extract the result data
        result = r.get('result') or {}

        # Create usage model
        usage = usage_from_openai_payload({'usage': result.get('usage') or {}})

        # In JSON mode ``response`` is the parsed object, not a string.
        content = result.get('response', '')
        if isinstance(content, (dict, list)):
            content = json.dumps(content)

        # Build standardized response
        return build_response(
            id=f"cloudflare_{int(time.time() * 1000)}",
            model='cloudflare',  # Cloudflare doesn't provide model name in response
            content=content,
            # Workers AI documents no finish reason: a successful run is
            # reported as ``stop`` and native_finish_reason stays None.
            finish_reason='stop',
            usage=usage
        )

    @BaseChat.async_intercept_generate
    async def async_generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        json_data, headers = self.prepare_data(chat, **kwargs)
        async with AsyncHttpClient() as client:
            response = await client.post_json(url=self.url,
                                              data=json_data,
                                              headers=headers,
                                              timeout=kwargs.get('timeout', 30))
            return self.process_generate(response)

    @BaseChat.sync_intercept_generate
    def generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        data, headers = self.prepare_data(chat, **kwargs)
        with HttpClient() as client:
            response = client.post_json(url=self.url,
                                        data=data,
                                        headers=headers,
                                        timeout=kwargs.get('timeout', 30))
            return self.process_generate(response)

    def prepare_stream_response(self, event):
        payload = json.loads(event[5:].strip())
        usage = None
        if 'usage' in payload:
            usage = usage_from_openai_payload({'usage': payload['usage'] or {}})
        return build_stream_chunk(
            id='1',
            model=self.model,
            content=payload['response'],
            usage=usage
        )

    @BaseChat.sync_intercept_stream_generate
    def stream_generate(self, chat: ModelChat, **kwargs):
        data, headers = self.prepare_data(chat, stream=True, **kwargs)
        with HttpClient() as client:
            for event in client.stream_request("POST",
                                               url=self.url,
                                               data=data,
                                               headers=headers,
                                               timeout=kwargs.get('timeout', 30)):
                if event != '\n' and event and event != 'data: [DONE]':
                    yield self.prepare_stream_response(event)

    @BaseChat.async_intercept_stream_generate
    async def async_stream_generate(self, chat: ModelChat, **kwargs):
        json_data, headers = self.prepare_data(chat, **kwargs, stream=True)

        async with AsyncHttpClient() as client:
            async for event in client.post_stream(
                self.url,
                data=json_data,
                headers=headers,
                timeout=kwargs.get('timeout', 30)
            ):
                event = event.decode('utf-8').strip()
                if event != '\n' and event and event != 'data: [DONE]':
                    yield self.prepare_stream_response(event)
