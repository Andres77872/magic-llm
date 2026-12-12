# https://docs.cohere.com/reference/chat
import json
import time
from typing import Dict, Any, Tuple, Optional

from magic_llm.engine.base_chat import BaseChat
from magic_llm.engine._usage_factory import usage_from_cohere_meta
from magic_llm.engine.tooling import guard_tools_supported
from magic_llm.exception.ChatException import (
    ChatException, ProviderProtocolError, RequestOptionsError, UnsupportedFeatureError,
)
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.output_controls import OUTPUT_CONTROL_OPTIONS, cohere_v1_response_format, pop_output_controls
from magic_llm.model.ModelChatStream import ChatCompletionModel, UsageModel, ChoiceModel, DeltaModel
from magic_llm.util.http import AsyncHttpClient, HttpClient, HttpError
from magic_llm.util.response_mapping import (
    COHERE_FAILED_FINISH_REASONS,
    COHERE_FINISH_REASON_MAP,
    build_response,
    build_stream_chunk,
    finish_reason_pair,
)


def _finish_reason(native):
    """``(finish_reason, native_finish_reason)``; a failed generation raises.

    ``ERROR`` and ``TIMEOUT`` (https://docs.cohere.com/v1/reference/chat)
    end a generation that did not finish: the reply is not an answer.
    """
    if native in COHERE_FAILED_FINISH_REASONS:
        raise HttpError('Provider generation failed', error_type=COHERE_FAILED_FINISH_REASONS[native])
    return finish_reason_pair(native, COHERE_FINISH_REASON_MAP)


#: v1 ``chat_history`` roles (https://docs.cohere.com/v1/reference/chat):
#: ``USER``, ``CHATBOT`` and ``SYSTEM``, each with a ``message``. A system
#: message anywhere in the conversation keeps its place as a ``SYSTEM`` entry;
#: ``developer`` is the newer name of the same role. ``TOOL`` entries carry
#: tool results, which this engine never sends (it sends no tools).
_HISTORY_ROLES = {'user': 'USER', 'assistant': 'CHATBOT', 'system': 'SYSTEM', 'developer': 'SYSTEM'}


def _text(message: dict) -> str:
    """A message's text: a string, or the text parts of a content list."""
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) and part.get('type') == 'text'
                                         for part in content):
        return '\n\n'.join(part.get('text') or '' for part in content)
    raise UnsupportedFeatureError(
        'cohere', f"{message.get('role')} message content other than text",
        'the v1 Chat API takes each message as one string')


def _v1_conversation(messages: list[dict]) -> tuple[str | None, list[dict], str]:
    """``(preamble, chat_history, message)`` for the v1 Chat API.

    A leading system (or developer) message is the ``preamble``; every other
    message keeps its place in ``chat_history``; the last message, a user
    turn, is ``message``. A conversation the API cannot take raises
    ``UnsupportedFeatureError`` before anything is sent.
    """
    messages = list(messages)
    preamble = None
    if messages and messages[0].get('role') in ('system', 'developer'):
        preamble = _text(messages.pop(0))
    if not messages or messages[-1].get('role') != 'user':
        raise UnsupportedFeatureError(
            'cohere', 'a conversation that does not end with a user message',
            'the v1 Chat API answers the user turn sent as `message`')
    for message in messages:
        if message.get('role') == 'tool' or message.get('tool_calls'):
            raise UnsupportedFeatureError(
                'cohere', 'tool calls and tool results in the conversation',
                'this engine sends no tools to the v1 Chat API')
        if message.get('role') not in _HISTORY_ROLES:
            raise UnsupportedFeatureError(
                'cohere', f"messages with role {message.get('role')!r}",
                'the v1 Chat API takes USER, CHATBOT and SYSTEM turns')
    message = _text(messages.pop())
    history = [{'role': _HISTORY_ROLES[item['role']], 'message': _text(item)} for item in messages]
    return preamble, history, message


class EngineCohere(BaseChat):
    engine = 'cohere'

    def __init__(self,
                 api_key: str,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.base_url = 'https://api.cohere.ai/v1/chat'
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
            # The v1 Chat API has no reasoning or thinking parameter.
            raise UnsupportedFeatureError('cohere', 'reasoning_config')
        if self._has_image_content(chat):
            raise ChatException(
                message=(
                    f"Provider 'Cohere' does not support image/vision inputs for model '{self.model}'. "
                    "Remove images or use a vision-capable provider."
                ),
                error_code='VISION_NOT_SUPPORTED',
            )
        guard_tools_supported(
            'Cohere',
            kwargs.get('tools', self.kwargs.get('tools')),
            kwargs.get('tool_choice', self.kwargs.get('tool_choice')),
        )
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}',
            'accept': 'application/json',
            'user-agent': 'arz-magic-llm-engine',
            **self.headers
        }
        preamble, chat_history, message = _v1_conversation(chat.get_messages())
        data = {
            "model": self.model,
            "chat_history": chat_history,
            "message": message,
            **({"preamble": preamble} if preamble is not None else {}),
            # Cohere's OFF: no chat history is dropped; a request over the
            # context limit fails with TooManyTokens instead of being cut
            # (https://docs.cohere.com/v1/reference/chat, prompt_truncation).
            # A caller may still pass another value.
            "prompt_truncation": 'OFF',
            # Engine defaults first, call-time values second: a call overrides.
            **{k: v for k, v in self.kwargs.items() if k not in OUTPUT_CONTROL_OPTIONS},
            **kwargs
        }
        data.pop('timeout', None)
        # Checked above: no tools are sent; an empty list or None is no option.
        data.pop('tools', None)
        data.pop('tool_choice', None)
        if structured_output is not None:
            if data.get('response_format') is not None:
                raise RequestOptionsError('structured_output cannot be combined with response_format')
            # v1 Chat: JSON mode with a schema is response_format json_object + schema.
            data['response_format'] = cohere_v1_response_format(structured_output)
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
        Transform ModelChat to Cohere request format.
        Alias for prepare_data for standardized interface.

        Note: Cohere does not support image inputs in the chat API.
        """
        return self.prepare_data(chat, **kwargs)

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform Cohere response to ModelChatResponse.
        Uses shared response_mapping utilities.
        """
        return self.process_generate(raw)

    def transform_stream_chunk(
        self,
        raw: Any,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform Cohere streaming chunk to ChatCompletionModel.

        Args:
            raw: Raw chunk string from Cohere stream
            context: Dict with 'idx' and 'usage' for stateful transformations

        Returns:
            ChatCompletionModel or None if chunk should be skipped
        """
        context = context or {}
        model, _, _ = self.process_chunk(
            raw,
            context.get('idx'),
            context.get('usage'),
            context.get('state'),
        )
        return model

    def process_generate(self, r: dict) -> ModelChatResponse:
        """Process Cohere response and convert to ModelChatResponse"""

        # Map Cohere finish reasons to OpenAI format using shared mapping
        finish_reason, native_finish_reason = _finish_reason(r.get('finish_reason', 'COMPLETE'))

        # Create usage model
        provider_request_id = r.get('response_id', r.get('generation_id', f"cohere_{int(time.time() * 1000)}"))
        usage = usage_from_cohere_meta(
            r['meta'],
            provider_request_id=provider_request_id,
        )

        # Build standardized response
        return build_response(
            id=provider_request_id,
            model='cohere',  # Cohere doesn't provide model name in response
            content=r.get('text', ''),
            finish_reason=finish_reason,
            usage=usage,
            native_finish_reason=native_finish_reason,
        )

    @BaseChat.async_intercept_generate
    async def async_generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        json_data, headers = self.prepare_data(chat, **kwargs)
        async with AsyncHttpClient() as client:
            response = await client.post_json(url=self.base_url,
                                              data=json_data,
                                              headers=headers,
                                              timeout=kwargs.get('timeout', 30))
            return self.process_generate(response)

    @BaseChat.sync_intercept_generate
    def generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        json_data, headers = self.prepare_data(chat, **kwargs)
        with HttpClient() as client:
            response = client.post_json(url=self.base_url,
                                        data=json_data,
                                        headers=headers,
                                        timeout=kwargs.get('timeout', 30))
            return self.process_generate(response)

    @BaseChat.sync_intercept_stream_generate
    def stream_generate(self, chat: ModelChat, **kwargs):
        json_data, headers = self.prepare_data(chat, stream=True, **kwargs)
        with HttpClient() as client:
            idx = None
            usage = None
            state: dict = {}
            for chunk in client.stream_request("POST",
                                               self.base_url,
                                               data=json_data,
                                               headers=headers,
                                               timeout=kwargs.get('timeout', 30)):
                if chunk:
                    if c := self.process_chunk(chunk.strip(), idx, usage, state):
                        idx = c[1]
                        usage = c[2]
                        if c[0]:
                            yield c[0]
            delta = DeltaModel(content='', role=None)
            choice = ChoiceModel(delta=delta, finish_reason=state.get('finish_reason'), index=0,
                                 native_finish_reason=state.get('native_finish_reason'))
            yield ChatCompletionModel(
                id=idx,
                choices=[choice],
                created=int(time.time()),
                model=self.model,
                object='chat.completion.chunk',
                usage=usage or UsageModel(),
            )

    @BaseChat.async_intercept_stream_generate
    async def async_stream_generate(self, chat: ModelChat, **kwargs):
        json_data, headers = self.prepare_data(chat, **kwargs, stream=True)

        async with AsyncHttpClient() as client:
            idx = None
            usage = None
            state: dict = {}
            async for chunk in client.post_stream(self.base_url,
                                                  data=json_data,
                                                  headers=headers,
                                                  timeout=kwargs.get('timeout', 30)):
                if chunk:
                    if c := self.process_chunk(chunk.decode().strip(), idx, usage, state):
                        idx = c[1]
                        usage = c[2]
                        if c[0]:
                            yield c[0]

            # Final chunk after the stream is complete
            delta = DeltaModel(content='', role=None)
            choice = ChoiceModel(delta=delta, finish_reason=state.get('finish_reason'), index=0,
                                 native_finish_reason=state.get('native_finish_reason'))
            yield ChatCompletionModel(
                id=idx,
                choices=[choice],
                created=int(time.time()),
                model=self.model,
                object='chat.completion.chunk',
                usage=usage or UsageModel(),
            )

    def process_chunk(self, chunk: str, idx, usage, state: dict | None = None):
        model, idx, usage = self.prepare_chunk(json.loads(chunk), idx, usage, state)
        return model, idx, usage

    def prepare_chunk(self, event: dict, idx, usage, state: dict | None = None):
        """One stream event. *state* is shared by the events of one stream
        and receives the finish reason from ``stream-end``.

        Only ``text-generation`` carries reply text
        (https://docs.cohere.com/v1/reference/chat-stream). The
        ``search-queries-generation``, ``search-results``,
        ``citation-generation`` and ``debug`` events and event types this
        version does not know are skipped;
        a tool-call event raises, since this engine sends no tools and a
        call it cannot return must not vanish.
        """
        state = {} if state is None else state
        event_type = event.get('event_type')
        if event_type == 'stream-start':
            idx = event['generation_id']
            return None, idx, usage
        if event_type == 'stream-end':
            native = event.get('finish_reason') or (event.get('response') or {}).get('finish_reason')
            state['finish_reason'], state['native_finish_reason'] = _finish_reason(native)
            usage = usage_from_cohere_meta(
                event['response']['meta'],
                provider_request_id=idx or event.get('generation_id'),
            )
            return None, idx, usage
        if event_type in ('tool-calls-generation', 'tool-calls-chunk'):
            raise ProviderProtocolError('Cohere stream sent a tool call for a request without tools')
        if event_type != 'text-generation':
            return None, idx, usage

        model = build_stream_chunk(
            id=idx,
            model=self.model,
            content=event['text'],
            usage=usage
        )
        return model, idx, usage
