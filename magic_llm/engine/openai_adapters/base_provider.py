import json
from magic_llm.util.request_privacy import protected_payload_summary
from copy import deepcopy
import logging
import os
from abc import ABC
from typing import Dict, Tuple, Optional, Any

from magic_llm.engine.tooling import map_request_tools
from magic_llm.engine.request_adjustments import adapt_forced_tool_choice
from magic_llm.engine._usage_factory import usage_from_openai_payload
from magic_llm.exception.ChatException import (
    ChatException, ProviderProtocolError, RequestOptionsError, UnsupportedFeatureError,
)
from magic_llm.model import ModelChat, ModelChatResponse, ModelEmbeddingResponse
from magic_llm.output_controls import (
    ReasoningConfig, StructuredOutput, openai_response_format, pop_output_controls,
)
from magic_llm.model.ModelAudio import AudioSpeechRequest, AudioTranscriptionsRequest
from magic_llm.model.ModelChatStream import ChatCompletionModel
from magic_llm.util.http import AsyncHttpClient, HttpClient, HttpError
from magic_llm.util.response_mapping import normalize_openai_choices

logger = logging.getLogger(__name__)


def _dump_payload(provider: "OpenAiBaseProvider", data: dict) -> str:
    """Grep-friendly JSON blob: model, messages summary, tools, tool_choice, base_url."""
    summary = {
        "marker": "MAGIC_LLM_DEBUG_PAYLOAD",
        "provider": provider.__class__.__name__,
        "model": getattr(provider, "model", None),
        "base_url": getattr(provider, "base_url", None),
    }
    msgs = data.get("messages", [])
    by_role: dict[str, int] = {}
    last_tool_call_names: list[str] = []
    tool_results: list[dict] = []
    for m in msgs:
        role = m.get("role", "?")
        by_role[role] = by_role.get(role, 0) + 1
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                last_tool_call_names.append(fn.get("name", "?"))
        if role == "tool":
            content = m.get("content", "")
            preview = (str(content)[:120] + "...") if content else "(empty)"
            tool_results.append({"tool_call_id": m.get("tool_call_id", "?"), "content_preview": preview})
    summary["messages"] = {"total": len(msgs), "by_role": by_role}
    if last_tool_call_names:
        summary["last_assistant_tool_calls"] = last_tool_call_names
    if tool_results:
        summary["tool_results"] = tool_results[:5]
    summary["tool_choice"] = data.get("tool_choice")
    tools_raw = data.get("tools")
    if tools_raw:
        summary["tools"] = [
            {"name": t.get("name", t.get("function", {}).get("name", "?")),
             "has_description": bool(t.get("description") or t.get("function", {}).get("description"))}
            for t in tools_raw
        ]
    if data.get("stream"):
        summary["stream"] = True
    return json.dumps(summary)


def _dump_payload_full(provider: "OpenAiBaseProvider", data: dict) -> str:
    """Full payload dump for diagnosis. Single-line JSON with stable marker."""
    payload = {
        "marker": "MAGIC_LLM_DEBUG_PAYLOAD_FULL",
        "provider": provider.__class__.__name__,
        "model": data.get("model"),
        "base_url": getattr(provider, "base_url", None),
        "stream": data.get("stream", False),
        "tool_choice": data.get("tool_choice"),
        "messages": data.get("messages"),
        "tools": data.get("tools"),
    }
    return json.dumps(payload, default=str)


def _messages_for_wire(messages: list[dict]) -> list[dict]:
    """Keep UI/runtime tool metadata in history, never in provider requests."""
    result = deepcopy(messages)
    for message in result:
        message.pop("responses_output", None)
        message.pop("gemini_parts", None)
        if message.get("role") == "tool":
            for key in list(message):
                if key not in {"role", "content", "tool_call_id"}:
                    del message[key]
        elif message.get("role") == "assistant" and message.get("tool_calls"):
            message["tool_calls"] = [
                {key: value for key, value in call.items()
                 if key in {"id", "type", "function", "custom"}}
                for call in message["tool_calls"]
            ]
    return result


def _has_image_content(messages: list[dict]) -> bool:
    """Check if any message contains image content."""
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'image_url':
                    return True
    return False


class OpenAiBaseProvider(ABC):
    supports_vision: bool = False
    supports_tts_sync: bool = False
    supports_tts_async: bool = False
    supports_stt_sync: bool = False
    supports_stt_async: bool = False
    #: ``response_format`` with ``type: json_schema`` is the Chat Completions
    #: protocol's own schema mechanism. A provider whose documentation offers
    #: no schema support turns this off and says why.
    supports_structured_output: bool = True
    structured_output_unsupported_reason: Optional[str] = None
    #: Whether ``json_schema.strict`` is part of the provider's documented shape.
    structured_output_sends_strict: bool = True

    def __init__(self,
                 base_url: str,
                 api_key: str,
                 model: str | None = None,
                 headers: Dict[str, str] = None,
                 **kwargs):
        self.base_url = base_url
        self.api_key = api_key
        if headers:
            self.headers = headers
        else:
            self.headers = {}
        if 'user-agent' not in self.headers:
            self.headers['user-agent'] = 'arz-magic-llm-engine'
        if 'accept' not in self.headers:
            self.headers['accept'] = 'application/json'
        if 'Content-Type' not in self.headers:
            self.headers['Content-Type'] = 'application/json'
        if 'Authorization' not in self.headers:
            self.headers['Authorization'] = f'Bearer {api_key}'

        self.kwargs = kwargs
        self.model = model

    @property
    def provider_label(self) -> str:
        """Short provider name used in errors, e.g. ``deepseek``."""
        return type(self).__name__.removeprefix('Provider').lower() or 'openai'

    def apply_structured_output(self, data: Dict[str, Any], spec: StructuredOutput) -> None:
        """Set ``response_format`` for *spec*, or refuse when there is no mechanism."""
        if not self.supports_structured_output:
            raise UnsupportedFeatureError(self.provider_label, 'structured_output',
                                          self.structured_output_unsupported_reason)
        if data.get('response_format') is not None:
            raise RequestOptionsError('Pass either structured_output or response_format, not both')
        data['response_format'] = openai_response_format(
            spec, include_strict=self.structured_output_sends_strict)

    def apply_reasoning_config(self, data: Dict[str, Any], config: ReasoningConfig) -> None:
        """Set ``reasoning_effort``; Chat Completions has no token budget."""
        if config.budget_tokens is not None:
            raise UnsupportedFeatureError(self.provider_label, 'reasoning_config budget_tokens',
                                          'Chat Completions takes reasoning_effort, not a token budget')
        if config.effort is not None:
            data['reasoning_effort'] = config.effort
            if isinstance(data.get('reasoning'), dict):
                # The nested spelling (Responses, client defaults) must agree.
                data['reasoning'] = {**data['reasoning'], 'effort': config.effort}

    def apply_output_controls(self, data: Dict[str, Any]) -> None:
        """Map ``structured_output`` / ``reasoning_config`` out of *data* in place."""
        structured, reasoning = pop_output_controls(data)
        if structured is not None:
            self.apply_structured_output(data, structured)
        if reasoning is not None:
            self.apply_reasoning_config(data, reasoning)

    def prepare_data(self,
                     chat:
                     ModelChat,
                     **kwargs) -> Tuple[bytes, Dict[str, str]]:
        """
        Prepare the request data for OpenAI-compatible APIs.
        Alias for transform_request for backward compatibility.

        Note: Image handling is built into this method. OpenAI-compatible providers
        that support images will pass through the image_url content type.
        Providers that don't support images may need to override this method
        or handle the transformation in their specific implementation.
        """
        return self.transform_request(chat, **kwargs)

    def transform_request(self,
                          chat: ModelChat,
                          **kwargs) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to OpenAI-compatible request format.

        Args:
            chat: The input chat model
            **kwargs: Additional parameters (stream, tools, etc.)

        Returns:
            Tuple of (request_body_bytes, headers_dict)

        Raises:
            ChatException: If request contains images but provider doesn't support vision

        Note: Image support is provider-dependent. The base implementation
        passes through image_url content types. Providers that don't support
        images can override this method to filter or transform image content.
        """
        messages = _messages_for_wire(chat.get_messages())

        if _has_image_content(messages) and not self.supports_vision:
            raise ChatException(
                message=f"Provider '{self.__class__.__name__}' does not support image/vision inputs. "
                        f"Model '{self.model}' cannot process images. Remove images or use a vision-capable provider.",
                error_code='VISION_NOT_SUPPORTED'
            )

        for message in messages:
            if message['role'] == 'user' and isinstance(message['content'], list):
                for item in message['content']:
                    if item.get('type') == 'text':
                        item.pop('image_url', None)
                    if item.get('type') == 'image_url':
                        item.pop('text', None)
        data = {
            "model": self.model,
            "messages": messages,
            **self.kwargs,
            **kwargs,
        }
        if 'callback' in data:
            data.pop('callback')
        if 'fallback' in data:
            data.pop('fallback')
        # Transport controls must reach the HTTP client, never the model body.
        data.pop('timeout', None)
        self.apply_output_controls(data)
        if data.pop('json_output', False):
            if 'response_format' not in data:
                data['response_format'] = {"type": "json_object"}
        if data.pop('json_mode', False):
            if 'response_format' not in data:
                data['response_format'] = {"type": "json_object"}

        request_tools = map_request_tools('openai', data.get('tools'), data.get('tool_choice'))
        if request_tools.tools is not None:
            data['tools'] = request_tools.tools
        elif 'tools' in data:
            data.pop('tools')
        if request_tools.tool_choice is not None:
            data['tool_choice'] = request_tools.tool_choice
        elif 'tool_choice' in data:
            data.pop('tool_choice')
        # A Claude model served through this API (OpenRouter, a gateway)
        # rejects forced tool use the same way it does on the Messages API.
        adapt_forced_tool_choice(data, wire='openai')

        chat.validate_provider_payload(data)

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload(self, data)))

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD_FULL"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD_FULL %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload_full(self, data)))

        json_data = json.dumps(data).encode('utf-8')
        return json_data, self.headers

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform OpenAI API response to ModelChatResponse.
        OpenAI responses are already in the correct format.

        Args:
            raw: Raw response from OpenAI-compatible API

        Returns:
            Normalized ModelChatResponse
        """
        if raw.get('error'):
            raise HttpError('Provider response failed', response_content=json.dumps(raw).encode())
        normalized = dict(raw)
        normalized['choices'] = deepcopy(raw.get('choices'))
        normalize_openai_choices(normalized['choices'])
        if normalized.get('usage'):
            normalized['usage'] = usage_from_openai_payload(normalized)
        return ModelChatResponse(**normalized)

    def transform_embedding_response(self, raw: Dict[str, Any]) -> ModelEmbeddingResponse:
        """
        Transform embedding API response to ModelEmbeddingResponse.

        Embedding responses follow the OpenAI format across all providers:
        - object: "list"
        - data: list of {object, index, embedding}
        - model: model identifier
        - usage: optional token usage

        Args:
            raw: Raw dict from embedding API response

        Returns:
            Normalized ModelEmbeddingResponse
        """
        return ModelEmbeddingResponse(**raw)

    def transform_stream_chunk(
        self,
        raw: str,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform streaming chunk to ChatCompletionModel.
        Alias for process_chunk for backward compatibility.

        Args:
            raw: Raw chunk string from provider stream
            context: Optional context dict with 'id_generation' and 'last_chunk'

        Returns:
            Normalized ChatCompletionModel or None if chunk should be skipped
        """
        context = context or {}
        return self.process_chunk(
            raw,
            context.get('id_generation', ''),
            context.get('last_chunk')
        )

    def process_chunk(self,
                      chunk: str | dict,
                      id_generation: str = '',
                      last_chunk: ChatCompletionModel = None
                      ) -> ChatCompletionModel:
        if chunk.startswith('data: '):
            if '[DONE]' in chunk:
                return None
            chunk = json.loads(chunk[5:])
            if chunk.get('error'):
                raise HttpError('Provider stream failed', response_content=json.dumps(chunk).encode())
            if 'choices' not in chunk:
                raise ProviderProtocolError('Provider stream omitted choices')
            chunk['usage'] = usage_from_openai_payload(chunk) if chunk.get('usage') else {}
            normalize_openai_choices(chunk['choices'])
            if len(chunk['choices']) == 0:
                if not chunk['usage']:
                    return None
                # OpenAI sends include_usage totals after the final choice, in
                # a frame with choices=[]. Keep them visible to stream consumers
                # and callbacks while preserving their single-choice contract.
                # Never copy the prior delta: text/tool calls must not replay.
                previous_choice = (
                    last_chunk.choices[0]
                    if isinstance(last_chunk, ChatCompletionModel) and last_chunk.choices
                    else None
                )
                chunk['choices'] = [{
                    'index': previous_choice.index if previous_choice else 0,
                    'delta': {'content': ''},
                    'finish_reason': previous_choice.finish_reason if previous_choice else None,
                    'native_finish_reason': previous_choice.native_finish_reason if previous_choice else None,
                }]
            chunk = ChatCompletionModel(**chunk)
            return chunk
        else:
            if chunk.strip():
                if not chunk.endswith('[DONE]') and not chunk.lower().startswith(': ping'):
                    return ChatCompletionModel(**{
                        'id': '0',
                        'model': 'dummy',
                        'choices': [
                            {
                                'delta': {
                                    'content': chunk
                                }
                            }
                        ]
                    })

    def _unsupported_media(self, method: str, supported_alternative: Optional[str] = None) -> None:
        alternative = (
            f" Supported alternative: {supported_alternative}."
            if supported_alternative else
            " Use a provider/model with verified support for this media operation."
        )
        raise ChatException(
            message=(
                f"Provider '{self.__class__.__name__}' does not support media operation '{method}' "
                f"for model '{self.model}'.{alternative}"
            ),
            error_code='UNSUPPORTED_MEDIA_OPERATION',
        )

    def _transcription_response_decode_format(self, data: AudioTranscriptionsRequest) -> str:
        return 'json' if data.is_json_response_format else 'text'

    def _normalize_transcription_response(self, response: Any, response_format: str) -> Any:
        if response_format in {'text', 'srt', 'vtt'}:
            return response.decode('utf-8') if isinstance(response, bytes) else response

        if not isinstance(response, dict):
            return {'text': str(response)}

        normalized = dict(response)
        if 'text' not in normalized:
            for key in ('DisplayText', 'display_text', 'transcript', 'transcription'):
                if key in normalized:
                    normalized['text'] = normalized[key]
                    break
        return normalized

    def prepare_async_transcriptions(self, data: AudioTranscriptionsRequest):
        """Backward-compatible helper that now honors validated metadata."""
        import aiohttp

        metadata = data.resolve_upload_metadata(require_metadata=True)
        form_data = aiohttp.FormData()
        for name, value in data.transcription_fields(model=self.model).items():
            form_data.add_field(name, value)
        form_data.add_field(
            'file',
            data.file,
            filename=metadata.filename,
            content_type=metadata.content_type,
        )
        return form_data

    def prepare_json_transcriptions(self, data: AudioTranscriptionsRequest):
        return data.transcription_fields(model=self.model)

    def audio_speech(self, data: AudioSpeechRequest, **kwargs):
        if not self.supports_tts_sync:
            self._unsupported_media('audio_speech', 'async_audio_speech if this provider supports async TTS')
        self._unsupported_media('audio_speech')

    async def async_audio_speech(self, data: AudioSpeechRequest, **kwargs):
        if not self.supports_tts_async:
            self._unsupported_media('async_audio_speech', 'audio_speech if this provider supports sync TTS')
        self._unsupported_media('async_audio_speech')

    async def async_audio_transcriptions(self, data: AudioTranscriptionsRequest, **kwargs):
        if not self.supports_stt_async:
            self._unsupported_media('async_audio_transcriptions', 'use a provider with verified async STT support')
        metadata = data.resolve_upload_metadata(require_metadata=True)
        headers = {
            "Authorization": self.headers.get("Authorization")
        }
        async with AsyncHttpClient() as client:
            response = await client.post_multipart(
                url=self.base_url + '/audio/transcriptions',
                fields=data.transcription_fields(model=self.model),
                file_field='file',
                file_bytes=data.file,
                filename=metadata.filename,
                content_type=metadata.content_type,
                headers=headers,
                response_format=self._transcription_response_decode_format(data),
                timeout=kwargs.get('timeout', 30),
            )
            return self._normalize_transcription_response(response, data.response_format)

    def sync_audio_transcriptions(self, data: AudioTranscriptionsRequest, **kwargs):
        if not self.supports_stt_sync:
            self._unsupported_media('sync_audio_transcriptions', 'async_audio_transcriptions if this provider supports async STT')
        metadata = data.resolve_upload_metadata(require_metadata=True)
        headers = {
            "Authorization": self.headers.get("Authorization")
        }
        with HttpClient() as client:
            response = client.post_multipart(
                url=self.base_url + '/audio/transcriptions',
                fields=data.transcription_fields(model=self.model),
                file_field='file',
                file_bytes=data.file,
                filename=metadata.filename,
                content_type=metadata.content_type,
                headers=headers,
                response_format=self._transcription_response_decode_format(data),
                timeout=kwargs.get('timeout', 30),
            )
            return self._normalize_transcription_response(response, data.response_format)
