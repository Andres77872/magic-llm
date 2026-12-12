import json
import time

from magic_llm.engine._usage_factory import build_usage_model
from magic_llm.engine.amazon_adapters.base_provider import AmazonBaseProvider
from magic_llm.engine.tooling import guard_tools_supported
from magic_llm.exception.ChatException import UnsupportedFeatureError
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.model.ModelChatStream import ChatCompletionModel
from magic_llm.util.response_mapping import (
    AMAZON_FINISH_REASON_MAP,
    finish_reason_pair,
    build_response,
    build_stream_chunk,
)


def _content_blocks(content) -> list:
    """Nova content blocks: text becomes ``{"text": ...}``; native blocks pass."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}]
    return [{"text": part.get('text') or ''} if isinstance(part, dict) and part.get('type') == 'text' else part
            for part in content]


def _usage(usage: dict):
    """Nova ``usage`` (Bedrock ``TokenUsage``), its ``totalTokens`` as reported.

    The whole object, cache counts included, stays in ``provider_usage``.
    """
    return build_usage_model(
        prompt_tokens=usage.get('inputTokens', 0),
        completion_tokens=usage.get('outputTokens', 0),
        total_tokens=usage.get('totalTokens'),
        provider_usage=usage or None,
    )


class ProviderAmazonNova(AmazonBaseProvider):
    """
    Provider for Amazon Bedrock Nova models.
    """
    supports_vision: bool = False

    def transform_request(self, chat: ModelChat, **kwargs) -> str:
        """
        Transform ModelChat to Nova request format.

        Args:
            chat: The chat model containing messages
            **kwargs: Additional parameters for the request

        Returns:
            A JSON string containing the request body

        Note: Nova vision input is disabled until OpenAI-style image_url parts
        are transformed into the native Bedrock Nova image schema and tested.
        """
        guard_tools_supported('Amazon Bedrock Nova', kwargs.get('tools'), kwargs.get('tool_choice'))
        self._validate_vision_support(chat)
        # Nova takes ``user`` and ``assistant`` turns in ``messages`` and the
        # system prompt as the top-level ``system`` list
        # (https://docs.aws.amazon.com/nova/latest/userguide/complete-request-schema.html).
        # Every system message, wherever it is, and ``developer`` (the newer
        # name of the same role) goes to ``system``, in order.
        system, messages = [], []
        for message in chat.get_messages():
            role = message.get('role')
            if role == 'tool' or message.get('tool_calls'):
                raise UnsupportedFeatureError(
                    'amazon', 'tool calls and tool results in the conversation',
                    'this Nova adapter sends no tools')
            if role not in ('system', 'developer', 'user', 'assistant'):
                raise UnsupportedFeatureError('amazon', f'messages with role {role!r}',
                                              'Nova takes user and assistant turns and a system prompt')
            parts = _content_blocks(message.get('content'))
            if role in ('system', 'developer'):
                system.extend(parts)
            else:
                messages.append({'role': role, 'content': parts})

        body = {
            "messages": messages,
            "inferenceConfig": {
                "max_new_tokens": kwargs.get('max_new_tokens', 4096),
                "temperature": kwargs.get('temperature', 1),
                "topP": kwargs.get('topP', 1)
            }
        }
        if system:
            body["system"] = system
        return json.dumps(body)

    def transform_response(self, r: dict) -> ModelChatResponse:
        """
        Transform Nova response to ModelChatResponse.

        Args:
            r: The response from the model

        Returns:
            A ModelChatResponse object
        """
        # Extract content and tool calls from Nova response
        output_message = r['output']['message']
        content_parts = []
        tool_calls = None

        for content_item in output_message['content']:
            if 'text' in content_item:
                content_parts.append(content_item['text'])

        # Combine text parts
        content = ''.join(content_parts) if content_parts else None

        # Map Nova stop reasons to OpenAI format using shared mapping
        finish_reason, native_finish_reason = finish_reason_pair(
            r.get('stopReason', 'end_turn'), AMAZON_FINISH_REASON_MAP)

        # Create usage model
        usage = _usage(r.get('usage') or {})

        # Build standardized response
        return build_response(
            id=f"nova_{int(time.time() * 1000)}",
            model='amazon.nova',
            content=content,
            role=output_message.get('role', 'assistant'),
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            usage=usage,
            native_finish_reason=native_finish_reason,
        )

    def transform_stream_chunk(self, event: dict) -> ChatCompletionModel:
        """
        Transform streaming event from Nova models to ChatCompletionModel.

        Args:
            event: The event from the streaming response

        Returns:
            A ChatCompletionModel containing the formatted event
        """
        content = event.get('contentBlockDelta', {}).get('delta', {}).get('text')
        stop_reason = event.get('messageStop', {}).get('stopReason')
        finish_reason, native_finish_reason = finish_reason_pair(stop_reason or None, AMAZON_FINISH_REASON_MAP)

        usage = None
        if c := event.get('metadata', {}).get('usage'):
            # The ``metadata`` event's usage, as reported
            # (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html).
            usage = _usage(c)

        return build_stream_chunk(
            id='1',
            model=self.model,
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            index=event.get('index', 0),
            native_finish_reason=native_finish_reason,
        )
