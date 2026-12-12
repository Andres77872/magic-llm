"""Shared utilities for response normalization across providers."""

import time
from typing import Any, Optional, List, Tuple

from magic_llm.model.ModelChatResponse import (
    ModelChatResponse, Choice, Message, ToolCall, FunctionCall
)
from magic_llm.model.ModelChatStream import (
    ChatCompletionModel, ChoiceModel, DeltaModel, UsageModel,
    ToolCall as StreamToolCall, FunctionCall as StreamFunctionCall
)

# ═══════════════════════════════════════════════════════════════════════
# FINISH REASON MAPPINGS
# ═══════════════════════════════════════════════════════════════════════

#: The finish reasons every engine reports (OpenAI Chat Completions). The
#: provider's own value is kept beside it as ``native_finish_reason``.
OPENAI_FINISH_REASONS = frozenset({'stop', 'length', 'tool_calls', 'content_filter'})

# https://platform.claude.com/docs/en/api/handling-stop-reasons (2026-12-11)
ANTHROPIC_FINISH_REASON_MAP = {
    'tool_use': 'tool_calls',
    'stop_sequence': 'stop',
    'max_tokens': 'length',
    'end_turn': 'stop',
    # The server-tool loop paused; send the response back to continue it.
    'pause_turn': 'stop',
    # "Safety classifiers return this stop reason as a normal HTTP 200".
    'refusal': 'content_filter',
    'model_context_window_exceeded': 'length',
}

# https://aistudio.google.com/api-reference/generate-content, FinishReason
# (2026-12-11). A candidate that calls functions also finishes with ``STOP``;
# the engines report ``tool_calls`` for it.
GOOGLE_FINISH_REASON_MAP = {
    'STOP': 'stop',
    'MAX_TOKENS': 'length',
    # The per-request token limit; the reply can be continued.
    'CONTINUATION': 'length',
    'SAFETY': 'content_filter',
    'RECITATION': 'content_filter',
    'LANGUAGE': 'content_filter',
    # Other documented reasons for content the API blocked and did not return.
    'BLOCKLIST': 'content_filter',
    'PROHIBITED_CONTENT': 'content_filter',
    'SPII': 'content_filter',
    'IMAGE_SAFETY': 'content_filter',
    'IMAGE_PROHIBITED_CONTENT': 'content_filter',
    'IMAGE_RECITATION': 'content_filter',
    'ESCALATION': 'content_filter',
    'PUP_LIMITED_DISABLED': 'content_filter',
    'OTHER': 'stop',
    'FINISH_REASON_UNSPECIFIED': None,
    # MALFORMED_FUNCTION_CALL, UNEXPECTED_TOOL_CALL, TOO_MANY_TOOL_CALLS and
    # the other documented values map to ``stop``; native_finish_reason
    # keeps which one it was.
}

# https://docs.cohere.com/v1/reference/chat (2026-12-11). ``ERROR`` and
# ``TIMEOUT`` are failures, raised by the engine (COHERE_FAILED_FINISH_REASONS).
COHERE_FINISH_REASON_MAP = {
    'COMPLETE': 'stop',
    'STOP_SEQUENCE': 'stop',
    'MAX_TOKENS': 'length',
    'ERROR_TOXIC': 'content_filter',
    'ERROR_LIMIT': 'length',
    'USER_CANCEL': 'stop'
}
COHERE_FAILED_FINISH_REASONS = {'ERROR': 'server', 'TIMEOUT': 'timeout'}

# Bedrock InvokeModel: Titan ``completionReason``
# (https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-text.html),
# Meta Llama ``stop_reason``
# (https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-meta.html),
# Nova ``stopReason`` (Converse-style values, not re-checked).
AMAZON_FINISH_REASON_MAP = {
    'end_turn': 'stop',
    'stop_sequence': 'stop',
    'max_tokens': 'length',
    'content_filtered': 'content_filter',
    'tool_use': 'tool_calls',
    'FINISH': 'stop',
    'FINISHED': 'stop',
    'STOP_CRITERIA_MET': 'stop',
    'LENGTH': 'length',
    'CONTENT_FILTERED': 'content_filter',
    'stop': 'stop',
    'length': 'length',
}

# OpenAI-compatible providers: values outside the OpenAI set.
OPENAI_COMPATIBLE_FINISH_REASON_MAP = {
    # OpenAI's deprecated value for a function call.
    'function_call': 'tool_calls',
    # Mistral (https://docs.mistral.ai/api/endpoint/chat).
    'model_length': 'length',
}
#: Values that say the generation failed or was interrupted. A reply that
#: ends this way is an error, never a finished answer: DeepSeek
#: ``insufficient_system_resource`` and ``aborted``
#: (https://api-docs.deepseek.com/api/create-chat-completion), Mistral and
#: OpenRouter ``error``.
OPENAI_COMPATIBLE_FAILED_FINISH_REASONS = frozenset({'error', 'insufficient_system_resource', 'aborted'})


def map_finish_reason(
    provider_reason: Optional[str],
    mapping: dict,
    default: str = 'stop'
) -> Optional[str]:
    """Map provider-specific finish reason to OpenAI format."""
    if provider_reason is None:
        return None
    return mapping.get(provider_reason, default)


def finish_reason_pair(native: Any, mapping: dict, default: Optional[str] = 'stop'
                       ) -> Tuple[Optional[str], Any]:
    """``(finish_reason, native_finish_reason)`` for a provider's reason.

    The first is in the OpenAI set: *mapping* first, a value already in the
    set as it is, anything else *default*. The second is *native* as sent.
    """
    if native is None:
        return None, None
    if native in mapping:
        return mapping[native], native
    if native in OPENAI_FINISH_REASONS:
        return native, native
    return default, native


def normalize_openai_choices(choices: Any) -> None:
    """Normalize ``finish_reason`` of Chat Completions choices in place.

    The provider's value moves to ``native_finish_reason`` unless the
    provider already sent one (OpenRouter does). A failure value raises an
    ``HttpError`` classified as unavailable.
    """
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        native = choice.get('finish_reason')
        if native is None:
            continue
        if native in OPENAI_COMPATIBLE_FAILED_FINISH_REASONS:
            from magic_llm.util.http import HttpError
            raise HttpError('Provider generation failed', error_type='server')
        choice['finish_reason'], native = finish_reason_pair(native, OPENAI_COMPATIBLE_FINISH_REASON_MAP)
        if choice.get('native_finish_reason') is None:
            choice['native_finish_reason'] = native


# ═══════════════════════════════════════════════════════════════════════
# RESPONSE BUILDERS
# ═══════════════════════════════════════════════════════════════════════

def build_response(
    id: str,
    model: str,
    content: Optional[str],
    role: str = 'assistant',
    finish_reason: Optional[str] = 'stop',
    tool_calls: Optional[List[ToolCall]] = None,
    usage: Optional[UsageModel] = None,
    reasoning_content: Optional[str] = None,
    native_finish_reason: Optional[str] = None,
    **extra
) -> ModelChatResponse:
    """Build a standardized ModelChatResponse."""

    message = Message(
        role=role,
        content=content,
        tool_calls=tool_calls,
        refusal=None,
        annotations=[],
        reasoning_content=reasoning_content,
    )

    choice = Choice(
        index=0,
        message=message,
        logprobs=extra.get('logprobs'),
        finish_reason=finish_reason,
        native_finish_reason=native_finish_reason,
    )

    return ModelChatResponse(
        id=id,
        object='chat.completion',
        created=int(time.time()),
        model=model,
        choices=[choice],
        usage=usage or UsageModel(),
        service_tier=extra.get('service_tier'),
        system_fingerprint=extra.get('system_fingerprint')
    )


def build_stream_chunk(
    id: str,
    model: str,
    content: Optional[str] = '',
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
    tool_calls: Optional[List[StreamToolCall]] = None,
    usage: Optional[UsageModel] = None,
    index: int = 0,
    reasoning_content: Optional[str] = None,
    native_finish_reason: Optional[str] = None,
) -> ChatCompletionModel:
    """Build a standardized ChatCompletionModel chunk."""

    delta = DeltaModel(
        content=content,
        role=role,
        tool_calls=tool_calls,
        refusal=None,
        annotations=[],
        reasoning_content=reasoning_content,
    )

    choice = ChoiceModel(
        index=index,
        delta=delta,
        finish_reason=finish_reason,
        native_finish_reason=native_finish_reason,
        logprobs=None
    )

    return ChatCompletionModel(
        id=id,
        object='chat.completion.chunk',
        created=int(time.time()),
        model=model,
        choices=[choice],
        usage=usage or UsageModel()
    )


def build_tool_call(
    id: str,
    name: str,
    arguments: str  # JSON string
) -> ToolCall:
    """Build a standardized ToolCall for non-streaming responses."""
    return ToolCall(
        id=id,
        type='function',
        function=FunctionCall(
            name=name,
            arguments=arguments
        )
    )


def build_stream_tool_call(
    id: str,
    name: Optional[str],
    arguments: str  # JSON string
) -> StreamToolCall:
    """Build a standardized ToolCall for streaming responses."""
    return StreamToolCall(
        id=id,
        type='function',
        function=StreamFunctionCall(
            name=name,
            arguments=arguments
        )
    )
