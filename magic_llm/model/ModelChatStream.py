from typing import Optional, List, Any, Dict

from pydantic import BaseModel, Field, model_serializer, model_validator


def normalize_reasoning_fields(values: Any) -> Any:
    """Put a provider's reasoning text in ``reasoning_content``, never in ``content``.

    ``reasoning_content`` is the one field every engine fills. Providers that
    name it ``reasoning`` (OpenRouter, Groq, SambaNova, Together) are copied
    into it; ``reasoning`` and ``reasoning_details`` keep what the provider
    sent. Content sent as a list of chunks (Mistral: ``thinking`` and
    ``text`` chunks) is split: text chunks form ``content`` and thinking
    chunks ``reasoning_content``. Any other chunk type is refused rather than
    dropped.
    """
    if not isinstance(values, dict):
        return values
    content = values.get('content')
    if isinstance(content, list):
        values = dict(values)
        text, thinking = [], []
        for chunk in content:
            kind = chunk.get('type') if isinstance(chunk, dict) else None
            if kind == 'text':
                text.append(chunk.get('text') or '')
            elif kind == 'thinking':
                inner = chunk.get('thinking')
                if isinstance(inner, str):
                    thinking.append(inner)
                elif isinstance(inner, list):
                    for part in inner:
                        if not isinstance(part, dict) or part.get('type') != 'text':
                            raise ValueError('Unsupported part inside a thinking content chunk')
                        thinking.append(part.get('text') or '')
            else:
                raise ValueError(f'Unsupported content chunk type {kind!r} in a provider message')
        values['content'] = ''.join(text) if text else None
        if thinking and not values.get('reasoning_content'):
            values['reasoning_content'] = ''.join(thinking)
    reasoning = values.get('reasoning')
    if not values.get('reasoning_content') and isinstance(reasoning, str) and reasoning:
        values = dict(values)
        values['reasoning_content'] = reasoning
    return values


class FunctionCall(BaseModel):
    name: Optional[str] = None
    arguments: Optional[str] = None


class ExtraContentSerialization(BaseModel):
    """A tool call serializes ``extra_content`` only when it has one.

    ``extra_content`` is the provider data a caller sends back with the call,
    as the provider's OpenAI-compatible API places it: for Google,
    ``{"google": {"thought_signature": "<signature>"}}``. The caller keeps the
    tool call exactly as received (https://ai.google.dev/gemini-api/docs/thought-signatures).
    """

    @model_serializer(mode='wrap')
    def _omit_absent_extra_content(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get('extra_content') is None:
            data.pop('extra_content', None)
        return data


class ToolCall(ExtraContentSerialization):
    index: Optional[int] = None
    id: Optional[str] = None
    type: Optional[str] = "function"
    provider_metadata: Optional[Dict[str, Any]] = Field(default=None, exclude=True)
    function: Optional[FunctionCall] = None
    #: Provider data sent back with the call (see ``ExtraContentSerialization``).
    extra_content: Optional[Dict[str, Any]] = None


class DeltaModel(BaseModel):
    content: Optional[str] = ''
    role: Optional[str] = 'assistant'
    tool_calls: Optional[List[ToolCall]] = None
    refusal: Optional[str] = None
    annotations: Optional[List[Any]] = []
    #: The model's reasoning text for this delta; filled by every engine.
    reasoning_content: Optional[str] = None
    #: Provider-native fields, kept as sent.
    reasoning: Optional[str] = None
    reasoning_details: Optional[Any] = None

    @model_validator(mode='before')
    @classmethod
    def normalize_reasoning(cls, values: Any) -> Any:
        return normalize_reasoning_fields(values)


class ChoiceModel(BaseModel):
    index: Optional[int] = 0
    delta: Optional[DeltaModel] = DeltaModel()
    logprobs: Optional[Any] = None
    #: ``stop``, ``length``, ``tool_calls`` or ``content_filter`` (the OpenAI
    #: set), on the chunk that ends the choice; ``None`` before it.
    finish_reason: Optional[Any] = None
    #: The reason exactly as the provider sent it, when it sent one.
    native_finish_reason: Optional[Any] = None


class PromptTokensDetailsModel(BaseModel):
    cached_tokens: Optional[int] = 0
    audio_tokens: Optional[int] = 0


class CompletionsTokensDetailsModel(BaseModel):
    reasoning_tokens: Optional[int] = 0
    audio_tokens: Optional[int] = 0
    accepted_prediction_tokens: Optional[int] = 0
    rejected_prediction_tokens: Optional[int] = 0


class UsageModel(BaseModel):
    prompt_tokens: Optional[int] = 0
    completion_tokens: Optional[int] = 0
    #: The provider's total exactly as reported. When the provider reported
    #: no total, ``prompt_tokens + completion_tokens`` (see
    #: ``total_tokens_source``).
    total_tokens: Optional[int] = 0
    prompt_tokens_details: Optional[PromptTokensDetailsModel] = Field(default_factory=PromptTokensDetailsModel)
    completion_tokens_details: Optional[CompletionsTokensDetailsModel] = Field(default_factory=CompletionsTokensDetailsModel)
    cached_tokens_write: Optional[int] = 0
    provider_request_id: Optional[str] = None
    service_tier: Optional[str] = None
    usage_source: Optional[str] = 'provider'
    provider_extra: Optional[Dict[str, Any]] = None
    #: The usage object exactly as the provider reported it (for a stream,
    #: the provider's last report), untouched; ``None`` when it sent none.
    provider_usage: Optional[Dict[str, Any]] = None
    #: Where ``total_tokens`` came from: ``"provider"`` (reported, kept as
    #: is), ``"derived"`` (the provider reported no total; magic-llm added
    #: prompt and completion tokens) or ``None`` (no counts, or a usage the
    #: library did not build).
    total_tokens_source: Optional[str] = None
    attempt_index: Optional[int] = None
    attempt_status: Optional[str] = None
    ttft: Optional[float] = 0
    ttf: Optional[float] = 0
    tps: Optional[float] = 0


class ChatCompletionModel(BaseModel):
    id: str
    object: Optional[str] = 'chat.completion.chunk'
    created: Optional[float] = None
    model: str
    system_fingerprint: Optional[Any] = None
    choices: List[ChoiceModel]
    usage: Optional[UsageModel] = Field(default_factory=UsageModel)
    extras: Optional[Any] = None
    responses_output: Optional[List[Dict[str, Any]]] = Field(default=None, exclude=True)
    gemini_parts: Optional[List[Dict[str, Any]]] = Field(default=None, exclude=True)


class ChatMetaModel(BaseModel):
    TTFB: float = 0
    TTF: float
    TPS: float
    status: str = 'success'
