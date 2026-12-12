from typing import Optional, Any, List, Dict

from pydantic import BaseModel, Field, model_validator

from magic_llm.model.ModelChatStream import ExtraContentSerialization, UsageModel, normalize_reasoning_fields


class FunctionCall(BaseModel):
    name: str
    arguments: str  # JSON string


class ToolCall(ExtraContentSerialization):
    id: Optional[str] = None
    type: Optional[str] = "function"
    provider_metadata: Optional[Dict[str, Any]] = Field(default=None, exclude=True)
    function: Optional[FunctionCall] = None
    #: Provider data sent back with the call (see ``ExtraContentSerialization``).
    extra_content: Optional[Dict[str, Any]] = None


class Message(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    refusal: Optional[str] = None
    annotations: Optional[List[Any]] = []
    #: The model's reasoning text, kept apart from ``content``; filled by every engine.
    reasoning_content: Optional[str] = None
    #: Provider-native fields, kept as sent.
    reasoning: Optional[str] = None
    reasoning_details: Optional[Any] = None

    @model_validator(mode='before')
    @classmethod
    def normalize_reasoning(cls, values: Any) -> Any:
        return normalize_reasoning_fields(values)


class Choice(BaseModel):
    index: int
    message: Message
    logprobs: Optional[Any] = None
    #: ``stop``, ``length``, ``tool_calls`` or ``content_filter`` (the OpenAI set).
    finish_reason: Optional[str] = None
    #: The reason exactly as the provider sent it, when it sent one.
    native_finish_reason: Optional[str] = None


class UsageDetails(BaseModel):
    cached_tokens: Optional[int] = 0
    audio_tokens: Optional[int] = 0
    reasoning_tokens: Optional[int] = 0
    accepted_prediction_tokens: Optional[int] = 0
    rejected_prediction_tokens: Optional[int] = 0
    cached_tokens_write: Optional[int] = 0
    provider_request_id: Optional[str] = None
    service_tier: Optional[str] = None
    usage_source: Optional[str] = 'provider'
    provider_extra: Optional[Dict[str, Any]] = None


class ModelChatResponse(BaseModel):
    id: str
    object: str
    created: float
    model: str
    choices: List[Choice]
    usage: Optional[UsageModel] = Field(default_factory=UsageModel)
    service_tier: Optional[str] = None
    provider_request_id: Optional[str] = None
    provider_extra: Optional[Dict[str, Any]] = None
    system_fingerprint: Optional[str] = None
    responses_output: Optional[List[Dict[str, Any]]] = Field(default=None, exclude=True)
    gemini_parts: Optional[List[Dict[str, Any]]] = Field(default=None, exclude=True)

    # Convenience properties to maintain backwards compatibility
    @property
    def content(self) -> Optional[str]:
        return self.choices[0].message.content if self.choices else None

    @property
    def reasoning_content(self) -> Optional[str]:
        return self.choices[0].message.reasoning_content if self.choices else None

    @property
    def role(self) -> str:
        return self.choices[0].message.role if self.choices else 'assistant'

    @property
    def tool_calls(self) -> Optional[List[ToolCall]]:
        return self.choices[0].message.tool_calls if self.choices else None

    @property
    def finish_reason(self) -> Optional[str]:
        return self.choices[0].finish_reason if self.choices else None
