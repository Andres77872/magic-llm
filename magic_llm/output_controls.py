"""Provider-agnostic controls for the shape of a response and for reasoning.

Two keyword options work on every ``generate``, ``async_generate``,
``stream_generate`` and ``async_stream_generate`` call, and as engine
defaults passed to ``MagicLLM(...)``:

* ``structured_output=StructuredOutput(schema=..., name=..., strict=...)``
  asks the provider to answer with JSON that matches a JSON Schema, using the
  provider's own mechanism (``response_format`` on Chat Completions,
  ``text.format`` on Responses, ``output_config.format`` on Anthropic,
  ``generationConfig.responseFormat`` on Gemini, ``response_format`` with a
  ``schema`` on Cohere v1). A provider path without one raises
  :class:`UnsupportedFeatureError` before any request. Nothing falls back to
  a prompt instruction or to extracting JSON from text.
* ``reasoning_config=ReasoningConfig(effort=..., budget_tokens=...)`` sets
  the provider's own reasoning knob (``reasoning_effort``, OpenRouter
  ``reasoning``, Anthropic ``output_config.effort`` / ``thinking``, Gemini
  ``thinkingConfig``). Effort values are passed as the provider spells them
  (Gemini's ``thinkingLevel`` enum is sent upper case). Leaving it out sends
  nothing, so every provider default stays as it was.

:func:`validate_structured_output` checks a reply against the schema. It
does not retry; the caller decides what to do with a failure.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, best_match
from jsonschema.validators import validator_for

from magic_llm.exception.ChatException import (
    RequestOptionsError,
    StructuredOutputValidationError,
    UnsupportedFeatureError,
)

STRUCTURED_OUTPUT_OPTION = 'structured_output'
REASONING_OPTION = 'reasoning_config'
#: Library options that are mapped by each engine and never sent as they are.
OUTPUT_CONTROL_OPTIONS = frozenset({STRUCTURED_OUTPUT_OPTION, REASONING_OPTION})

# OpenAI's documented rule for ``json_schema.name`` (characters and a
# 64-character maximum); a longer or different name is rejected with a 400.
_OPENAI_SCHEMA_NAME = re.compile(r'[A-Za-z0-9_-]{1,64}')
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def _validator_class(schema: Mapping[str, Any]):
    return validator_for(schema, default=Draft202012Validator)


def _json_path(parts) -> str:
    path = '$'
    for part in parts:
        if isinstance(part, int):
            path += f'[{part}]'
        elif isinstance(part, str) and _IDENTIFIER.fullmatch(part):
            path += f'.{part}'
        else:
            path += '[' + json.dumps(str(part)) + ']'
    return path


def _schema_path(parts) -> str:
    return '/'.join(str(part) for part in parts) or '#'


@dataclass(frozen=True)
class StructuredOutput:
    """A JSON Schema the response must follow.

    ``name`` and ``strict`` are sent where the provider has them (OpenAI and
    compatible Chat Completions, Responses). Anthropic and Gemini constrain
    the output to the schema and take neither. ``description`` is sent where
    the provider accepts one.
    """

    schema: Mapping[str, Any]
    name: str = 'response'
    strict: bool = True
    description: str | None = None

    def __post_init__(self):
        if not isinstance(self.schema, Mapping):
            raise TypeError('structured_output schema must be a JSON Schema object (a mapping)')
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('structured_output name must be a non-empty string')
        if type(self.strict) is not bool:
            raise TypeError('structured_output strict must be a boolean')
        if self.description is not None and not isinstance(self.description, str):
            raise TypeError('structured_output description must be a string')
        schema = copy.deepcopy(dict(self.schema))
        try:
            _validator_class(schema).check_schema(schema)
        except SchemaError as error:
            raise ValueError(
                f'structured_output schema is not a valid JSON Schema at '
                f'{_schema_path(error.absolute_path)}: {error.message}') from None
        # Detach from the caller's object so a later change cannot alter
        # a request already built from it.
        object.__setattr__(self, 'schema', schema)

    @classmethod
    def coerce(cls, value: Any) -> 'StructuredOutput':
        """Accept a ``StructuredOutput`` or a mapping with the same keys."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value) - {'schema', 'name', 'strict', 'description'}
            if unknown or 'schema' not in value:
                raise RequestOptionsError(
                    "structured_output takes 'schema' and optional 'name', 'strict', 'description'")
            try:
                return cls(**value)
            except (TypeError, ValueError) as error:
                raise RequestOptionsError(str(error)) from None
        raise RequestOptionsError('structured_output must be a StructuredOutput or a mapping')

    def to_dict(self) -> dict[str, Any]:
        return {'name': self.name, 'schema': copy.deepcopy(self.schema), 'strict': self.strict,
                'description': self.description}


@dataclass(frozen=True)
class ReasoningConfig:
    """The provider's own request knob for reasoning.

    ``effort`` is passed as the provider spells it (for example ``low``,
    ``medium``, ``high``). ``budget_tokens`` is a reasoning token budget, for
    providers that take one. A field left as ``None`` sends nothing.
    """

    effort: str | None = None
    budget_tokens: int | None = None

    def __post_init__(self):
        if self.effort is not None and (not isinstance(self.effort, str) or not self.effort):
            raise ValueError('reasoning_config effort must be a non-empty string')
        if self.budget_tokens is not None and (type(self.budget_tokens) is not int or self.budget_tokens < 1):
            raise ValueError('reasoning_config budget_tokens must be a positive integer')

    @classmethod
    def coerce(cls, value: Any) -> 'ReasoningConfig':
        """Accept a ``ReasoningConfig`` or a mapping with the same keys."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            if set(value) - {'effort', 'budget_tokens'}:
                raise RequestOptionsError("reasoning_config takes 'effort' and 'budget_tokens'")
            try:
                return cls(**value)
            except (TypeError, ValueError) as error:
                raise RequestOptionsError(str(error)) from None
        raise RequestOptionsError('reasoning_config must be a ReasoningConfig or a mapping')

    def is_empty(self) -> bool:
        return self.effort is None and self.budget_tokens is None

    def to_dict(self) -> dict[str, Any]:
        return {'effort': self.effort, 'budget_tokens': self.budget_tokens}


def pop_output_controls(options: dict, defaults: Mapping[str, Any] | None = None):
    """Remove both controls from *options*; a call-time value beats *defaults*.

    *defaults* (engine-level options) is read, never changed. Returns
    ``(StructuredOutput | None, ReasoningConfig | None)``; an empty
    ``ReasoningConfig`` comes back as ``None``.
    """
    values = []
    for name in (STRUCTURED_OUTPUT_OPTION, REASONING_OPTION):
        if name in options:
            values.append(options.pop(name))
        else:
            values.append((defaults or {}).get(name))
    structured, reasoning = values
    structured = StructuredOutput.coerce(structured) if structured is not None else None
    reasoning = ReasoningConfig.coerce(reasoning) if reasoning is not None else None
    if reasoning is not None and reasoning.is_empty():
        reasoning = None
    return structured, reasoning


def reject_output_controls(provider: str, *sources: Mapping[str, Any] | None) -> None:
    """Fail for a provider path that has no mapping for either control.

    *sources* go from highest precedence (call-time options) to lowest
    (engine defaults): the first one that names a control decides, so a
    call-time ``None`` turns off an engine default.
    """
    for name in (STRUCTURED_OUTPUT_OPTION, REASONING_OPTION):
        source = next((source for source in sources if source and name in source), None)
        value = source[name] if source is not None else None
        if value is None:
            continue
        if name == REASONING_OPTION and ReasoningConfig.coerce(value).is_empty():
            continue
        raise UnsupportedFeatureError(provider, name)


def snapshot_option(value: Any) -> Any:
    """Plain-data form of a control, for request snapshots and logs."""
    if isinstance(value, (StructuredOutput, ReasoningConfig)):
        return value.to_dict()
    return value


# ─── Provider request shapes ──────────────────────────────────────────────


def openai_response_format(spec: StructuredOutput, *, include_strict: bool = True) -> dict[str, Any]:
    """Chat Completions ``response_format`` for a JSON Schema."""
    if not _OPENAI_SCHEMA_NAME.fullmatch(spec.name):
        raise RequestOptionsError(
            'structured_output name must use only letters, digits, underscores and dashes, '
            'at most 64 characters (the Chat Completions json_schema.name rule)')
    json_schema: dict[str, Any] = {'name': spec.name, 'schema': copy.deepcopy(spec.schema)}
    if include_strict:
        json_schema['strict'] = spec.strict
    if spec.description:
        json_schema['description'] = spec.description
    return {'type': 'json_schema', 'json_schema': json_schema}


def anthropic_output_format(spec: StructuredOutput) -> dict[str, Any]:
    """Anthropic Messages ``output_config.format``."""
    return {'type': 'json_schema', 'schema': copy.deepcopy(spec.schema)}


def gemini_text_response_format(spec: StructuredOutput) -> dict[str, Any]:
    """Gemini ``generationConfig.responseFormat.text``."""
    return {'mimeType': 'APPLICATION_JSON', 'schema': copy.deepcopy(spec.schema)}


def cohere_v1_response_format(spec: StructuredOutput) -> dict[str, Any]:
    """Cohere v1 Chat ``response_format``."""
    return {'type': 'json_object', 'schema': copy.deepcopy(spec.schema)}


def cloudflare_response_format(spec: StructuredOutput) -> dict[str, Any]:
    """Workers AI JSON mode ``response_format`` (the schema sits in ``json_schema``)."""
    return {'type': 'json_schema', 'json_schema': copy.deepcopy(spec.schema)}


# ─── Validation of a structured reply ─────────────────────────────────────


def _instance(value: Any) -> Any:
    if hasattr(value, 'choices'):
        choices = getattr(value, 'choices') or []
        message = getattr(choices[0], 'message', None) if choices else None
        if message is None:
            raise StructuredOutputValidationError('$', 'the response has no message')
        if getattr(message, 'refusal', None):
            raise StructuredOutputValidationError('$', 'the model refused to answer')
        value = getattr(message, 'content', None)
        if value is None:
            raise StructuredOutputValidationError('$', 'the response has no text content')
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode('utf-8')
        except UnicodeDecodeError:
            raise StructuredOutputValidationError('$', 'the response is not UTF-8 text') from None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as error:
            raise StructuredOutputValidationError(
                '$', f'not valid JSON ({error.msg} at line {error.lineno} column {error.colno})') from None
    return value


def _reason(error) -> str:
    if error.validator == 'required':
        # Names a property from the schema, not a value from the response.
        return error.message
    if error.validator == 'type':
        return f'expected type {error.validator_value!r}'
    return f"fails the '{error.validator}' rule"


def validate_structured_output(value: Any, schema: StructuredOutput | Mapping[str, Any]) -> Any:
    """Return the parsed reply, or raise :class:`StructuredOutputValidationError`.

    *value* is a response (``ModelChatResponse``: its text content is used),
    JSON text, or an already parsed value. *schema* is a ``StructuredOutput``
    or a JSON Schema mapping. The error carries ``json_path`` (``$`` for the
    whole document) and ``schema_path``.
    """
    if isinstance(schema, StructuredOutput):
        schema = schema.schema
    if not isinstance(schema, Mapping):
        raise TypeError('schema must be a StructuredOutput or a JSON Schema mapping')
    instance = _instance(value)
    validator = _validator_class(schema)(schema)
    error = best_match(validator.iter_errors(instance))
    if error is not None:
        raise StructuredOutputValidationError(
            _json_path(error.absolute_path), _reason(error),
            schema_path=_schema_path(error.absolute_schema_path),
            validator=str(error.validator), detail=error.message)
    return instance


__all__ = [
    'OUTPUT_CONTROL_OPTIONS',
    'ReasoningConfig',
    'StructuredOutput',
    'UnsupportedFeatureError',
    'StructuredOutputValidationError',
    'RequestOptionsError',
    'pop_output_controls',
    'reject_output_controls',
    'validate_structured_output',
]
