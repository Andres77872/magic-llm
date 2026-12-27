"""Request options the library changes because the provider documents a rejection.

Use the provider's documented alternative for incompatible settings. Each
change is reported:

* ``generate`` / ``async_generate``: ``response.provider_extra["request_adjustments"]``.
* ``stream_generate`` / ``async_stream_generate``: the first chunk's
  ``extras["request_adjustments"]``.
* An INFO log line naming the option, the model and the reason (no values).

Each entry is ``{"option", "requested", "sent", "reason"}``; ``requested`` and
``sent`` are the provider-format values the request would have carried and
the one it carried.

Forced tool use (Anthropic, checked 2026-12-27):

* Claude Opus and Sonnet 5.5 / 5.6, Fable and Mythos 5.1 / 5.2 reject
  ``tool_choice`` ``{"type": "any"}`` and ``{"type": "tool"}`` on every
  request with a 400; ``auto`` and ``none`` are accepted, and ``auto`` (with
  strict tools or structured outputs) is what Anthropic says to use instead
  (https://platform.claude.com/docs/en/api/errors#forced-tool-use-not-supported,
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use).
  OpenRouter passes the Chat Completions forms (``"required"``, a named
  function) through to the same 400 and gives the same advice
  (https://openrouter.ai/docs/cookbook/evaluate-and-optimize/model-migrations/claude-5-5).
* Manual extended thinking (``thinking: {"type": "enabled"}``) rejects the
  same two values on any model, with ``auto`` or ``none`` to use instead
  (https://platform.claude.com/docs/en/build-with-claude/thinking#thinking-with-tool-use).

``auto`` does not guarantee a tool call: check the response for one.
"""
from __future__ import annotations

import copy
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator

logger = logging.getLogger(__name__)

#: Key under ``provider_extra`` (responses) and ``extras`` (stream chunks).
REQUEST_ADJUSTMENTS = 'request_adjustments'

#: The model rejects forced tool use on every request.
MODEL_REJECTS_FORCED_TOOL_USE = 'model_rejects_forced_tool_use'
#: Manual extended thinking (``thinking.type == "enabled"``) rejects forced tool use.
EXTENDED_THINKING_REJECTS_FORCED_TOOL_USE = 'extended_thinking_rejects_forced_tool_use'

# First releases to drop forced choice. Carry the safer setting forward within
# each affected family until support is restored. Haiku still accepts it.
_AUTO_CHOICE_FROM = {'opus': (5, 5), 'sonnet': (5, 5), 'fable': (5, 1), 'mythos': (5, 1)}
# Both Anthropic's 5-6 and OpenRouter's 5.6. A dated snapshot of a major
# release (e.g. sonnet-5-20260630) has no minor version.
_CLAUDE_RELEASE = re.compile(
    r'claude-([a-z]+)-([0-9]+)(?:[.-]([0-9]+))?(?:-[a-z0-9-]+)?'
)


@dataclass(frozen=True)
class RequestAdjustment:
    option: str
    requested: Any
    sent: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {'option': self.option, 'requested': copy.deepcopy(self.requested),
                'sent': copy.deepcopy(self.sent), 'reason': self.reason}


_collected: ContextVar[list[RequestAdjustment] | None] = ContextVar('magic_llm_request_adjustments', default=None)


@contextmanager
def collect_request_adjustments() -> Iterator[list[RequestAdjustment]]:
    """Collect the adjustments made while building one request.

    Wrap only the call that builds the request body (no ``yield`` or
    ``await`` inside), then pass the list to :func:`annotate_response` or
    :func:`annotate_chunk`.
    """
    collected: list[RequestAdjustment] = []
    token = _collected.set(collected)
    try:
        yield collected
    finally:
        _collected.reset(token)


def _record(adjustment: RequestAdjustment, model: Any) -> None:
    logger.info('Request option %s changed for model %s: %s', adjustment.option, model, adjustment.reason)
    collected = _collected.get()
    if collected is not None:
        collected.append(adjustment)


def _entries(adjustments: list[RequestAdjustment] | None) -> list[dict[str, Any]] | None:
    return [adjustment.to_dict() for adjustment in adjustments] if adjustments else None


def annotate_response(response: Any, adjustments: list[RequestAdjustment] | None) -> Any:
    """Report *adjustments* in ``response.provider_extra``; return *response*."""
    entries = _entries(adjustments)
    if entries:
        response.provider_extra = {**(response.provider_extra or {}), REQUEST_ADJUSTMENTS: entries}
    return response


def annotate_chunk(chunk: Any, adjustments: list[RequestAdjustment] | None) -> Any:
    """Report *adjustments* in ``chunk.extras``; return *chunk*."""
    entries = _entries(adjustments)
    if entries:
        extras = chunk.extras if isinstance(chunk.extras, dict) else {}
        chunk.extras = {**extras, REQUEST_ADJUSTMENTS: entries}
    return chunk


def rejects_forced_tool_use(model: Any) -> bool:
    """Apply the forced-choice policy to versioned Claude IDs, leaving aliases alone."""
    if not isinstance(model, str):
        return False
    name = model.rsplit('/', 1)[-1].split(':', 1)[0].split('@', 1)[0].lower()
    release = _CLAUDE_RELEASE.fullmatch(name)
    if not release:
        return False
    family, major, minor = release.groups()
    threshold = _AUTO_CHOICE_FROM.get(family)
    if threshold is None:
        return False
    if minor and len(minor) == 8:  # YYYYMMDD snapshot
        minor = None
    return (int(major), int(minor or 0)) >= threshold


def _forced(choice: Any, wire: str) -> bool:
    if wire == 'anthropic':
        return isinstance(choice, dict) and choice.get('type') in ('any', 'tool')
    return choice in ('required', 'any') or (isinstance(choice, dict) and choice.get('type') == 'function')


def adapt_forced_tool_choice(data: dict[str, Any], *, wire: str) -> None:
    """Send ``auto`` where the request's model or thinking mode rejects a forced tool.

    *data* is the provider request body after tool mapping; *wire* is
    ``"anthropic"`` (Messages API) or ``"openai"`` (Chat Completions). Tools
    and their schemas are left as they are; only ``tool_choice`` changes.
    """
    choice = data.get('tool_choice')
    if not _forced(choice, wire):
        return
    model = data.get('model')
    if rejects_forced_tool_use(model):
        reason = MODEL_REJECTS_FORCED_TOOL_USE
    elif wire == 'anthropic' and isinstance(data.get('thinking'), dict) and data['thinking'].get('type') == 'enabled':
        reason = EXTENDED_THINKING_REJECTS_FORCED_TOOL_USE
    else:
        return
    sent: Any = {'type': 'auto'} if wire == 'anthropic' else 'auto'
    data['tool_choice'] = sent
    _record(RequestAdjustment('tool_choice', choice, sent, reason), model)


__all__ = [
    'EXTENDED_THINKING_REJECTS_FORCED_TOOL_USE',
    'MODEL_REJECTS_FORCED_TOOL_USE',
    'REQUEST_ADJUSTMENTS',
    'RequestAdjustment',
    'adapt_forced_tool_choice',
    'annotate_chunk',
    'annotate_response',
    'collect_request_adjustments',
    'rejects_forced_tool_use',
]
