# https://docs.anthropic.com/claude/reference/messages-streaming
import json
from magic_llm.util.request_privacy import protected_payload_summary
import copy
import logging
import os
import time
from typing import Dict, Any, Tuple, Optional

from magic_llm.engine.base_chat import BaseChat
from magic_llm.engine._usage_factory import usage_from_anthropic_usage
from magic_llm.engine.request_adjustments import (
    adapt_forced_tool_choice, annotate_chunk, annotate_response, collect_request_adjustments,
)
from magic_llm.engine.tooling import AnthropicStreamState, map_request_tools
from magic_llm.exception.ChatException import ChatException, ProviderProtocolError, RequestOptionsError
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.output_controls import OUTPUT_CONTROL_OPTIONS, anthropic_output_format, pop_output_controls

logger = logging.getLogger(__name__)
from magic_llm.model.ModelChatStream import (
    ChatCompletionModel,
    UsageModel,
    ChoiceModel,
    DeltaModel,
)
from magic_llm.util.http import AsyncHttpClient, HttpClient, HttpError
from magic_llm.util.response_mapping import (
    ANTHROPIC_FINISH_REASON_MAP,
    build_response,
    build_stream_chunk,
    build_tool_call,
    build_stream_tool_call,
    finish_reason_pair,
)


def _dump_payload(provider: "EngineAnthropic", data: dict) -> str:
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
        content = m.get("content", [])
        if role in {"assistant", "user"} and isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "tool_use":
                        last_tool_call_names.append(part.get("name", "?"))
                    if part.get("type") == "tool_result":
                        preview = (str(part.get("content", ""))[:120] + "...") if part.get("content") else "(empty)"
                        tool_results.append({"tool_use_id": part.get("tool_use_id", "?"), "content_preview": preview})
    summary["messages"] = {"total": len(msgs), "by_role": by_role}
    if last_tool_call_names:
        summary["last_assistant_tool_calls"] = last_tool_call_names
    if tool_results:
        summary["tool_results"] = tool_results[:5]
    summary["tool_choice"] = data.get("tool_choice")
    tools_raw = data.get("tools")
    if tools_raw:
        summary["tools"] = [
            {"name": t.get("name", "?"), "has_description": bool(t.get("description"))}
            for t in tools_raw
        ]
    return json.dumps(summary)


def _dump_payload_full(provider: "EngineAnthropic", data: dict) -> str:
    """Full payload dump for diagnosis. Single-line JSON with stable marker."""
    payload = {
        "marker": "MAGIC_LLM_DEBUG_PAYLOAD_FULL",
        "provider": provider.__class__.__name__,
        "model": data.get("model"),
        "base_url": getattr(provider, "base_url", None),
        "stream": data.get("stream", False),
        "tool_choice": data.get("tool_choice"),
        "max_tokens": data.get("max_tokens"),
        "system": data.get("system"),
        "messages": data.get("messages"),
        "tools": data.get("tools"),
    }
    return json.dumps(payload, default=str)


#: HTTP status the Messages API documents for each error ``type``; a stream
#: reports its failure as an ``error`` event after the 200.
ANTHROPIC_ERROR_STATUS = {
    'invalid_request_error': 400, 'authentication_error': 401, 'billing_error': 402,
    'permission_error': 403, 'not_found_error': 404, 'conflict_error': 409,
    'request_too_large': 413, 'rate_limit_error': 429, 'api_error': 500,
    'timeout_error': 504, 'overloaded_error': 529,
}

THINKING_BLOCKS = frozenset({'thinking', 'redacted_thinking'})

#: Roles sent as the top-level ``system`` prompt.
SYSTEM_ROLES = frozenset({'system', 'developer'})


def _system_text(message: dict) -> str:
    """A system message's text: a string, or its text parts in order."""
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) and part.get('type') == 'text'
                                         for part in content):
        return '\n\n'.join(part.get('text') or '' for part in content)
    raise RequestOptionsError(f"A {message.get('role')} message must be text: the Messages API "
                              'takes the system prompt as text')

#: ``ToolCall.provider_metadata`` key holding the native content blocks
#: (thinking, redacted_thinking, text) that came before that tool_use block.
#: With extended thinking, the assistant turn that called a tool must be sent
#: back with its thinking blocks complete, unmodified and in order.
REPLAY_KEY = 'anthropic_blocks'


def _replay_metadata(blocks: list[dict], thinking_seen: bool) -> dict | None:
    if thinking_seen and blocks:
        return {REPLAY_KEY: copy.deepcopy(blocks)}
    return None


def _finished_block(context: dict) -> dict | None:
    """A streamed thinking, redacted_thinking or text block, rebuilt from its deltas."""
    block = context.get('block', {})
    kind = block.get('type')
    if kind == 'thinking':
        return {'type': 'thinking', 'thinking': context['thinking'], 'signature': context['signature']}
    if kind == 'redacted_thinking':
        return copy.deepcopy(block)
    if kind == 'text':
        return {'type': 'text', 'text': context['text']}
    return None


def _tool_use_block(call: dict) -> dict:
    function = call['function']
    arguments = function.get('arguments', '{}')
    if isinstance(arguments, str):
        arguments = json.loads(arguments or '{}')
    return {'type': 'tool_use', 'id': call['id'], 'name': function['name'], 'input': arguments}


def _tool_turn_blocks(own_parts: list[dict], calls: list[dict]) -> list[dict]:
    """Content of an assistant message that called tools.

    Without replay metadata: the message's own parts, then one tool_use per
    call. With it: each call's preceding native blocks, then its tool_use,
    which reproduces the original turn. If the message text no longer starts
    with the recorded text, the thinking blocks are still sent unmodified and
    the message's own text takes the place of the recorded text blocks.
    """
    preceding = [(call.get('provider_metadata') or {}).get(REPLAY_KEY) or [] for call in calls]
    if not any(preceding):
        return own_parts + [_tool_use_block(call) for call in calls]
    recorded_text = ''.join(block.get('text', '') for blocks in preceding for block in blocks
                            if block.get('type') == 'text')
    own_text = ''.join(part.get('text', '') for part in own_parts if part.get('type') == 'text')
    keep_recorded = (all(part.get('type') == 'text' for part in own_parts)
                     and own_text.startswith(recorded_text))
    result: list[dict] = []
    for index, (call, blocks) in enumerate(zip(calls, preceding)):
        blocks = copy.deepcopy(blocks)
        if not keep_recorded:
            blocks = [block for block in blocks if block.get('type') in THINKING_BLOCKS]
            if index == 0:
                blocks += own_parts
        result.extend(blocks)
        result.append(_tool_use_block(call))
    if keep_recorded and own_text[len(recorded_text):]:
        result.append({'type': 'text', 'text': own_text[len(recorded_text):]})
    return result


class EngineAnthropic(BaseChat):
    engine = 'anthropic'

    def __init__(self,
                 api_key: str,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.base_url = 'https://api.anthropic.com/v1/messages'
        self.api_key = api_key

    def prepare_chunk(self, event: dict, idx, usage, state: AnthropicStreamState | None = None):
        state = state or AnthropicStreamState()
        if event['type'] == 'error':
            # A failure after the 200 arrives as an ``error`` event; its type
            # maps to the status the API documents for that error.
            error_type = (event.get('error') or {}).get('type')
            raise HttpError('Provider stream failed', status_code=ANTHROPIC_ERROR_STATUS.get(error_type),
                            response_content=json.dumps(event).encode())
        if event['type'] == 'message_start':
            idx = event['message']['id']
            state.raw_usage = dict(event['message'].get('usage') or {})
            usage = usage_from_anthropic_usage(state.raw_usage, provider_request_id=idx)
            return None, idx, usage

        # Map Anthropic stop_reason to OpenAI-style finish_reason and persist it
        finish_reason = event.get('delta', {}).get('stop_reason', None)
        if finish_reason:
            state.finish_reason, state.native_finish_reason = finish_reason_pair(
                finish_reason, ANTHROPIC_FINISH_REASON_MAP)

        # Debug helper (disabled to avoid noisy output)
        # print('event:', event)

        if event['type'] == 'message_delta':
            # "The token counts shown in the usage field of the message_delta
            # event are cumulative" and may update input and cache counts too
            # (https://platform.claude.com/docs/en/build-with-claude/streaming).
            # A null count leaves the earlier report in place.
            state.raw_usage = {**state.raw_usage, **{key: value for key, value in
                                                     (event.get('usage') or {}).items()
                                                     if value is not None}}
            reported = usage_from_anthropic_usage(state.raw_usage, provider_request_id=idx)
            if usage is None:
                usage = reported
            else:
                # Chunks already handed out share this object: update it.
                for name in type(reported).model_fields:
                    setattr(usage, name, getattr(reported, name))
            return None, idx, usage
        # Capture final stop reason if provided on message_stop events
        if event['type'] == 'message_stop':
            state.stopped = True
            sr = event.get('message', {}).get('stop_reason') or event.get('stop_reason')
            if sr:
                state.finish_reason, state.native_finish_reason = finish_reason_pair(
                    sr, ANTHROPIC_FINISH_REASON_MAP)
            return None, idx, usage
        # Track start/stop of content blocks to properly handle tool_use
        if event['type'] == 'content_block_start':
            # Save the content block context by its stream index
            # Example for tool use: {"type":"tool_use","id":"toolu_...","name":"get_weather","input":{}}
            block = event.get('content_block', {})
            state.active_blocks[event['index']] = {
                'block': block,
                'args': '',  # accumulate partial_json for tool_use
                'text': block.get('text') or '',
                'thinking': block.get('thinking') or '',
                'signature': block.get('signature') or '',
            }
            if block.get('type') == 'tool_use':
                call = build_stream_tool_call(id=block.get('id'), name=block.get('name'),
                    arguments=json.dumps(block['input']) if block.get('input') else '')
                call.index = event['index']
                state.thinking_seen = state.thinking_seen or any(
                    b.get('type') in THINKING_BLOCKS for b in state.pending_blocks)
                call.provider_metadata = _replay_metadata(state.pending_blocks, state.thinking_seen)
                state.pending_blocks = []
                return build_stream_chunk(id=idx, model=self.model, content='',
                    tool_calls=[call], usage=usage), idx, usage
            return None, idx, usage
        if event['type'] == 'content_block_stop':
            context = state.active_blocks.pop(event['index'], None) or {}
            finished = _finished_block(context)
            if finished is not None:
                state.pending_blocks.append(finished)
            return None, idx, usage
        if event['type'] == 'content_block_delta':
            d = event.get('delta', {})
            d_type = d.get('type')
            block_ctx = state.active_blocks.get(event['index'])

            if d_type == 'thinking_delta':
                piece = d.get('thinking') or ''
                if block_ctx is not None:
                    block_ctx['thinking'] += piece
                if not piece:
                    return None, idx, usage
                return build_stream_chunk(id=idx, model=self.model, content='', usage=usage,
                                          reasoning_content=piece), idx, usage
            if d_type == 'signature_delta':
                if block_ctx is not None:
                    block_ctx['signature'] += d.get('signature') or ''
                return None, idx, usage

            # Text delta (normal content)
            if 'text' in d:
                if block_ctx is not None:
                    block_ctx['text'] += d.get('text') or ''
                model = build_stream_chunk(
                    id=idx,
                    model=self.model,
                    content=d.get('text', ''),
                    finish_reason=finish_reason,
                    usage=usage
                )
                return model, idx, usage

            # Tool use JSON input streaming
            if d_type == 'input_json_delta':
                block_ctx = state.active_blocks.get(event['index'], {})
                block = block_ctx.get('block', {})
                if block.get('type') == 'tool_use':
                    # Append partial JSON chunk to accumulated args string
                    partial = d.get('partial_json', '') or ''
                    block_ctx['args'] = block_ctx.get('args', '') + partial
                    state.active_blocks[event['index']] = block_ctx

                    tool_call = build_stream_tool_call(
                        id=block.get('id'),
                        name=block.get('name'),
                        arguments=partial
                    )
                    tool_call.index = event['index']
                    model = build_stream_chunk(
                        id=idx,
                        model=self.model,
                        content='',
                        finish_reason=finish_reason,
                        tool_calls=[tool_call],
                        usage=usage
                    )
                    return model, idx, usage

            # Unknown delta type: ignore gracefully
            return None, idx, usage
        return None, idx, usage

    def prepare_data(self, chat: ModelChat, **kwargs):
        """
        Build the payload for Anthropic's *Messages* endpoint.

        • Keeps the first `system` message (preamble) separate.
        • Converts every message's `content` into the structure required by
          Anthropic:
              – plain strings  →  single text part
              – `image_url` parts
                    · data-URIs  →  in-line base-64     (source.type = base64)
                    · http/https →  referenced URL      (source.type = url)
          Other part types are passed through unchanged.
        • Adds `cache_control={"type": "ephemeral"}` to the text in the last
          three user turns.
        """
        # ------------------------------------------------------------------ #
        # HTTP headers
        # ------------------------------------------------------------------ #
        use_cache = kwargs.pop('use_cache', True)
        stream_mode = kwargs.pop('stream', False)
        structured_output, reasoning_config = pop_output_controls(kwargs, self.kwargs)

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "accept": "text/event-stream" if stream_mode else "application/json",
            "user-agent": "arz-magic-llm-engine",
            **self.headers,
        }

        if use_cache:
            headers["anthropic-beta"] = (
                "messages-2023-12-15,"
                "pdfs-2024-09-25,"
                "prompt-caching-2024-07-31"
            )
        else:
            headers["anthropic-beta"] = (
                "messages-2023-12-15,"
                "pdfs-2024-09-25"
            )

        # ------------------------------------------------------------------ #
        # Extract optional pre-amble (1st `system` message)
        # ------------------------------------------------------------------ #
        messages = copy.deepcopy(chat.get_messages())
        # The Messages API has no system turn inside ``messages``: every
        # system message, wherever it is, and ``developer`` (the newer name
        # of the same role) goes to the top-level ``system``, in order.
        system_parts = [_system_text(msg) for msg in messages if msg.get("role") in SYSTEM_ROLES]
        preamble = "\n\n".join(system_parts) if system_parts else None
        messages = [msg for msg in messages if msg.get("role") not in SYSTEM_ROLES]

        # ------------------------------------------------------------------ #
        # Normalise message contents
        # ------------------------------------------------------------------ #
        anthropic_chat: list[dict] = []

        for msg in messages:
            # ``content`` may be left out of an assistant message that calls tools.
            raw_content = msg.get("content")

            # ----- content is None (tool-call-only assistant message) ----- #
            if raw_content is None:
                # Assistant messages with only tool_calls have content=None:
                # their content is the tool_use blocks added below.
                parts = []

            # ----- simple string → single text part ----------------------- #
            elif isinstance(raw_content, str):
                parts = [{"type": "text", "text": raw_content}]

            # ----- list of parts ----------------------------------------- #
            else:
                parts = []
                for part in msg["content"]:
                    p_type = part.get("type")

                    # ----------------------------- text ------------------- #
                    if p_type == "text":
                        # strip helper keys that may be present
                        part.pop("image_url", None)
                        part.pop("document", None)
                        parts.append(part)

                    # ----------------------------- image ------------------ #
                    elif p_type == "image_url":
                        url: str = part["image_url"]["url"]

                        if url.startswith("data:"):
                            # data:<mime>;base64,<b64-data>
                            header, b64_data = url.split(",", 1)
                            media_type = header.split(";")[0][5:]
                            source = {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64_data,
                            }
                        else:
                            # http / https – let Anthropic fetch the image
                            source = {
                                "type": "url",
                                "url": url,
                            }

                        parts.append({"type": "image", "source": source})

                    # ------------------------ any other part ------------- #
                    else:
                        parts.append(part)

            calls = msg.get('tool_calls') or []
            if calls:
                parts = _tool_turn_blocks(parts, calls)
            # A text block must have at least one character
            # (https://platform.claude.com/docs/en/api/messages, TextBlockParam).
            parts = [part for part in parts if part.get('type') != 'text' or part.get('text')]
            role = msg['role']
            if role == 'tool':
                role = 'user'
                result_block = {'type': 'tool_result', 'tool_use_id': msg['tool_call_id'],
                                'is_error': bool(msg.get('is_error', False))}
                # ``content`` is optional on a tool_result; null is not a valid value.
                if raw_content is not None:
                    result_block['content'] = raw_content
                parts = [result_block]
            elif not parts:
                raise ChatException(
                    f'A {role} message has no content to send: Anthropic requires at least one '
                    'non-empty content block in every message',
                    error_code='EMPTY_MESSAGE_CONTENT')
            anthropic_chat.append({"role": role, "content": parts})

        # ------------------------------------------------------------------ #
        # Keep only the three most-recent *user* turns (with cache_control)
        # ------------------------------------------------------------------ #
        result: list[dict] = []
        user_turns_processed = 0

        for turn in reversed(anthropic_chat):
            if turn["role"] == "user" and user_turns_processed < 3 and use_cache:
                patched_parts = []
                for part in turn["content"]:
                    if part["type"] == "text":
                        patched_parts.append(
                            {
                                **part,
                                "cache_control": {"type": "ephemeral"},
                            }
                        )
                    else:
                        patched_parts.append(part)

                result.append({"role": "user", "content": patched_parts})
                user_turns_processed += 1
            else:
                result.append(turn)

        anthropic_chat = list(reversed(result))

        # ------------------------------------------------------------------ #
        # Final JSON body
        # ------------------------------------------------------------------ #
        # Support OpenAI-style functions/tools and tool_choice via unified mapper
        # Respect call-time overrides even when falsy (e.g., [], None)
        if 'tools' in kwargs:
            openai_tools = kwargs.pop('tools')
        else:
            openai_tools = self.kwargs.get('tools', None)
        if 'tool_choice' in kwargs:
            openai_tool_choice = kwargs.pop('tool_choice')
        else:
            openai_tool_choice = self.kwargs.get('tool_choice', None)

        engine_kwargs = {k: v for k, v in self.kwargs.items()
                         if k not in {'tools', 'tool_choice'} | OUTPUT_CONTROL_OPTIONS}
        data: dict = {
            'model': self.model,
            'messages': anthropic_chat,
            # init-time defaults first, call-time overrides second
            **engine_kwargs,
            **kwargs,
        }
        self._apply_output_controls(data, structured_output, reasoning_config)

        # Enable server-sent events when streaming
        if stream_mode:
            data['stream'] = True

        request_tools = map_request_tools('anthropic', openai_tools, openai_tool_choice)
        if request_tools.tools:
            data['tools'] = request_tools.tools
        if request_tools.tool_choice:
            data['tool_choice'] = request_tools.tool_choice
        adapt_forced_tool_choice(data, wire='anthropic')

        data.setdefault('max_tokens', 4096)
        data.pop('timeout', None)
        if preamble:
            data['system'] = preamble

        chat.validate_provider_payload(data)

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload(self, data)))

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD_FULL"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD_FULL %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload_full(self, data)))

        json_data = json.dumps(data).encode('utf-8')
        return json_data, headers

    @staticmethod
    def _apply_output_controls(data: dict, structured_output, reasoning_config) -> None:
        """Map the provider-neutral controls to Messages API fields.

        Structured output → ``output_config.format`` (json_schema). Effort →
        ``output_config.effort``; a token budget → ``thinking`` with type
        ``enabled``. Each replaces a native value for the same setting; a
        native schema next to ``structured_output`` is a conflict.
        """
        if structured_output is None and reasoning_config is None:
            return
        output_config = dict(data.get('output_config') or {})
        if structured_output is not None:
            if 'format' in output_config or data.get('output_format') is not None:
                raise RequestOptionsError(
                    'structured_output cannot be combined with output_config.format or output_format')
            output_config['format'] = anthropic_output_format(structured_output)
        if reasoning_config is not None:
            if reasoning_config.effort is not None:
                output_config['effort'] = reasoning_config.effort
            if reasoning_config.budget_tokens is not None:
                data['thinking'] = {**(data.get('thinking') or {}), 'type': 'enabled',
                                    'budget_tokens': reasoning_config.budget_tokens}
        if output_config:
            data['output_config'] = output_config

    # ═══════════════════════════════════════════════════════════════════
    # TRANSFORMATION METHODS
    # ═══════════════════════════════════════════════════════════════════

    def transform_request(
        self,
        chat: ModelChat,
        **kwargs
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to Anthropic request format.
        Alias for prepare_data for standardized interface.

        Note: Image support is built into this method. Anthropic supports
        both data URIs (base64) and HTTP/HTTPS URLs for images.
        """
        return self.prepare_data(chat, **kwargs)

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform Anthropic response to ModelChatResponse.
        Uses shared response_mapping utilities.
        """
        return self.process_generate(raw)

    def transform_stream_chunk(
        self,
        raw: Any,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform Anthropic streaming event to ChatCompletionModel.

        Args:
            raw: Raw chunk string from Anthropic stream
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

    def process_chunk(self, chunk: str, idx, usage, state: AnthropicStreamState | None = None):
        model, idx, usage = self.prepare_chunk(json.loads(chunk), idx, usage, state)
        return model, idx, usage

    def process_generate(self, claude_response: dict) -> ModelChatResponse:
        """Convert Claude API response to ModelChatResponse format"""

        # Claude returns content as an ordered list of blocks. Every text block
        # is part of the answer; thinking blocks are reasoning; redacted
        # thinking is opaque and only kept for replay.
        tool_calls = None
        texts: list[str] = []
        thoughts: list[str] = []
        preceding: list[dict] = []
        blocks = claude_response.get('content') or []
        thinking_seen = any(item.get('type') in THINKING_BLOCKS for item in blocks)

        for item in blocks:
            kind = item.get('type')
            if kind == 'tool_use':
                if tool_calls is None:
                    tool_calls = []
                tool_call = build_tool_call(
                    id=item['id'],
                    name=item['name'],
                    arguments=json.dumps(item['input'])  # Convert dict to JSON string
                )
                tool_call.provider_metadata = _replay_metadata(preceding, thinking_seen)
                preceding = []
                tool_calls.append(tool_call)
                continue
            if kind == 'text':
                texts.append(item.get('text', ''))
            elif kind == 'thinking':
                thoughts.append(item.get('thinking', ''))
            elif kind != 'redacted_thinking':
                continue
            preceding.append(item)

        content = ''.join(texts) if texts else None
        reasoning = ''.join(thoughts) or None

        # Map stop_reason to finish_reason using shared mapping
        finish_reason, native_finish_reason = finish_reason_pair(
            claude_response.get('stop_reason'), ANTHROPIC_FINISH_REASON_MAP)

        # Create usage model (include cache tokens for accurate accounting)
        usage_meta = claude_response['usage']
        usage = usage_from_anthropic_usage(
            usage_meta,
            provider_request_id=claude_response.get('id'),
            service_tier=claude_response.get('usage', {}).get('service_tier'),
        )

        # Build standardized response
        return build_response(
            id=claude_response['id'],
            model=claude_response['model'],
            content=content,
            role=claude_response['role'],
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            usage=usage,
            reasoning_content=reasoning,
            service_tier=claude_response['usage'].get('service_tier'),
            native_finish_reason=native_finish_reason,
        )

    @BaseChat.async_intercept_generate
    async def async_generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        with collect_request_adjustments() as adjustments:
            json_data, headers = self.prepare_data(chat, **kwargs)
        async with AsyncHttpClient() as client:
            response = await client.post_json(url=self.base_url,
                                              data=json_data,
                                              headers=headers,
                                              timeout=kwargs.get('timeout', 30))

            return annotate_response(self.process_generate(response), adjustments)

    @BaseChat.sync_intercept_generate
    def generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        with collect_request_adjustments() as adjustments:
            json_data, headers = self.prepare_data(chat, **kwargs)
        with HttpClient() as client:
            response = client.post_json(url=self.base_url,
                                        data=json_data,
                                        headers=headers,
                                        timeout=kwargs.get('timeout', 30))
            return annotate_response(self.process_generate(response), adjustments)

    @BaseChat.sync_intercept_stream_generate
    def stream_generate(self, chat: ModelChat, **kwargs):
        # Make the request and read the response.
        with collect_request_adjustments() as adjustments:
            json_data, headers = self.prepare_data(chat, stream=True, **kwargs)
        with HttpClient() as client:
            state = AnthropicStreamState()
            idx = None
            usage = None
            for chunk in client.stream_request("POST",
                                               self.base_url,
                                               data=json_data,
                                               headers=headers,
                                               timeout=kwargs.get('timeout', 30)):
                if chunk.startswith('data:'):
                    if c := self.process_chunk(chunk.removeprefix('data:').strip(), idx, usage, state):
                        idx = c[1]
                        usage = c[2]
                        if c[0]:
                            # Reported once, on the first chunk.
                            item, adjustments = annotate_chunk(c[0], adjustments), None
                            yield item
            if not state.stopped:
                # The event flow ends with message_stop
                # (https://platform.claude.com/docs/en/build-with-claude/streaming).
                raise ProviderProtocolError('Anthropic stream ended before message_stop')
            delta = DeltaModel(content='', role=None)
            choice = ChoiceModel(delta=delta, finish_reason=state.finish_reason, index=0,
                                 native_finish_reason=state.native_finish_reason)
            yield annotate_chunk(ChatCompletionModel(
                id=idx,
                choices=[choice],
                created=int(time.time()),
                model=self.model,
                object='chat.completion.chunk',
                usage=usage or UsageModel(),
            ), adjustments)

    @BaseChat.async_intercept_stream_generate
    async def async_stream_generate(self, chat: ModelChat, **kwargs):
        with collect_request_adjustments() as adjustments:
            json_data, headers = self.prepare_data(chat, stream=True, **kwargs)
        async with AsyncHttpClient() as client:
            state = AnthropicStreamState()
            idx = None
            usage = None
            async for chunk in client.post_stream(self.base_url,
                                                  data=json_data,
                                                  headers=headers,
                                                  timeout=kwargs.get('timeout', 30)):
                if chunk.startswith(b'data:'):
                    if c := self.process_chunk(chunk.removeprefix(b'data:').decode().strip(), idx, usage, state):
                        idx = c[1]
                        usage = c[2]
                        if c[0]:
                            # Reported once, on the first chunk.
                            item, adjustments = annotate_chunk(c[0], adjustments), None
                            yield item
            if not state.stopped:
                # The event flow ends with message_stop
                # (https://platform.claude.com/docs/en/build-with-claude/streaming).
                raise ProviderProtocolError('Anthropic stream ended before message_stop')
            delta = DeltaModel(content='', role=None)
            choice = ChoiceModel(delta=delta, finish_reason=state.finish_reason, index=0,
                                 native_finish_reason=state.native_finish_reason)
            yield annotate_chunk(ChatCompletionModel(
                id=idx,
                choices=[choice],
                created=int(time.time()),
                model=self.model,
                object='chat.completion.chunk',
                usage=usage or UsageModel(),
            ), adjustments)
