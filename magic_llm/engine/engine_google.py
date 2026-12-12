# https://cloud.google.com/vertex-ai/docs/generative-ai/model-reference/gemini?hl=es-419
import asyncio
import base64
import io
import json
from magic_llm.util.request_privacy import protected_payload_summary
import copy
import logging
import mimetypes
import os
import re
import time
import uuid
import wave
from typing import Dict, Any, Tuple, Optional
from urllib.parse import urlparse

from magic_llm.engine.base_chat import BaseChat
from magic_llm.engine._usage_factory import usage_from_google_usage
from magic_llm.engine.tooling import map_request_tools
from magic_llm.exception.ChatException import ProviderProtocolError, RequestOptionsError
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.model.ModelAudio import AudioSpeechRequest
from magic_llm.model.ModelChatStream import ChatCompletionModel
from magic_llm.output_controls import OUTPUT_CONTROL_OPTIONS, gemini_text_response_format, pop_output_controls
from magic_llm.util.http import AsyncHttpClient, HttpClient
from magic_llm.util.response_mapping import (
    GOOGLE_FINISH_REASON_MAP,
    finish_reason_pair,
    build_response,
    build_stream_chunk,
    build_tool_call,
    build_stream_tool_call,
)

logger = logging.getLogger(__name__)

#: Roles sent as ``systemInstruction``.
SYSTEM_ROLES = frozenset({'system', 'developer'})


def _dump_payload(provider: "EngineGoogle", data: dict) -> str:
    summary = {
        "marker": "MAGIC_LLM_DEBUG_PAYLOAD",
        "provider": provider.__class__.__name__,
        "model": getattr(provider, "model", None),
        "base_url": None,
    }
    contents = data.get("contents", [])
    by_role: dict[str, int] = {}
    last_fn_calls: list[str] = []
    fn_results: list[str] = []
    for c in contents:
        role = c.get("role", "?")
        by_role[role] = by_role.get(role, 0) + 1
        for part in c.get("parts", []):
            if isinstance(part, dict):
                if "functionCall" in part:
                    last_fn_calls.append(part["functionCall"].get("name", "?"))
                if "functionResponse" in part:
                    fn_results.append(part["functionResponse"].get("name", "?"))
    summary["messages"] = {"total": len(contents), "by_role": by_role}
    if last_fn_calls:
        summary["last_assistant_function_calls"] = last_fn_calls
    if fn_results:
        summary["tool_results"] = fn_results[:5]
    summary["tool_choice"] = data.get("toolConfig")
    tools_raw = data.get("tools")
    if tools_raw:
        flat = []
        for entry in tools_raw:
            for fd in entry.get("functionDeclarations") or []:
                flat.append({"name": fd.get("name", "?"), "has_description": bool(fd.get("description"))})
        summary["tools"] = flat
    return json.dumps(summary)


def _dump_payload_full(provider: "EngineGoogle", data: dict) -> str:
    """Full payload dump for diagnosis. Single-line JSON with stable marker."""
    payload = {
        "marker": "MAGIC_LLM_DEBUG_PAYLOAD_FULL",
        "provider": provider.__class__.__name__,
        "model": getattr(provider, "model", None),
        "base_url": None,
        "contents": data.get("contents"),
        "tools": data.get("tools"),
        "toolConfig": data.get("toolConfig"),
        "systemInstruction": data.get("systemInstruction"),
        "generationConfig": data.get("generationConfig"),
    }
    return json.dumps(payload, default=str)



#: Google's documented ``thoughtSignature`` for a function call Gemini did not
#: produce (history from another model, or a caller that kept no signature).
#: Gemini 3 answers HTTP 400 to a function call of the current turn sent
#: without a signature; this value takes its place
#: (https://ai.google.dev/gemini-api/docs/thought-signatures).
SKIP_THOUGHT_SIGNATURE_VALIDATION = 'context_engineering_is_the_way_to_go'


def _extra_content(part: dict) -> dict | None:
    """A function call part's signature as the call's ``extra_content`` (Google's OpenAI-compatible shape)."""
    signature = part.get('thoughtSignature')
    if isinstance(signature, str) and signature:
        return {'google': {'thought_signature': signature}}
    return None


def _wire_signature(call: dict) -> str | None:
    """The signature a caller sent back on a tool call: ``extra_content.google.thought_signature``."""
    extra = call.get('extra_content')
    google = extra.get('google') if isinstance(extra, dict) else None
    signature = google.get('thought_signature') if isinstance(google, dict) else None
    return signature if isinstance(signature, str) and signature else None


def _canonical_call_parts(message: dict) -> list[dict]:
    """The functionCall parts of an assistant message's tool calls.

    Per call: the native part kept in process (``provider_metadata``), else a
    part built from the call with the signature it came back with
    (``extra_content``). Gemini signs the first function call of each model
    step (parallel calls after it carry none), so when no call of the message
    is signed the first gets ``SKIP_THOUGHT_SIGNATURE_VALIDATION``.
    """
    parts = []
    signed = False
    for call in message.get('tool_calls') or []:
        metadata = call.get('provider_metadata') or {}
        native = metadata.get('gemini_part')
        if native is not None:
            part = copy.deepcopy(native)
            part['functionCall'].setdefault('id', call['id'])
            # The part Gemini sent, as sent: it is the model's own step.
            signed = True
        else:
            function = call['function']
            arguments = function.get('arguments', '{}')
            if isinstance(arguments, str):
                arguments = json.loads(arguments or '{}')
            part = {'functionCall': {'id': call['id'], 'name': function['name'], 'args': arguments}}
            signature = _wire_signature(call)
            if signature is not None:
                part['thoughtSignature'] = signature
                signed = True
        parts.append(part)
    if parts and not signed:
        parts[0]['thoughtSignature'] = SKIP_THOUGHT_SIGNATURE_VALIDATION
    return parts


def _canonical_result_part(message: dict, messages: list[dict]) -> dict:
    name = message.get('name')
    if not name:
        for item in messages:
            for call in item.get('tool_calls') or []:
                if call.get('id') == message['tool_call_id']:
                    name = call['function']['name']
    if not name:
        raise ValueError('Tool result has no matching named function call')
    return {'functionResponse': {'id': message['tool_call_id'], 'name': name,
        'response': {'error' if message.get('is_error') else 'output': message.get('content')}}}

class EngineGoogle(BaseChat):
    engine = 'google'
    DEFAULT_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta'
    _OPTION_ALIASES = {
        'top_p': 'topP',
        'top_k': 'topK',
        'max_tokens': 'maxOutputTokens',
        'max_completion_tokens': 'maxOutputTokens',
        'max_output_tokens': 'maxOutputTokens',
        'stop': 'stopSequences',
        'stop_sequences': 'stopSequences',
        'presence_penalty': 'presencePenalty',
        'frequency_penalty': 'frequencyPenalty',
        'candidate_count': 'candidateCount',
        'response_mime_type': 'responseMimeType',
        'response_schema': 'responseSchema',
        'response_json_schema': 'responseJsonSchema',
        'response_modalities': 'responseModalities',
        'thinking_config': 'thinkingConfig',
        'speech_config': 'speechConfig',
        'image_config': 'imageConfig',
        'media_resolution': 'mediaResolution',
        'safety_settings': 'safetySettings',
        'cached_content': 'cachedContent',
        'tool_config': 'toolConfig',
        'service_tier': 'serviceTier',
        'continuation_token': 'continuationToken',
    }
    _REQUEST_FIELDS = {'safetySettings', 'cachedContent', 'toolConfig', 'serviceTier',
                       'continuationToken', 'labels', 'store'}

    def __init__(self,
                 api_key: str,
                 base_url: Optional[str] = None,
                 timeout: Optional[float] = 30,
                 **kwargs) -> None:
        # AI Studio's native REST root is transport configuration, never a
        # GenerationConfig field. A bare host and a /models listing URL are
        # accepted too, matching the Google discovery adapter.
        base = (base_url or self.DEFAULT_BASE_URL).rstrip('/').removesuffix('/models')
        parsed = urlparse(base)
        if parsed.path.endswith('/openai') or '/openai/' in parsed.path:
            raise ValueError("Google's /openai endpoint requires engine='openai'; "
                             "engine='google' uses the native Gemini API base URL.")
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError('Google base_url must be an HTTP(S) API root without a query or fragment')
        if not parsed.path:
            base += '/v1beta'
        if kwargs.get('model'):
            kwargs['model'] = kwargs['model'].removeprefix('models/')
        super().__init__(**kwargs)
        self.base_url = base
        self.timeout = timeout
        self.url_stream = f'{base}/models/{self.model}:streamGenerateContent?alt=sse'
        self.url = f'{base}/models/{self.model}:generateContent'
        self.url_tts = f'{base}/models/gemini-2.5-flash-preview-tts:generateContent'
        self.api_key = api_key

    def _prepare_request_options(self, overrides: dict) -> dict:
        """Separate native request fields from generation and transport options."""
        options = {}
        # Normalize each layer before merging so a call-time alias can override
        # a native constructor default, and vice versa. Keep native extension
        # fields intact instead of maintaining a brittle generation allowlist.
        for source in (self.kwargs, overrides):
            options.update({self._OPTION_ALIASES.get(k, k): v for k, v in source.items()
                            if k not in {'base_url', 'timeout', 'tools', 'tool_choice'} | OUTPUT_CONTROL_OPTIONS})
        options = {k: v for k, v in options.items() if v is not None}
        # The shared schema is not a per-model capability list. Hosted Gemma
        # rejects penalties but keeps sampling controls, while recent Gemini
        # models use fixed sampling. Normalize generic UI defaults before I/O.
        omitted = self._unsupported_sampling_fields().intersection(options)
        for field in omitted:
            options.pop(field)
        if omitted:
            logger.debug('Omitting unsupported sampling options for %s: %s',
                         self.model, ', '.join(sorted(omitted)))
        request = {k: options.pop(k) for k in self._REQUEST_FIELDS if k in options}
        if isinstance(options.get('stopSequences'), str):
            options['stopSequences'] = [options['stopSequences']]
        request['generationConfig'] = options
        return request

    #: Native ``generationConfig`` fields that already ask for a JSON schema.
    _NATIVE_SCHEMA_FIELDS = ('responseMimeType', 'responseSchema', 'responseJsonSchema')

    @classmethod
    def _apply_output_controls(cls, data: dict, structured_output, reasoning_config) -> None:
        """Map the provider-neutral controls to ``generationConfig``.

        Structured output → ``responseFormat.text`` (``APPLICATION_JSON`` and
        the schema). Effort → ``thinkingConfig.thinkingLevel`` (the enum is
        upper case); a token budget → ``thinkingConfig.thinkingBudget``. The
        reasoning control replaces native level and budget values and keeps
        the other ``thinkingConfig`` fields, such as ``includeThoughts``.
        """
        config = data.setdefault('generationConfig', {})
        if structured_output is not None:
            response_format = dict(config.get('responseFormat') or {})
            native = [name for name in cls._NATIVE_SCHEMA_FIELDS if name in config]
            if native or 'text' in response_format:
                raise RequestOptionsError(
                    'structured_output cannot be combined with '
                    + ', '.join(native or ['responseFormat.text']))
            response_format['text'] = gemini_text_response_format(structured_output)
            config['responseFormat'] = response_format
        if reasoning_config is not None:
            thinking = {k: v for k, v in (config.get('thinkingConfig') or {}).items()
                        if k not in {'thinkingLevel', 'thinkingBudget'}}
            if reasoning_config.effort is not None:
                thinking['thinkingLevel'] = reasoning_config.effort.upper()
            if reasoning_config.budget_tokens is not None:
                thinking['thinkingBudget'] = reasoning_config.budget_tokens
            config['thinkingConfig'] = thinking

    @staticmethod
    def _candidate_or_block(payload: dict) -> tuple[dict | None, str | None]:
        """The first candidate, or the prompt's block reason when there is none.

        A blocked prompt comes back with no candidates and
        ``promptFeedback.blockReason`` set. No candidates and no reason is
        not a documented response.
        """
        candidates = payload.get('candidates') or []
        if candidates:
            return candidates[0], None
        block_reason = (payload.get('promptFeedback') or {}).get('blockReason')
        if block_reason:
            return None, block_reason
        raise ProviderProtocolError('Gemini response has no candidates and no prompt block reason')

    @staticmethod
    def _split_parts(parts: list[dict]) -> tuple[list[str], list[str]]:
        """Answer text and thought text of a candidate's parts, in order."""
        texts, thoughts = [], []
        for part in parts:
            if 'text' in part:
                (thoughts if part.get('thought') else texts).append(part['text'])
        return texts, thoughts

    def _unsupported_sampling_fields(self) -> set[str]:
        penalties = {'presencePenalty', 'frequencyPenalty'}
        if self._uses_fixed_sampling():
            return penalties | {'temperature', 'topP', 'topK'}
        if (self.model or '').lower().startswith('gemma-'):
            return penalties
        return set()

    def _uses_fixed_sampling(self) -> bool:
        """Model restrictions introduced with 3.6 Flash / 3.5 Flash-Lite."""
        model = (self.model or '').lower()
        # The latest Flash aliases use the new behavior. 3.5 Flash is also
        # redirected to 3.6 Flash by the API (see Google's deprecations page).
        if model in {'gemini-flash-latest', 'gemini-flash-lite-latest', 'gemini-3.5-flash'}:
            return True
        match = re.match(r'^gemini-(\d+)(?:\.(\d+))?-(.+)$', model)
        if match is None:
            return False
        version = (int(match[1]), int(match[2] or 0))
        return version >= (3, 6) or (version == (3, 5) and match[3].startswith('flash-lite'))

    def prepare_data_sync(self, chat: ModelChat, **kwargs):
        """
        Synchronous counterpart of `prepare_data` that in-lines remote images
        using the *HttpClient* helper (requests-based).

        A 5-MB size cap and a 5-second timeout are enforced for every download
        to minimise the risk of blocking the server for too long.

        Returns
        -------
        tuple[bytes, dict, dict]
            (json_bytes, http_headers, python_dict_payload)
        """
        # ------------------------ Tunables -------------------------------- #
        MAX_BYTES = 5 * 1024 * 1024  # hard cap per image
        TIMEOUT = 5  # seconds

        # Checked first, so an invalid control fails before any download.
        structured_output, reasoning_config = pop_output_controls(kwargs, self.kwargs)

        # ------------------------- Headers -------------------------------- #
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
            **self.headers,
        }

        # ------------------------- Messages ------------------------------- #
        messages = copy.deepcopy(chat.get_messages())

        preambles = []
        for message in messages:
            # Gemini has no system turn inside ``contents``: every system
            # message, wherever it is, and ``developer`` (the newer name of
            # the same role) goes to ``systemInstruction``, in order.
            if message.get("role") in SYSTEM_ROLES:
                content = message.get("content")
                if isinstance(content, str):
                    preambles.append(content)
                elif isinstance(content, list):
                    preambles.extend(part["text"] for part in content if isinstance(part, dict) and "text" in part)
        messages = [message for message in messages if message.get("role") not in SYSTEM_ROLES]
        preamble = "\n\n".join(preambles)

        # ------------------ Sync helpers ---------------------------------- #
        def _http_image_to_b64(url: str, client: HttpClient) -> tuple[str, str]:
            """
            Download an image (< MAX_BYTES) and return (mime_type, b64_str).
            """
            content = client.request("GET", url, timeout=TIMEOUT)
            if len(content) > MAX_BYTES:
                raise ValueError(f"Image from {url!r} exceeds {MAX_BYTES // 1024} KB")

            mime = mimetypes.guess_type(url)[0] or "application/octet-stream"
            return mime, base64.b64encode(content).decode("utf-8")

        def _convert_part(part: dict, client: HttpClient) -> dict:
            kind = part.get("type")

            # ---------- Text --------------------------------------------- #
            if kind == "text":
                return {"text": part["text"]}

            # ---------- Image -------------------------------------------- #
            if kind == "image_url":
                url: str = part["image_url"]["url"]

                # Already an inline data-URI
                if url.startswith("data:"):
                    mime, b64 = url.split(";")[0][5:], url.split(",")[1]
                    return {"inline_data": {"mime_type": mime, "data": b64}}

                # Remote HTTP/S ─ fetch & inline
                parsed = urlparse(url)
                if parsed.scheme in {"http", "https"}:
                    mime, b64 = _http_image_to_b64(url, client)
                    return {"inline_data": {"mime_type": mime, "data": b64}}

            # ---------- Already Gemini format (passthrough) -------------- #
            if "functionResponse" in part:
                return part
            if "functionCall" in part:
                return part
            if "inline_data" in part:
                return part
            if "executableCode" in part:
                return part
            if "code_execution_result" in part:
                return part

            raise ValueError(f"Unsupported part encountered: {part!r}")

        # ------------------------------------------------------------------ #
        # Convert every message to the Gemini "content" structure
        # ------------------------------------------------------------------ #
        with HttpClient() as client:
            api_contents: list[dict] = []
            for msg in messages:
                # ``content`` may be left out of an assistant message that calls tools.
                raw = msg.get("content")

                if isinstance(raw, str):
                    parts = [{"text": raw}]
                elif isinstance(raw, list):
                    parts = [_convert_part(p, client) for p in raw]
                elif raw is None:
                    # Assistant messages with only tool_calls have content=None
                    parts = [{"text": ""}]
                else:
                    raise ValueError(f"Unknown content type: {type(raw)!r}")

                native_parts = msg.get('gemini_parts')
                if native_parts is not None:
                    parts = copy.deepcopy(native_parts)
                else:
                    call_parts = _canonical_call_parts(msg)
                    if call_parts:
                        parts = ([] if raw is None else parts) + call_parts
                if msg['role'] == 'tool':
                    parts = [_canonical_result_part(msg, messages)]
                api_contents.append(
                    {
                        "role": "user" if msg["role"] == "tool" else msg["role"].replace("assistant", "model"),
                        "parts": parts,
                    }
                )

        # ----------------------- Final payload ---------------------------- #
        # Extract tools/tool_choice BEFORE building generationConfig (they are not JSON serializable)
        openai_tools = kwargs.pop('tools') if 'tools' in kwargs else self.kwargs.get('tools', None)
        openai_tool_choice = kwargs.pop('tool_choice') if 'tool_choice' in kwargs else self.kwargs.get('tool_choice',
                                                                                                       None)

        data: dict = {
            "contents": api_contents,
            **self._prepare_request_options(kwargs),
        }
        self._apply_output_controls(data, structured_output, reasoning_config)
        if preamble:
            data["systemInstruction"] = {"parts": [{"text": preamble}]}

        request_tools = map_request_tools('google', openai_tools, openai_tool_choice)
        if request_tools.tools:
            data["tools"] = request_tools.tools
        if request_tools.tool_choice:
            data["toolConfig"] = request_tools.tool_choice

        chat.validate_provider_payload(data)

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload(self, data)))

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD_FULL"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD_FULL %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload_full(self, data)))

        json_bytes = json.dumps(data).encode("utf-8")
        return json_bytes, headers, data

    async def prepare_data(self, chat: ModelChat, **kwargs):
        """
        Build the request body and headers for the Gemini API.

        Images referenced through HTTP/S URLs are downloaded asynchronously
        (5-MB cap, 5-second timeout) and then embedded as base-64 `inline_data`
        so the payload is 100 % self-contained.

        Returns
        -------
        tuple[bytes, dict, dict]
            (json_bytes, http_headers, python_dict_payload)
        """
        # ------------------------ Tunables -------------------------------- #
        MAX_BYTES = 5 * 1024 * 1024  # hard cap per image
        TIMEOUT = 5  # seconds

        # Checked first, so an invalid control fails before any download.
        structured_output, reasoning_config = pop_output_controls(kwargs, self.kwargs)

        # ------------------------- Headers -------------------------------- #
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
            **self.headers,
        }

        # ------------------------- Messages ------------------------------- #
        messages = copy.deepcopy(chat.get_messages())

        preambles = []
        for message in messages:
            # Gemini has no system turn inside ``contents``: every system
            # message, wherever it is, and ``developer`` (the newer name of
            # the same role) goes to ``systemInstruction``, in order.
            if message.get("role") in SYSTEM_ROLES:
                content = message.get("content")
                if isinstance(content, str):
                    preambles.append(content)
                elif isinstance(content, list):
                    preambles.extend(part["text"] for part in content if isinstance(part, dict) and "text" in part)
        messages = [message for message in messages if message.get("role") not in SYSTEM_ROLES]
        preamble = "\n\n".join(preambles)

        # ------------------ Async helpers --------------------------------- #
        async def _http_image_to_b64(url: str, client: AsyncHttpClient) -> tuple[str, str]:
            """
            Download an image (< MAX_BYTES) and return (mime_type, b64_str).
            """
            content = await client.request("GET", url, timeout=TIMEOUT)
            if len(content) > MAX_BYTES:
                raise ValueError(f"Image from {url!r} exceeds {MAX_BYTES // 1024} KB")

            mime = mimetypes.guess_type(url)[0] or "application/octet-stream"
            return mime, base64.b64encode(content).decode("utf-8")

        async def _convert_part(part: dict, client: AsyncHttpClient) -> dict:
            kind = part.get("type")

            # ---------- Text --------------------------------------------- #
            if kind == "text":
                return {"text": part["text"]}

            # ---------- Image -------------------------------------------- #
            if kind == "image_url":
                url: str = part["image_url"]["url"]

                # Already an inline data-URI
                if url.startswith("data:"):
                    mime, b64 = url.split(";")[0][5:], url.split(",")[1]
                    return {"inline_data": {"mime_type": mime, "data": b64}}

                # Remote HTTP/S ─ fetch & inline
                parsed = urlparse(url)
                if parsed.scheme in {"http", "https"}:
                    mime, b64 = await _http_image_to_b64(url, client)
                    return {"inline_data": {"mime_type": mime, "data": b64}}

            # ---------- Already Gemini format (passthrough) -------------- #
            if "functionResponse" in part:
                return part
            if "functionCall" in part:
                return part
            if "inline_data" in part:
                return part
            if "executableCode" in part:
                return part
            if "code_execution_result" in part:
                return part

            raise ValueError(f"Unsupported part encountered: {part!r}")

        # ------------------------------------------------------------------ #
        # Convert every message to the Gemini "content" structure
        # ------------------------------------------------------------------ #
        async with AsyncHttpClient() as client:
            api_contents: list[dict] = []
            for msg in messages:
                # ``content`` may be left out of an assistant message that calls tools.
                raw = msg.get("content")

                if isinstance(raw, str):
                    parts = [{"text": raw}]
                elif isinstance(raw, list):
                    parts_tasks = [_convert_part(p, client) for p in raw]
                    parts = await asyncio.gather(*parts_tasks)
                elif raw is None:
                    # Assistant messages with only tool_calls have content=None
                    parts = [{"text": ""}]
                else:
                    raise ValueError(f"Unknown content type: {type(raw)!r}")

                native_parts = msg.get('gemini_parts')
                if native_parts is not None:
                    parts = copy.deepcopy(native_parts)
                else:
                    call_parts = _canonical_call_parts(msg)
                    if call_parts:
                        parts = ([] if raw is None else parts) + call_parts
                if msg['role'] == 'tool':
                    parts = [_canonical_result_part(msg, messages)]
                api_contents.append(
                    {
                        "role": "user" if msg["role"] == "tool" else msg["role"].replace("assistant", "model"),
                        "parts": parts,
                    }
                )

        # ----------------------- Final payload ---------------------------- #
        # Extract tools/tool_choice BEFORE building generationConfig (they are not JSON serializable)
        openai_tools = kwargs.pop('tools') if 'tools' in kwargs else self.kwargs.get('tools', None)
        openai_tool_choice = kwargs.pop('tool_choice') if 'tool_choice' in kwargs else self.kwargs.get('tool_choice',
                                                                                                       None)

        data: dict = {
            "contents": api_contents,
            **self._prepare_request_options(kwargs),
        }
        self._apply_output_controls(data, structured_output, reasoning_config)
        if preamble:
            data["systemInstruction"] = {"parts": [{"text": preamble}]}

        request_tools = map_request_tools('google', openai_tools, openai_tool_choice)
        if request_tools.tools:
            data["tools"] = request_tools.tools
        if request_tools.tool_choice:
            data["toolConfig"] = request_tools.tool_choice

        chat.validate_provider_payload(data)

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload(self, data)))

        if os.environ.get("MAGIC_LLM_DEBUG_PAYLOAD_FULL"):
            logger.info("MAGIC_LLM_DEBUG_PAYLOAD_FULL %s", (protected_payload_summary(self, data) if chat.complete_context_required else _dump_payload_full(self, data)))

        json_bytes = json.dumps(data).encode("utf-8")
        return json_bytes, headers, data

    # ═══════════════════════════════════════════════════════════════════
    # TRANSFORMATION METHODS
    # ═══════════════════════════════════════════════════════════════════

    def transform_request(
        self,
        chat: ModelChat,
        **kwargs
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to Google Gemini request format.
        Note: This is a sync wrapper around prepare_data_sync.

        Image support: Google Gemini requires images to be inlined as base64.
        Remote images (HTTP/HTTPS) are automatically downloaded and embedded.
        """
        json_bytes, headers, _ = self.prepare_data_sync(chat, **kwargs)
        return json_bytes, headers

    async def async_transform_request(
        self,
        chat: ModelChat,
        **kwargs
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to Google Gemini request format (async version).
        Uses async HTTP client for downloading remote images.

        Image support: Google Gemini requires images to be inlined as base64.
        Remote images (HTTP/HTTPS) are automatically downloaded and embedded.
        """
        json_bytes, headers, _ = await self.prepare_data(chat, **kwargs)
        return json_bytes, headers

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform Google Gemini response to ModelChatResponse.
        Uses shared response_mapping utilities.
        """
        return self.process_generate(raw)

    def transform_stream_chunk(
        self,
        raw: Any,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform Google Gemini streaming chunk to ChatCompletionModel.

        Args:
            raw: Raw chunk string from Gemini stream
            context: Optional dict shared by the chunks of one stream; it
                records whether a function call has been seen.

        Returns:
            ChatCompletionModel
        """
        return self.prepare_stream_response(raw, context)

    def process_generate(self, gemini_response: dict) -> ModelChatResponse:
        """Convert Gemini API response to ModelChatResponse format"""

        response_id = gemini_response.get('responseId', f"gemini_{int(time.time() * 1000)}")
        usage = usage_from_google_usage(
            gemini_response.get('usageMetadata') or {},
            provider_request_id=response_id,
        )
        candidate, block_reason = self._candidate_or_block(gemini_response)
        if candidate is None:
            response = build_response(id=response_id, model=gemini_response.get('modelVersion', 'gemini'),
                                      content=None, finish_reason='content_filter', usage=usage)
            response.provider_extra = {'prompt_block_reason': block_reason}
            return response

        # A candidate stopped by a safety filter can have no content at all.
        parts = (candidate.get('content') or {}).get('parts') or []
        content_parts, thought_parts = self._split_parts(parts)
        tool_calls = None

        for part in parts:
            if 'functionCall' in part:
                # Function/tool call
                func_call = part['functionCall']

                # Handle missing name field — skip with warning
                func_name = func_call.get('name')
                if not func_name:
                    logger.warning(
                        "Gemini functionCall part missing 'name' field, skipping: %s",
                        func_call,
                    )
                    continue

                if tool_calls is None:
                    tool_calls = []

                # Capture native id when available, fallback to synthetic ID
                call_id = func_call.get('id') or f"call_{len(tool_calls)}_{uuid.uuid4().hex}"

                tool_call = build_tool_call(
                    id=call_id,
                    name=func_name,
                    arguments=json.dumps(func_call.get('args', {}))
                )
                tool_call.provider_metadata = {"gemini_part": copy.deepcopy(part)}
                tool_call.extra_content = _extra_content(part)
                tool_calls.append(tool_call)

        # Combine text parts if any
        content = ''.join(content_parts) if content_parts else None

        finish_reason, native_finish_reason = self._finish_reason(
            candidate.get('finishReason', 'STOP'), bool(tool_calls))

        # Keep complete opaque native parts for exact continuation replay.
        response = build_response(
            id=response_id,
            model=gemini_response.get('modelVersion', 'gemini'),
            content=content,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            usage=usage,
            reasoning_content=''.join(thought_parts) or None,
            logprobs=candidate.get('avgLogprobs'),
            native_finish_reason=native_finish_reason,
        )
        response.gemini_parts = copy.deepcopy(parts) if parts else None
        return response

    @BaseChat.async_intercept_generate
    async def async_generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        json_data, headers, data = await self.prepare_data(chat, **kwargs)
        async with AsyncHttpClient() as client:
            response = await client.post_json(url=self.url,
                                              data=json_data,
                                              headers=headers,
                                              timeout=kwargs.get('timeout', self.timeout))
            return self.process_generate(response)

    @BaseChat.sync_intercept_generate
    def generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        json_data, headers, data = self.prepare_data_sync(chat, **kwargs)
        with HttpClient() as client:
            response = client.post_json(url=self.url,
                                        data=json_data,
                                        headers=headers,
                                        timeout=kwargs.get('timeout', self.timeout))
            return self.process_generate(response)

    @staticmethod
    def _finish_reason(native, called_functions: bool):
        """``(finish_reason, native_finish_reason)`` for a candidate.

        Gemini finishes a candidate that calls functions with ``STOP``
        (https://aistudio.google.com/api-reference/generate-content,
        FinishReason has no value for it); it is reported as ``tool_calls``.
        """
        finish_reason, native = finish_reason_pair(native, GOOGLE_FINISH_REASON_MAP)
        if called_functions and finish_reason == 'stop' and native == 'STOP':
            finish_reason = 'tool_calls'
        return finish_reason, native

    def prepare_stream_response(self, chunk, context: Optional[Dict] = None):
        """One stream chunk. *context* is shared by the chunks of one stream."""
        context = {} if context is None else context
        payload = json.loads(chunk.strip()[5:].strip())
        # usageMetadata is optional on a chunk; without it the chunk reports
        # no usage rather than zeros.
        usage = None
        if payload.get('usageMetadata') is not None:
            usage = usage_from_google_usage(
                payload['usageMetadata'],
                provider_request_id=payload.get('responseId'),
            )

        candidate, block_reason = self._candidate_or_block(payload)
        if candidate is None:
            response = build_stream_chunk(id=payload.get('responseId') or '1', model=self.model, content='',
                                          role='assistant', finish_reason='content_filter', usage=usage)
            response.extras = {'prompt_block_reason': block_reason}
            return response
        parts = (candidate.get('content') or {}).get('parts') or []

        # Extract text, thoughts and tool calls from all parts
        texts, thoughts = self._split_parts(parts)
        tool_calls = None

        for part in parts:
            if 'functionCall' in part:
                # AI Studio: full functionCall arrives atomically (no partial args)
                func_call = part['functionCall']
                func_name = func_call.get('name')
                if not func_name:
                    logger.warning(
                        "Streaming functionCall part missing 'name' field, skipping: %s",
                        func_call,
                    )
                    continue
                if tool_calls is None:
                    tool_calls = []
                tool_call = build_stream_tool_call(
                    id=func_call.get('id', f"call_{len(tool_calls)}_{uuid.uuid4().hex}"),
                    name=func_name,
                    arguments=json.dumps(func_call.get('args', {}))
                )
                tool_call.provider_metadata = {"gemini_part": copy.deepcopy(part)}
                tool_call.extra_content = _extra_content(part)
                tool_calls.append(tool_call)

        # The function call and the finish reason can arrive in different chunks.
        context['called_functions'] = context.get('called_functions', False) or bool(tool_calls)
        finish_reason, native_finish_reason = self._finish_reason(
            candidate.get('finishReason'), context['called_functions'])

        response = build_stream_chunk(
            id='1',
            model=self.model,
            content=''.join(texts),
            role='assistant',
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            usage=usage,
            reasoning_content=''.join(thoughts) or None,
            native_finish_reason=native_finish_reason,
        )
        response.gemini_parts = copy.deepcopy(parts) if parts else None
        return response

    @BaseChat.sync_intercept_stream_generate
    def stream_generate(self, chat: ModelChat, **kwargs):
        json_data, headers, data = self.prepare_data_sync(chat, **kwargs)
        context: dict = {}

        with HttpClient() as client:
            for chunk in client.stream_request("POST",
                                               self.url_stream,
                                               data=json_data,
                                               headers=headers,
                                               timeout=kwargs.get('timeout', self.timeout)):
                if chunk.strip():
                    yield self.prepare_stream_response(chunk, context)

    @BaseChat.async_intercept_stream_generate
    async def async_stream_generate(self, chat: ModelChat, **kwargs):
        json_data, headers, _ = await self.prepare_data(chat, **kwargs)
        context: dict = {}

        async with AsyncHttpClient() as client:
            async for chunk in client.post_stream(self.url_stream,
                                                  data=json_data,
                                                  headers=headers,
                                                  timeout=kwargs.get('timeout', self.timeout)):
                if chunk.strip():
                    yield self.prepare_stream_response(chunk, context)

    def _pcm_to_wav_bytes(self, pcm_data: bytes, channels: int = 1, rate: int = 24000, sample_width: int = 2) -> bytes:
        """Convert PCM data to WAV format and return as bytes."""
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(rate)
            wf.writeframes(pcm_data)
        wav_buffer.seek(0)
        return wav_buffer.read()

    def _prepare_tts_data(self, speech_request: AudioSpeechRequest) -> dict:
        """Prepare data for Gemini TTS API request."""
        return {
            "contents": [{
                "parts": [{
                    "text": speech_request.input
                }]
            }],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": speech_request.voice
                        }
                    }
                }
            },
            "model": speech_request.model,
        }

    def audio_speech(self, speech_request: AudioSpeechRequest, **kwargs) -> bytes:
        """Generate audio speech synchronously using Gemini TTS."""
        def _request() -> bytes:
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
                **self.headers
            }

            data = self._prepare_tts_data(speech_request)
            json_data = json.dumps(data).encode("utf-8")

            with HttpClient() as client:
                response = client.post_json(
                    url=self.url_tts,
                    data=json_data,
                    headers=headers,
                    timeout=kwargs.get('timeout', self.timeout)
                )

                # Extract PCM audio data from response
                pcm_data = base64.b64decode(response['candidates'][0]['content']['parts'][0]['inlineData']['data'])

                # Convert PCM to WAV bytes and return
                return self._pcm_to_wav_bytes(pcm_data)

        return self._retry_sync_media(_request, method='audio_speech')

    async def async_audio_speech(self, speech_request: AudioSpeechRequest, **kwargs) -> bytes:
        """Generate audio speech asynchronously using Gemini TTS."""
        async def _request() -> bytes:
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
                **self.headers
            }

            data = self._prepare_tts_data(speech_request)
            json_data = json.dumps(data).encode("utf-8")

            async with AsyncHttpClient() as client:
                response = await client.post_json(
                    url=self.url_tts,
                    data=json_data,
                    headers=headers,
                    timeout=kwargs.get('timeout', self.timeout)
                )

                # Extract PCM audio data from response
                pcm_data = base64.b64decode(response['candidates'][0]['content']['parts'][0]['inlineData']['data'])

                # Convert PCM to WAV bytes and return
                return self._pcm_to_wav_bytes(pcm_data)

        return await self._retry_async_media(_request, method='async_audio_speech')
