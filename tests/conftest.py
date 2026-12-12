"""Shared pytest fixtures for the magic-llm test suite."""

import json
import importlib
import os
from pathlib import Path
from typing import Any, Dict

import pytest


@pytest.fixture
def offline_token_estimator(monkeypatch):
    """Predictable byte counts for budget tests; no downloaded tokenizer data."""
    for module in ('magic_llm.agent.request', 'magic_llm.model.ModelChat', 'magic_llm.util.private_limits'):
        monkeypatch.setattr(importlib.import_module(module), 'from_openai', lambda text: text.encode('utf-8'))


class ProviderWire:
    """Offline HTTP boundary of one engine module, sync and async.

    Each request body is parsed and kept in ``requests``. ``replies`` holds
    what the provider answers, in order: a dict for a JSON response, a list
    of SSE/JSON-line frames (str) for a stream, or an exception the HTTP
    client raises (an ``HttpError`` for a failed request).
    """

    def __init__(self, monkeypatch, module: str):
        self.requests: list[dict] = []
        self.urls: list[str] = []
        self.replies: list[Any] = []
        wire = self

        def receive(url, data):
            wire.urls.append(str(url))
            wire.requests.append(json.loads(data))
            reply = wire.replies.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        class SyncHttp:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def post_json(self, *, url, data, **kwargs): return receive(url, data)
            def stream_request(self, method, url, data=None, **kwargs):
                yield from receive(url, data)

        class AsyncHttp:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post_json(self, *, url, data, **kwargs): return receive(url, data)
            async def post_stream(self, url, data=None, **kwargs):
                for frame in receive(url, data):
                    yield frame.encode()

        monkeypatch.setattr(f'magic_llm.engine.{module}.HttpClient', SyncHttp)
        monkeypatch.setattr(f'magic_llm.engine.{module}.AsyncHttpClient', AsyncHttp)


@pytest.fixture
def provider_wire(monkeypatch):
    """``provider_wire('engine_anthropic')`` installs a :class:`ProviderWire`."""
    return lambda module: ProviderWire(monkeypatch, module)


def sse(*events: dict, named: bool = False) -> list[str]:
    """``data:`` frames for *events*; with *named*, each after its ``event:`` line."""
    frames = []
    for event in events:
        if named:
            frames.append(f"event: {event['type']}")
        frames.append('data: ' + json.dumps(event))
        frames.append('')
    return frames


async def call(llm, chat, mode: str, **kwargs):
    """Run one public call: ``generate``, ``async_generate``, ``stream`` or ``async_stream``."""
    if mode == 'generate':
        return llm.generate(chat, **kwargs)
    if mode == 'async_generate':
        return await llm.async_generate(chat, **kwargs)
    if mode == 'stream':
        return list(llm.stream_generate(chat, **kwargs))
    return [chunk async for chunk in llm.async_stream_generate(chat, **kwargs)]


CALL_MODES = ('generate', 'async_generate', 'stream', 'async_stream')


def assert_forced_weather_response(response, name):
    calls = response.tool_calls
    assert calls, f"Expected the forced function {name}"
    call = calls[0]
    assert call.id and call.type == 'function' and call.function.name == name
    assert json.loads(call.function.arguments)['location']
    assert response.finish_reason in ('tool_calls', 'stop')


def assert_forced_weather_stream(chunks, name):
    from magic_llm.engine.tooling import StreamIterationSummary, accumulate_stream_chunk, stream_summary_tool_calls

    summary = StreamIterationSummary()
    for chunk in chunks:
        accumulate_stream_chunk(summary, chunk)
    calls = stream_summary_tool_calls(summary)
    assert calls, f"Stream did not deliver the forced function {name}"
    assert calls[0].name == name and not calls[0].arguments_error
    assert calls[0].arguments['location']
    assert summary.finish_reason in ('tool_calls', 'stop')


# ─── Key / Resource Fixtures ───────────────────────────────────────────────

KEYS_ENV_VAR = "MAGIC_LLM_KEYS"


def resolve_keys_file(*, required: bool = False) -> str | None:
    """Resolve an explicitly configured JSON credential file without reading it."""
    configured_path = os.getenv(KEYS_ENV_VAR)
    if not configured_path or not configured_path.strip():
        if not required:
            return None
        raise RuntimeError(f"Set {KEYS_ENV_VAR} to a private JSON credential file.")

    path = Path(configured_path).expanduser()
    if path.suffix.lower() != ".json":
        raise RuntimeError(f"{KEYS_ENV_VAR} must point to a .json file.")
    if not path.is_file():
        raise RuntimeError(f"{KEYS_ENV_VAR} does not point to an existing file.")
    return str(path)


@pytest.fixture(scope="session")
def keys_file_path() -> str:
    """Return the path to the keys file or skip selected live tests."""
    path = resolve_keys_file(required=False)
    if path is None:
        pytest.skip(f"Provider tests require {KEYS_ENV_VAR}=/path/to/keys.json.")
    return path


def load_keys_file(keys_file_path: str) -> Dict[str, Any]:
    """Load a provider-keyed JSON object without exposing credential values."""
    try:
        with open(keys_file_path, encoding="utf-8") as f:
            loaded = json.load(f)
    except json.JSONDecodeError:
        raise RuntimeError("The configured credential file is not valid JSON.") from None
    if not isinstance(loaded, dict):
        raise RuntimeError("The configured credential JSON must contain a provider object.")
    return loaded


@pytest.fixture(scope="session")
def loaded_keys(keys_file_path: str) -> Dict[str, Any]:
    """Load keys lazily for explicitly selected live tests only."""
    return load_keys_file(keys_file_path)


@pytest.fixture(scope="session")
def provider_keys(loaded_keys: Dict[str, Any]) -> Dict[str, Any]:
    """Provider credentials for explicit live/provider tests.

    Credential values must never be printed. Tests should only mention provider
    names or key categories when skipping/failing selected live cases.
    """
    return loaded_keys


def get_provider_key(provider_keys: Dict[str, Any], provider: str, key_name: str) -> Dict[str, Any]:
    """Return one provider credential mapping or skip the selected live case."""
    entry = provider_keys.get(key_name)
    if entry is None:
        pytest.skip(f"Provider '{provider}' requires key category '{key_name}'.")
    if isinstance(entry, dict):
        return dict(entry)
    return {"private_key": entry}


@pytest.fixture
def sample_audio_path() -> str:
    """Return path to sample audio file. Skips test if file is missing."""
    path = os.getenv("MAGIC_LLM_AUDIO_FILE", "")
    if not path or not os.path.exists(path):
        pytest.skip(
            f"No audio file found at '{path}'. "
            "Set MAGIC_LLM_AUDIO_FILE env var to run audio tests.",
        )
    return path


@pytest.fixture
def sample_image_b64() -> str:
    """Return base64-encoded image content. Skips test if file is missing."""
    path = os.getenv("MAGIC_LLM_IMAGE_B64_FILE", "")
    if not path or not os.path.exists(path):
        pytest.skip(
            f"No image b64 file found at '{path}'. "
            "Set MAGIC_LLM_IMAGE_B64_FILE env var to run image tests.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
