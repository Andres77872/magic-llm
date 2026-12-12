"""What a failed generation raises: its code, its cause and ``.failure``.

When every attempt fails, ``generate`` / ``async_generate`` raise
``ProviderGenerationError`` with ``GENERATION_ERROR`` and the stream calls
with ``STREAM_GENERATION_ERROR``. The last attempt's error is ``__cause__``;
``.failure`` says what it was: the safe code, whether a retry can help
(``retry_class``) and the HTTP status. A request the provider refuses for good
(4xx) is raised as it came, with the same ``.failure``.

Error bodies follow the Anthropic error shape
(https://platform.claude.com/docs/en/api/errors).
"""
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.exception.ChatException import ChatException, ProviderGenerationError, RequestValidationError
from magic_llm.model import ModelChat
from magic_llm.util.http import HttpError
from magic_llm.util.provider_errors import MESSAGES, provider_error_detail


def conversation():
    chat = ModelChat('You are helpful.')
    chat.add_user_message('Hello')
    return chat


def anthropic(retries):
    llm = MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=retries).llm
    llm.retry_config.delay = 0
    return llm


def failure(status, error_type, retry_after=None):
    body = {'type': 'error', 'error': {'type': error_type, 'message': 'provider text'}}
    if retry_after is not None:
        body['error']['retry_after'] = retry_after
    return HttpError('Provider request failed', status_code=status, response_content=json.dumps(body).encode())


@pytest.mark.parametrize('status, error_type, code, retry_class', [
    (429, 'rate_limit_error', 'PROVIDER_RATE_LIMITED', 'rate_limit'),
    (504, 'timeout_error', 'PROVIDER_TIMEOUT', 'timeout'),
    # "The API also returns timeout_error with other status codes, such as a
    # 500 when a request reaches the server's time limit before the response
    # starts" (https://platform.claude.com/docs/en/api/errors).
    (500, 'timeout_error', 'PROVIDER_TIMEOUT', 'timeout'),
    (529, 'overloaded_error', 'PROVIDER_UNAVAILABLE', 'unavailable'),
    (500, 'api_error', 'PROVIDER_UNAVAILABLE', 'unavailable'),
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_exhausted_attempts_raise_one_error_with_cause_and_failure(
        mode, status, error_type, code, retry_class, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.extend([failure(status, error_type), failure(status, error_type)])
    with pytest.raises(ProviderGenerationError) as raised:
        await call(anthropic(retries=2), conversation(), mode)
    error = raised.value
    assert error.error_code == ('STREAM_GENERATION_ERROR' if 'stream' in mode else 'GENERATION_ERROR')
    assert error.attempts == 2 and len(wire.requests) == 2
    assert isinstance(error.__cause__, HttpError)
    assert (error.failure.code, error.failure.retry_class, error.failure.status_code) == (code, retry_class, status)
    assert error.failure.error_class == 'HttpError'
    assert 'provider text' not in str(error)


def broken_stream(*frames):
    """A stream that sends *frames*, then loses its connection."""
    def frames_then_failure():
        yield from frames
        raise ConnectionError('connection reset')
    return frames_then_failure()


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_a_stream_that_fails_every_attempt_raises_with_their_usage(mode, provider_wire):
    wire = provider_wire('engine_openai')
    # A usage report with no text, then the connection drops before [DONE].
    usage_only = {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'some-model',
                  'choices': [], 'usage': {'prompt_tokens': 12, 'completion_tokens': 0, 'total_tokens': 12}}
    wire.replies.extend([broken_stream(*sse(usage_only)), broken_stream(*sse(usage_only))])
    llm = MagicLLM(engine='openai', model='some-model', private_key='test-only',
                   base_url='https://api.openai.com/v1', retries=2).llm
    llm.retry_config.delay = 0
    received = []
    with pytest.raises(ProviderGenerationError) as raised:
        if mode == 'stream':
            for chunk in llm.stream_generate(conversation()):
                received.append(chunk)
        else:
            async for chunk in llm.async_stream_generate(conversation()):
                received.append(chunk)
    error = raised.value
    assert (error.error_code, error.attempts, len(wire.requests)) == ('STREAM_GENERATION_ERROR', 2, 2)
    assert isinstance(error.__cause__, ConnectionError)
    # No chunk stands for the failure: every chunk the caller got came from the provider.
    assert all(choice.finish_reason is None for chunk in received for choice in chunk.choices)
    assert all(not choice.delta.content for chunk in received for choice in chunk.choices)
    assert error.usage.prompt_tokens == 12
    assert [(entry['attempt_index'], entry['status']) for entry in error.usage.provider_extra['attempts']] == [
        (1, 'failed'), (2, 'failed')]


@pytest.mark.parametrize('mode', ['generate', 'stream'])
async def test_the_failure_keeps_the_typed_error_and_retry_after(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(failure(429, 'rate_limit_error', retry_after=7))
    with pytest.raises(ProviderGenerationError) as raised:
        await call(anthropic(retries=1), conversation(), mode)
    assert raised.value.failure.error_type == 'rate_limit_error'
    assert raised.value.failure.retry_after == 7


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_a_permanent_refusal_is_raised_as_it_came_with_the_same_failure(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(failure(400, 'invalid_request_error'))
    with pytest.raises(HttpError) as raised:
        await call(anthropic(retries=3), conversation(), mode)
    assert len(wire.requests) == 1
    assert raised.value.failure.retry_class is None
    assert raised.value.failure.status_code == 400


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_a_refusal_made_before_any_request_names_its_own_code(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    chat = conversation()
    chat.max_messages = 1
    chat.add_assistant_message('Hi')
    chat.add_user_message('Again')
    chat.require_complete_context()
    with pytest.raises(RequestValidationError) as raised:
        await call(anthropic(retries=3), chat, mode)
    assert wire.requests == []
    assert raised.value.failure.code == 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'
    assert (raised.value.failure.retry_class, raised.value.failure.status_code) == (None, None)


@pytest.mark.parametrize('code', ['COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT', 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'])
def test_window_rejections_have_a_safe_message(code):
    error = RequestValidationError(ChatException('over the limit', error_code=code))
    detail = provider_error_detail(error)
    assert detail['code'] == code
    assert detail['message'] == MESSAGES[code]
