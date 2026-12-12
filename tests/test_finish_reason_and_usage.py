"""finish_reason in the OpenAI set, the provider's own value and usage as reported.

Every engine reports ``finish_reason`` as one of ``stop``, ``length``,
``tool_calls`` or ``content_filter``; ``native_finish_reason`` keeps the
value the provider sent and ``usage.provider_usage`` the provider's usage
object untouched. A finish value that says the generation failed is an error,
never an answer.

Replies follow each provider's documented payload:

* Anthropic Messages: https://platform.claude.com/docs/en/api/messages,
  stream events https://platform.claude.com/docs/en/build-with-claude/streaming
* Gemini generateContent: https://aistudio.google.com/api-reference/generate-content
* Cohere v1 chat: https://docs.cohere.com/v1/reference/chat
* Workers AI: https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/
* Chat Completions: https://developers.openai.com/api/reference/resources/chat,
  DeepSeek https://api-docs.deepseek.com/api/create-chat-completion,
  Mistral https://docs.mistral.ai/api/endpoint/chat
* Bedrock Llama: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-meta.html
"""
import base64
import binascii
import json
import struct

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.exception.ChatException import ChatException, ProviderProtocolError
from magic_llm.model import ModelChat

TOOL = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Weather for a city',
    'parameters': {'type': 'object', 'properties': {'location': {'type': 'string'}},
                   'required': ['location']}}}


def conversation():
    chat = ModelChat('You are helpful.')
    chat.add_user_message('What is the weather in Paris?')
    return chat


def finish_of(result, mode):
    """(finish_reason, native_finish_reason, usage) the call reported."""
    if 'stream' in mode:
        last = result[-1]
        return last.choices[0].finish_reason, last.choices[0].native_finish_reason, last.usage
    return result.finish_reason, result.choices[0].native_finish_reason, result.usage


def text_of(result, mode):
    if 'stream' in mode:
        return ''.join(chunk.choices[0].delta.content or '' for chunk in result)
    return result.content


# ─── Anthropic ─────────────────────────────────────────────────────────────


def anthropic():
    return MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=1).llm


START_USAGE = {'input_tokens': 40, 'cache_read_input_tokens': 10, 'output_tokens': 1}
FINAL_USAGE = {'input_tokens': 40, 'cache_read_input_tokens': 10, 'output_tokens': 25}


def anthropic_reply(mode, stop_reason, *, message_stop=True):
    if 'stream' not in mode:
        return {'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
                'content': [{'type': 'text', 'text': 'Sunny in Paris'}],
                'stop_reason': stop_reason, 'stop_sequence': None, 'usage': FINAL_USAGE}
    events = [
        {'type': 'message_start', 'message': {'id': 'msg_01', 'type': 'message', 'role': 'assistant',
                                              'content': [], 'model': 'claude-opus-5-5', 'stop_reason': None,
                                              'usage': START_USAGE}},
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Sunny in Paris'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None},
         'usage': {'output_tokens': 25}},
    ]
    if message_stop:
        events.append({'type': 'message_stop'})
    return sse(*events, named=True)


@pytest.mark.parametrize('stop_reason, finish', [
    ('end_turn', 'stop'), ('max_tokens', 'length'), ('refusal', 'content_filter'),
    ('model_context_window_exceeded', 'length'), ('pause_turn', 'stop'),
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_stop_reason_is_normalized_and_kept(mode, stop_reason, finish, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply(mode, stop_reason))
    result = await call(anthropic(), conversation(), mode)
    reported, native, usage = finish_of(result, mode)
    assert (reported, native) == (finish, stop_reason)
    assert usage.provider_usage == FINAL_USAGE
    assert usage.prompt_tokens == 50 and usage.completion_tokens == 25
    assert usage.prompt_tokens_details.cached_tokens == 10


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_anthropic_stream_cut_before_message_stop_fails(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply(mode, 'end_turn', message_stop=False))
    with pytest.raises(ChatException) as raised:
        await call(anthropic(), conversation(), mode)
    # The text already went out, so the failure is an interrupted stream.
    assert raised.value.error_code == 'PROVIDER_STREAM_INTERRUPTED'
    assert isinstance(raised.value.__cause__, ProviderProtocolError)


# ─── Gemini ────────────────────────────────────────────────────────────────


def google():
    return MagicLLM(engine='google', model='gemini-3.8-flash', private_key='test-only', retries=1).llm


USAGE_METADATA = {'promptTokenCount': 12, 'candidatesTokenCount': 8, 'thoughtsTokenCount': 5,
                  'totalTokenCount': 25}
FUNCTION_CALL = {'functionCall': {'id': 'fc_1', 'name': 'get_weather', 'args': {'location': 'Paris'}}}


def gemini_reply(mode, *, split):
    if 'stream' not in mode:
        return {'candidates': [{'content': {'role': 'model', 'parts': [FUNCTION_CALL]},
                                'finishReason': 'STOP', 'index': 0}],
                'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1'}
    if split:
        # The call and the finish reason arrive in different chunks.
        return sse(
            {'candidates': [{'content': {'role': 'model', 'parts': [FUNCTION_CALL]}, 'index': 0}],
             'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1'},
            {'candidates': [{'content': {'role': 'model', 'parts': [{'text': ''}]}, 'finishReason': 'STOP',
                             'index': 0}],
             'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1'},
        )
    return sse({'candidates': [{'content': {'role': 'model', 'parts': [FUNCTION_CALL]}, 'finishReason': 'STOP',
                                'index': 0}],
                'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1'})


@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_function_call_finishes_with_tool_calls(mode, split, provider_wire):
    wire = provider_wire('engine_google')
    wire.replies.append(gemini_reply(mode, split=split))
    result = await call(google(), conversation(), mode, tools=[TOOL])
    reported, native, usage = finish_of(result, mode)
    assert (reported, native) == ('tool_calls', 'STOP')
    assert usage.provider_usage == USAGE_METADATA
    # Kept as reported: Gemini counts thoughts apart from candidates.
    assert (usage.completion_tokens, usage.total_tokens) == (8, 25)
    assert usage.completion_tokens_details.reasoning_tokens == 5


@pytest.mark.parametrize('native, finish', [('STOP', 'stop'), ('MAX_TOKENS', 'length'),
                                            ('SAFETY', 'content_filter'), ('MALFORMED_FUNCTION_CALL', 'stop')])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_text_finish_is_normalized_and_kept(mode, native, finish, provider_wire):
    payload = {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Sunny'}]}, 'finishReason': native,
                               'index': 0}],
               'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-2'}
    wire = provider_wire('engine_google')
    wire.replies.append(sse(payload) if 'stream' in mode else payload)
    result = await call(google(), conversation(), mode)
    assert finish_of(result, mode)[:2] == (finish, native)


# ─── Cohere v1 ─────────────────────────────────────────────────────────────


def cohere():
    return MagicLLM(engine='cohere', model='command-r-plus', private_key='test-only', retries=1).llm


COHERE_META = {'api_version': {'version': '1'}, 'billed_units': {'input_tokens': 8, 'output_tokens': 9},
               'tokens': {'input_tokens': 70, 'output_tokens': 9}}


def cohere_reply(mode, finish):
    response = {'text': 'Sunny', 'generation_id': 'gen-1', 'response_id': 'resp-1', 'finish_reason': finish,
                'meta': COHERE_META}
    if 'stream' not in mode:
        return response
    return [json.dumps(event) for event in (
        {'event_type': 'stream-start', 'generation_id': 'gen-1'},
        {'event_type': 'text-generation', 'text': 'Sunny'},
        {'event_type': 'stream-end', 'finish_reason': finish, 'response': response},
    )]


@pytest.mark.parametrize('native, finish', [('COMPLETE', 'stop'), ('MAX_TOKENS', 'length'),
                                            ('ERROR_TOXIC', 'content_filter')])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_finish_is_normalized_and_kept(mode, native, finish, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(mode, native))
    result = await call(cohere(), conversation(), mode)
    reported, kept, usage = finish_of(result, mode)
    assert (reported, kept) == (finish, native)
    assert usage.provider_usage == COHERE_META


@pytest.mark.parametrize('native, retry_class', [('ERROR', 'unavailable'), ('TIMEOUT', 'timeout')])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_failed_generation_is_an_error_not_an_answer(mode, native, retry_class, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(mode, native))
    with pytest.raises(ChatException) as raised:
        await call(cohere(), conversation(), mode)
    assert raised.value.failure.retry_class == retry_class


# ─── Workers AI ────────────────────────────────────────────────────────────


def workers_ai():
    return MagicLLM(engine='cloudflare', model='@cf/meta/llama-3.3-70b-instruct-fp8-fast',
                    private_key='test-only', account_id='account', retries=1).llm


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_workers_ai_usage_is_kept_and_a_failed_run_raises(mode, provider_wire):
    usage = {'prompt_tokens': 8, 'completion_tokens': 9, 'total_tokens': 17}
    wire = provider_wire('engine_cloudflare')
    wire.replies.append({'result': {'response': 'Sunny', 'usage': usage}, 'success': True, 'errors': [],
                         'messages': []})
    result = await call(workers_ai(), conversation(), mode)
    assert (result.finish_reason, result.choices[0].native_finish_reason) == ('stop', None)
    assert result.usage.provider_usage == usage

    wire.replies.append({'result': None, 'success': False, 'errors': [{'code': 3040, 'message': 'Capacity'}],
                         'messages': []})
    with pytest.raises(ChatException) as raised:
        await call(workers_ai(), conversation(), mode)
    assert raised.value.error_code == 'GENERATION_ERROR'


# ─── Chat Completions providers ────────────────────────────────────────────


def openai(base_url):
    return MagicLLM(engine='openai', model='some-model', private_key='test-only', base_url=base_url,
                    retries=1).llm


def chat_completion(finish, usage):
    return {'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 1, 'model': 'some-model',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Sunny'},
                         'finish_reason': finish, 'logprobs': None}],
            'usage': usage}


def chat_completion_chunks(finish, usage):
    def chunk(delta, finish_reason=None, **extra):
        return {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'some-model',
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}], **extra}
    frames = sse(chunk({'role': 'assistant', 'content': 'Sunny'}), chunk({}, finish))
    frames += sse({'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'some-model',
                   'choices': [], 'usage': usage})
    return frames + ['data: [DONE]']


OPENAI_USAGE = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15,
                'prompt_tokens_details': {'cached_tokens': 4, 'audio_tokens': 0},
                'completion_tokens_details': {'reasoning_tokens': 2, 'audio_tokens': 0,
                                              'accepted_prediction_tokens': 0, 'rejected_prediction_tokens': 0}}


@pytest.mark.parametrize('base_url, native, finish', [
    ('https://api.openai.com/v1', 'stop', 'stop'),
    ('https://api.openai.com/v1', 'length', 'length'),
    ('https://api.mistral.ai/v1', 'model_length', 'length'),
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_chat_completions_finish_is_normalized_and_kept(mode, base_url, native, finish, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chat_completion_chunks(native, OPENAI_USAGE) if 'stream' in mode
                        else chat_completion(native, OPENAI_USAGE))
    result = await call(openai(base_url), conversation(), mode)
    if 'stream' in mode:
        # The usage-only frame repeats the finish reason of the stream.
        finishes = {(c.choices[0].finish_reason, c.choices[0].native_finish_reason)
                    for c in result if c.choices and c.choices[0].finish_reason}
        assert finishes == {(finish, native)}
        usage = result[-1].usage
    else:
        assert finish_of(result, mode)[:2] == (finish, native)
        usage = result.usage
    assert usage.provider_usage == OPENAI_USAGE
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details.reasoning_tokens == 2


@pytest.mark.parametrize('native', ['insufficient_system_resource', 'aborted'])
@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_deepseek_interrupted_generation_is_an_error_not_an_answer(mode, native, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chat_completion(native, {'prompt_tokens': 10, 'completion_tokens': 5,
                                                 'total_tokens': 15}))
    with pytest.raises(ChatException) as raised:
        await call(openai('https://api.deepseek.com/v1'), conversation(), mode)
    assert raised.value.error_code == 'GENERATION_ERROR'
    assert raised.value.failure.retry_class == 'unavailable'


# ─── Bedrock InvokeModel ───────────────────────────────────────────────────


def bedrock(model):
    return MagicLLM(engine='amazon', model=model, private_key='AKIATEST', aws_secret_access_key='test-only',
                    region_name='us-east-1', retries=1).llm


@pytest.mark.parametrize('native, finish', [('stop', 'stop'), ('length', 'length')])
@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_bedrock_llama_stop_reason_is_normalized_and_kept(mode, native, finish, provider_wire):
    wire = provider_wire('engine_amazon')
    wire.replies.append({'generation': 'Sunny', 'prompt_token_count': 12, 'generation_token_count': 4,
                         'stop_reason': native})
    result = await call(bedrock('meta.llama3-70b-instruct-v1:0'), conversation(), mode)
    assert finish_of(result, mode)[:2] == (finish, native)
    assert result.usage.provider_usage == {'prompt_token_count': 12, 'generation_token_count': 4}


# ─── Bedrock Nova stream ───────────────────────────────────────────────────
# Nova reports usage in its ``metadata`` stream event
# (https://docs.aws.amazon.com/nova/latest/nova2-userguide/streaming-responses.html,
# https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html).

NOVA_USAGE = {'inputTokens': 12, 'outputTokens': 4, 'totalTokens': 16, 'cacheReadInputTokenCount': 0}
INVOCATION_METRICS = {'inputTokenCount': 12, 'outputTokenCount': 4, 'invocationLatency': 300,
                      'firstByteLatency': 90}


def eventstream_frame(payload: dict) -> bytes:
    """One AWS EventStream ``chunk`` message carrying *payload*."""
    headers = b''
    for name, value in ((':event-type', 'chunk'), (':content-type', 'application/json'),
                        (':message-type', 'event')):
        headers += bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack('>H', len(value)) + value.encode()
    body = json.dumps(payload).encode()
    prelude = struct.pack('>II', 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack('>I', binascii.crc32(prelude)) + headers + body
    return message + struct.pack('>I', binascii.crc32(message))


def nova_stream(*events: dict, metrics: dict | None = None) -> list[bytes]:
    frames = []
    for position, event in enumerate(events):
        payload = {'bytes': base64.b64encode(json.dumps(event).encode()).decode()}
        if metrics and position == len(events) - 1:
            payload['amazon-bedrock-invocationMetrics'] = metrics
        frames.append(eventstream_frame(payload))
    return frames


@pytest.fixture
def bedrock_stream(monkeypatch):
    """The binary stream every Bedrock stream request receives, sync and async."""
    replies: list[list[bytes]] = []

    class SyncHttp:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def stream_request_bytes(self, method, url, data=None, **kwargs):
            yield from replies.pop(0)

    class AsyncHttp:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post_stream(self, url, data=None, **kwargs):
            for frame in replies.pop(0):
                yield frame

    monkeypatch.setattr('magic_llm.engine.engine_amazon.HttpClient', SyncHttp)
    monkeypatch.setattr('magic_llm.engine.engine_amazon.AsyncHttpClient', AsyncHttp)
    return replies


NOVA_EVENTS = ({'messageStart': {'role': 'assistant'}},
               {'contentBlockDelta': {'delta': {'text': 'Sunny'}, 'contentBlockIndex': 0}},
               {'contentBlockStop': {'contentBlockIndex': 0}},
               {'messageStop': {'stopReason': 'end_turn'}})


@pytest.mark.parametrize('metrics', [None, INVOCATION_METRICS], ids=['no_metrics', 'with_metrics'])
@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_nova_stream_keeps_the_usage_nova_reported(mode, metrics, bedrock_stream):
    bedrock_stream.append(nova_stream(*NOVA_EVENTS, {'metadata': {'usage': NOVA_USAGE}}, metrics=metrics))
    chunks = await call(bedrock('amazon.nova-lite-v1:0'), conversation(), mode)
    usage = chunks[-1].usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (12, 4, 16)
    assert usage.total_tokens_source == 'provider'
    assert usage.provider_usage == NOVA_USAGE


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_bedrock_invocation_metrics_stand_in_only_when_the_model_reported_none(mode, bedrock_stream):
    bedrock_stream.append(nova_stream(*NOVA_EVENTS, metrics=INVOCATION_METRICS))
    chunks = await call(bedrock('amazon.nova-lite-v1:0'), conversation(), mode)
    usage = chunks[-1].usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (12, 4, 16)
    # The metrics carry no total: it is the sum, marked as derived.
    assert usage.total_tokens_source == 'derived'
    assert usage.provider_usage == INVOCATION_METRICS
