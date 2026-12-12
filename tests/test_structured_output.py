"""Structured output: one schema option, each provider's native request shape.

Replies follow the providers' documented payloads: OpenAI ``chat.completion``
and ``chat.completion.chunk``, Anthropic ``message`` and its stream events,
Gemini ``GenerateContentResponse``, Cohere v1 chat and Workers AI JSON mode.
"""
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.exception.ChatException import (
    RequestOptionsError,
    StructuredOutputValidationError,
    UnsupportedFeatureError,
)
from magic_llm.model import ModelChat
from magic_llm.output_controls import StructuredOutput, validate_structured_output

SCHEMA = {
    'type': 'object',
    'properties': {'city': {'type': 'string'}, 'population': {'type': 'integer'}},
    'required': ['city', 'population'],
    'additionalProperties': False,
}
SPEC = StructuredOutput(name='city_facts', schema=SCHEMA, strict=True)
ANSWER = '{"city": "Paris", "population": 2102650}'
PARSED = {'city': 'Paris', 'population': 2102650}

CHAT_COMPLETION = {
    'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 1, 'model': 'gpt-6-luna',
    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': ANSWER, 'refusal': None},
                 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 12, 'completion_tokens': 9, 'total_tokens': 21},
}
CHAT_COMPLETION_CHUNKS = sse(
    {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-6-luna',
     'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ANSWER[:10]}, 'finish_reason': None}]},
    {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-6-luna',
     'choices': [{'index': 0, 'delta': {'content': ANSWER[10:]}, 'finish_reason': 'stop'}]},
) + ['data: [DONE]']

ANTHROPIC_MESSAGE = {
    'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
    'content': [{'type': 'text', 'text': ANSWER}],
    'stop_reason': 'end_turn', 'stop_sequence': None,
    'usage': {'input_tokens': 20, 'output_tokens': 9},
}
ANTHROPIC_MESSAGE_EVENTS = sse(
    {'type': 'message_start', 'message': {'id': 'msg_01', 'type': 'message', 'role': 'assistant',
                                          'content': [], 'model': 'claude-opus-5-5',
                                          'usage': {'input_tokens': 20, 'output_tokens': 1}}},
    {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': ANSWER}},
    {'type': 'content_block_stop', 'index': 0},
    {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
     'usage': {'output_tokens': 9}},
    {'type': 'message_stop'},
    named=True,
)

GENERATE_CONTENT_RESPONSE = {
    'candidates': [{'content': {'role': 'model', 'parts': [{'text': ANSWER}]}, 'finishReason': 'STOP', 'index': 0}],
    'usageMetadata': {'promptTokenCount': 8, 'candidatesTokenCount': 9, 'totalTokenCount': 17},
    'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1',
}
GENERATE_CONTENT_STREAM = sse(GENERATE_CONTENT_RESPONSE)

COHERE_V1_CHAT = {
    'text': ANSWER, 'generation_id': 'gen-1', 'response_id': 'resp-1', 'finish_reason': 'COMPLETE',
    'meta': {'tokens': {'input_tokens': 8, 'output_tokens': 9}},
}
COHERE_V1_STREAM = [json.dumps(event) for event in (
    {'event_type': 'stream-start', 'generation_id': 'gen-1'},
    {'event_type': 'text-generation', 'text': ANSWER},
    {'event_type': 'stream-end', 'finish_reason': 'COMPLETE', 'response': COHERE_V1_CHAT},
)]

# Workers AI JSON mode returns the object itself in ``result.response``.
WORKERS_AI_JSON_MODE = {'result': {'response': PARSED, 'usage': {'prompt_tokens': 8, 'completion_tokens': 9,
                                                               'total_tokens': 17}},
                        'success': True, 'errors': [], 'messages': []}


def conversation():
    chat = ModelChat('Answer with facts.')
    chat.add_user_message('Tell me about Paris.')
    return chat


def text_of(result):
    if isinstance(result, list):
        return ''.join(chunk.choices[0].delta.content or '' for chunk in result)
    return result.content


def openai(base_url='https://api.openai.com/v1', **kwargs):
    return MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', base_url=base_url,
                    retries=1, **kwargs).llm


def anthropic(**kwargs):
    return MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=1, **kwargs).llm


def google(**kwargs):
    return MagicLLM(engine='google', model='gemini-3.8-flash', private_key='test-only', retries=1, **kwargs).llm


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_chat_completions_sends_json_schema_response_format_in_every_call_mode(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(CHAT_COMPLETION_CHUNKS if 'stream' in mode else CHAT_COMPLETION)
    result = await call(openai(), conversation(), mode, structured_output=SPEC)
    body = wire.requests[0]
    assert body['response_format'] == {'type': 'json_schema', 'json_schema': {
        'name': 'city_facts', 'schema': SCHEMA, 'strict': True}}
    assert 'structured_output' not in body
    assert body.get('stream', False) is ('stream' in mode)
    assert validate_structured_output(text_of(result), SPEC) == PARSED


@pytest.mark.parametrize('base_url, strict_sent', [
    ('https://openrouter.ai/api/v1', True),
    ('https://api.mistral.ai/v1', True),
    ('https://api.together.xyz/v1', True),
    ('https://api.deepinfra.com/v1/openai', True),
    ('https://api.sambanova.ai/v1', True),
    ('https://api.groq.com/openai/v1', True),
    ('https://api.fireworks.ai/inference/v1', False),
    ('https://models.example.internal/v1', True),
])
def test_openai_compatible_providers_receive_their_documented_json_schema_shape(base_url, strict_sent):
    spec = StructuredOutput(name='city_facts', schema=SCHEMA, strict=False, description='Facts about a city')
    raw, _ = openai(base_url).transform_request(conversation(), structured_output=spec)
    body = json.loads(raw)
    expected = {'name': 'city_facts', 'schema': SCHEMA, 'description': 'Facts about a city'}
    if strict_sent:
        expected['strict'] = False
    assert body['response_format'] == {'type': 'json_schema', 'json_schema': expected}


@pytest.mark.parametrize('stream', [False, True])
def test_responses_endpoint_sends_text_format(stream):
    llm = openai(endpoint='responses')
    raw, _ = llm.transform_request(conversation(), structured_output=SPEC, stream=stream)
    body = json.loads(raw)
    assert body['text']['format'] == {'type': 'json_schema', 'name': 'city_facts', 'schema': SCHEMA, 'strict': True}
    assert 'response_format' not in body and 'structured_output' not in body


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_sends_output_config_format_in_every_call_mode(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(ANTHROPIC_MESSAGE_EVENTS if 'stream' in mode else ANTHROPIC_MESSAGE)
    result = await call(anthropic(), conversation(), mode, structured_output=SPEC)
    body = wire.requests[0]
    # Anthropic has no schema name or strict flag; the schema is always enforced.
    assert body['output_config'] == {'format': {'type': 'json_schema', 'schema': SCHEMA}}
    assert not {'structured_output', 'output_format', 'response_format'} & body.keys()
    assert validate_structured_output(text_of(result), SPEC) == PARSED


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_sends_generation_config_response_format_in_every_call_mode(mode, provider_wire):
    wire = provider_wire('engine_google')
    wire.replies.append(GENERATE_CONTENT_STREAM if 'stream' in mode else GENERATE_CONTENT_RESPONSE)
    result = await call(google(), conversation(), mode, structured_output=SPEC, max_tokens=256)
    config = wire.requests[0]['generationConfig']
    assert config['responseFormat'] == {'text': {'mimeType': 'APPLICATION_JSON', 'schema': SCHEMA}}
    assert not {'responseMimeType', 'responseSchema', 'responseJsonSchema', 'structured_output'} & config.keys()
    assert config['maxOutputTokens'] == 256
    assert validate_structured_output(text_of(result), SPEC) == PARSED


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_v1_sends_json_object_with_schema(mode, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(COHERE_V1_STREAM if 'stream' in mode else COHERE_V1_CHAT)
    llm = MagicLLM(engine='cohere', model='command-r-plus', private_key='test-only', retries=1).llm
    result = await call(llm, conversation(), mode, structured_output=SPEC)
    assert wire.requests[0]['response_format'] == {'type': 'json_object', 'schema': SCHEMA}
    assert validate_structured_output(text_of(result), SPEC) == PARSED


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_workers_ai_json_mode_sends_schema_and_reads_an_object_response(mode, provider_wire):
    wire = provider_wire('engine_cloudflare')
    wire.replies.append(WORKERS_AI_JSON_MODE)
    llm = MagicLLM(engine='cloudflare', model='@cf/meta/llama-3.3-70b-instruct-fp8-fast',
                   private_key='test-only', account_id='account', retries=1).llm
    result = await call(llm, conversation(), mode, structured_output=SPEC)
    assert wire.requests[0]['response_format'] == {'type': 'json_schema', 'json_schema': SCHEMA}
    assert validate_structured_output(result, SPEC) == PARSED


def _unsupported_cases():
    deepseek = lambda: openai('https://api.deepseek.com/v1')
    groq = lambda: openai('https://api.groq.com/openai/v1')
    workers = lambda: MagicLLM(engine='cloudflare', model='@cf/meta/llama-3.1-8b-instruct',
                               private_key='test-only', account_id='account', retries=3).llm
    amazon = lambda: MagicLLM(engine='amazon', model='amazon.nova-lite-v1:0', private_key='AKIATEST',
                              aws_secret_access_key='test-only', retries=3).llm
    azure = lambda: MagicLLM(engine='azure', speech_key='test-only', speech_region='eastus', retries=3).llm
    return [
        pytest.param(deepseek, 'engine_openai', mode, 'deepseek', 'structured_output', id=f'deepseek-{mode}')
        for mode in CALL_MODES
    ] + [
        pytest.param(groq, 'engine_openai', 'stream', 'groq', 'structured_output with streaming or tools',
                     id='groq-stream'),
        pytest.param(workers, 'engine_cloudflare', 'async_stream', 'cloudflare', 'structured_output with streaming',
                     id='workers-ai-stream'),
        pytest.param(amazon, 'engine_amazon', 'generate', 'amazon', 'structured_output', id='amazon'),
        pytest.param(azure, 'engine_azure', 'async_generate', 'azure', 'structured_output', id='azure'),
    ]


@pytest.mark.parametrize('make, module, mode, provider, feature', _unsupported_cases())
async def test_paths_without_a_native_schema_mechanism_fail_before_any_request(
        make, module, mode, provider, feature, provider_wire, monkeypatch):
    if module in {'engine_openai', 'engine_cloudflare'}:
        wire = provider_wire(module)
    else:
        wire = None
    with pytest.raises(UnsupportedFeatureError) as raised:
        await call(make(), conversation(), mode, structured_output=SPEC)
    assert raised.value.provider == provider
    assert raised.value.feature == feature
    assert raised.value.error_code == 'PROVIDER_FEATURE_UNSUPPORTED'
    assert provider in str(raised.value) and feature in str(raised.value)
    if wire is not None:
        assert wire.requests == []


async def test_typed_rejection_is_raised_once_through_attempt_control(provider_wire):
    provider_wire('engine_openai')
    admitted = []

    class Control:
        async def before_attempt(self, attempt):
            admitted.append(attempt)

        async def after_attempt(self, attempt, outcome):
            pass

    llm = MagicLLM(engine='openai', model='deepseek-v4-pro', private_key='test-only',
                   base_url='https://api.deepseek.com/v1', retries=3).llm
    with pytest.raises(UnsupportedFeatureError):
        await llm.async_generate(conversation(), structured_output=SPEC, provider_attempt_control=Control())
    assert len(admitted) == 1
    assert admitted[0].generation_options['structured_output'] == SPEC.to_dict()


@pytest.mark.parametrize('response_format', [
    {'type': 'json_object'},
    {'type': 'json_schema', 'json_schema': {'name': 'raw', 'schema': {'type': 'object'}, 'strict': True}},
])
def test_response_format_passthrough_is_unchanged(response_format):
    raw, _ = openai().transform_request(conversation(), response_format=response_format)
    assert json.loads(raw)['response_format'] == response_format


def test_json_mode_flag_still_requests_a_json_object():
    raw, _ = openai().transform_request(conversation(), json_mode=True)
    assert json.loads(raw)['response_format'] == {'type': 'json_object'}


@pytest.mark.parametrize('make, native', [
    (openai, {'response_format': {'type': 'json_object'}}),
    (anthropic, {'output_config': {'format': {'type': 'json_schema', 'schema': {'type': 'object'}}}}),
    (anthropic, {'output_format': {'type': 'json_schema', 'schema': {'type': 'object'}}}),
    (google, {'response_mime_type': 'application/json'}),
    (google, {'response_json_schema': {'type': 'object'}}),
])
def test_schema_option_and_a_native_format_together_are_rejected(make, native):
    llm = make()
    transform = getattr(llm, 'transform_request')
    with pytest.raises(RequestOptionsError) as raised:
        transform(conversation(), structured_output=SPEC, **native)
    assert raised.value.error_code == 'INVALID_REQUEST_OPTIONS'


@pytest.mark.parametrize('make, path', [
    (openai, ('response_format', 'json_schema', 'schema')),
    (anthropic, ('output_config', 'format', 'schema')),
    (google, ('generationConfig', 'responseFormat', 'text', 'schema')),
])
def test_engine_default_schema_is_mapped_and_never_forwarded_raw(make, path):
    llm = make(structured_output={'name': 'city_facts', 'schema': SCHEMA})
    body = json.loads(llm.transform_request(conversation())[0])
    value = body
    for key in path:
        value = value[key]
    assert value == SCHEMA
    assert 'structured_output' not in json.dumps(body)


def test_call_time_none_turns_off_an_engine_default_schema():
    llm = openai(structured_output=SPEC)
    body = json.loads(llm.transform_request(conversation(), structured_output=None)[0])
    assert 'response_format' not in body and 'structured_output' not in body


def test_chat_completions_name_rule_is_checked_before_sending():
    with pytest.raises(RequestOptionsError):
        openai().transform_request(conversation(), structured_output=StructuredOutput(name='city facts', schema=SCHEMA))


@pytest.mark.parametrize('schema', [{'type': 'not-a-type'}, {'properties': []}])
def test_invalid_json_schema_is_rejected_when_built(schema):
    with pytest.raises(ValueError):
        StructuredOutput(schema=schema)


# ─── validate_structured_output ───────────────────────────────────────────

ORDER = {
    'type': 'object',
    'properties': {
        'customer': {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']},
        'items': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {'sku': {'type': 'string'}, 'qty': {'type': 'integer', 'minimum': 1}},
            'required': ['sku', 'qty'],
        }},
        'notes by clerk': {'type': 'string'},
    },
    'required': ['customer', 'items'],
}


def test_valid_reply_returns_the_parsed_object_from_text_response_or_value(provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(CHAT_COMPLETION)
    response = openai().generate(conversation(), structured_output=SPEC)
    assert validate_structured_output(response, SPEC) == PARSED
    assert validate_structured_output(ANSWER, SCHEMA) == PARSED
    assert validate_structured_output(ANSWER.encode(), SCHEMA) == PARSED
    assert validate_structured_output(PARSED, SPEC) == PARSED


@pytest.mark.parametrize('document, json_path, validator', [
    ({'customer': {'name': 'Ana'}, 'items': [{'sku': 'a', 'qty': 1}, {'sku': 'b', 'qty': 'two'}]},
     '$.items[1].qty', 'type'),
    ({'customer': {'name': 'Ana'}, 'items': [{'sku': 'a', 'qty': 0}]}, '$.items[0].qty', 'minimum'),
    ({'customer': {}, 'items': []}, '$.customer', 'required'),
    ({'customer': {'name': 'Ana'}, 'items': [], 'notes by clerk': 7}, '$["notes by clerk"]', 'type'),
])
def test_mismatch_carries_the_json_path_that_failed(document, json_path, validator):
    with pytest.raises(StructuredOutputValidationError) as raised:
        validate_structured_output(json.dumps(document), ORDER)
    error = raised.value
    assert error.json_path == json_path
    assert error.validator == validator
    assert error.error_code == 'STRUCTURED_OUTPUT_INVALID'
    assert error.schema_path.startswith('properties/')


def test_missing_property_is_named_in_the_reason():
    with pytest.raises(StructuredOutputValidationError) as raised:
        validate_structured_output({'customer': {}, 'items': []}, ORDER)
    assert raised.value.reason == "'name' is a required property"


def test_reason_does_not_quote_the_value():
    with pytest.raises(StructuredOutputValidationError) as raised:
        validate_structured_output({'customer': {'name': 'Ana'}, 'items': [{'sku': 'a', 'qty': 'SECRET-VALUE'}]},
                                   ORDER)
    assert 'SECRET-VALUE' not in str(raised.value)
    assert 'SECRET-VALUE' in raised.value.detail


@pytest.mark.parametrize('text', ['{"city": "Paris",', '```json\n{"city": "Paris", "population": 1}\n```', ''])
def test_text_that_is_not_json_fails_at_the_root(text):
    with pytest.raises(StructuredOutputValidationError) as raised:
        validate_structured_output(text, SCHEMA)
    assert raised.value.json_path == '$'
    assert raised.value.reason.startswith('not valid JSON')


def test_refusal_and_missing_content_fail_without_parsing(provider_wire):
    wire = provider_wire('engine_openai')
    refusal = json.loads(json.dumps(CHAT_COMPLETION))
    refusal['choices'][0]['message'] = {'role': 'assistant', 'content': None,
                                        'refusal': "I'm sorry, I cannot assist with that request."}
    wire.replies.append(refusal)
    with pytest.raises(StructuredOutputValidationError) as raised:
        validate_structured_output(openai().generate(conversation(), structured_output=SPEC), SPEC)
    assert raised.value.reason == 'the model refused to answer'
