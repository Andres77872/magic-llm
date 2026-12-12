"""A tool call's ``extra_content`` (Google's OpenAI-compatible convention).

Gemini 3 rejects a function call of the current turn sent back without its
``thoughtSignature``. A caller that continues a turn from a serialized
response (over HTTP) only has the OpenAI-shaped tool call, so the signature
rides on it as ``extra_content.google.thought_signature`` and comes back in
the same place (https://ai.google.dev/gemini-api/docs/thought-signatures).
"""
import asyncio
import json

import pytest

from magic_llm.engine.engine_anthropic import EngineAnthropic
from magic_llm.engine.engine_cloudflare import EngineCloudFlare
from magic_llm.engine.engine_google import EngineGoogle, SKIP_THOUGHT_SIGNATURE_VALIDATION
from magic_llm.engine.openai_adapters import ProviderOpenAI
from magic_llm.engine.openai_adapters.responses import OpenAIResponsesAdapter
from magic_llm.engine.tooling import (
    StreamIterationSummary,
    accumulate_stream_chunk,
    extract_tool_calls,
    stream_summary_tool_calls,
)
from magic_llm.model import ModelChat

SCHEMA = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city.',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
SIGNED = {'google': {'thought_signature': 'opaque-signature'}}


def gemini_reply(*parts):
    return {'candidates': [{'content': {'role': 'model', 'parts': list(parts)}, 'finishReason': 'STOP'}],
            'usageMetadata': {}, 'responseId': 'r1', 'modelVersion': 'gemini-3.8-flash'}


def call_part(name='get_weather', call_id='c1', signature=None, **args):
    part = {'functionCall': {'id': call_id, 'name': name, 'args': args or {'city': 'Bogota'}}}
    if signature is not None:
        part['thoughtSignature'] = signature
    return part


def tool_call(call_id='c1', name='get_weather', extra_content=None, **arguments):
    call = {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments or {'city': 'Bogota'})}}
    if extra_content is not None:
        call['extra_content'] = extra_content
    return call


def continuation(*calls):
    """A conversation as a caller sends it back: the user turn, the tool calls, their results."""
    chat = ModelChat()
    chat.add_user_message('What is the weather in Bogota?')
    chat.messages.append({'role': 'assistant', 'content': None, 'tool_calls': list(calls)})
    for call in calls:
        chat.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': '{"temp_c": 17}'})
    return chat


def google_payload(chat, mode='sync'):
    engine = EngineGoogle(api_key='test', model='gemini-3.8-flash')
    if mode == 'sync':
        return engine.prepare_data_sync(chat, tools=[SCHEMA])[2]
    return asyncio.run(engine.prepare_data(chat, tools=[SCHEMA]))[2]


def model_call_parts(payload):
    return [part for content in payload['contents'] if content['role'] == 'model'
            for part in content['parts'] if 'functionCall' in part]


# Output: the signature leaves the process on the tool call.

def test_response_tool_call_carries_the_signature_as_extra_content():
    response = EngineGoogle(api_key='test', model='gemini-3.8-flash').process_generate(
        gemini_reply(call_part(signature='opaque-signature')))
    (call,) = response.choices[0].message.tool_calls
    assert call.extra_content == SIGNED
    assert json.loads(response.model_dump_json())['choices'][0]['message']['tool_calls'][0] == {
        'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Bogota"}'},
        'extra_content': SIGNED}
    # The native part stays in process only.
    assert 'provider_metadata' not in response.model_dump()['choices'][0]['message']['tool_calls'][0]


def test_unsigned_tool_call_has_no_extra_content_key():
    response = EngineGoogle(api_key='test', model='gemini-3.8-flash').process_generate(
        gemini_reply(call_part(signature='opaque-signature'), call_part(call_id='c2', city='Lima')))
    first, second = response.model_dump()['choices'][0]['message']['tool_calls']
    assert first['extra_content'] == SIGNED
    assert 'extra_content' not in second
    assert 'extra_content' not in json.loads(response.model_dump_json())['choices'][0]['message']['tool_calls'][1]


def test_stream_tool_call_delta_carries_the_signature_as_extra_content():
    chunk = EngineGoogle(api_key='test', model='gemini-3.8-flash').prepare_stream_response(
        'data: ' + json.dumps(gemini_reply(call_part(signature='opaque-signature'))))
    (call,) = json.loads(chunk.model_dump_json())['choices'][0]['delta']['tool_calls']
    assert call['extra_content'] == SIGNED
    assert call['id'] == 'c1' and call['function']['name'] == 'get_weather'


# Input: the signature, or Google's documented placeholder, goes back on the part.

@pytest.mark.parametrize('mode', ['sync', 'async'])
def test_extra_content_signature_is_sent_back_on_the_function_call_part(mode):
    payload = google_payload(continuation(tool_call(extra_content=SIGNED)), mode)
    (part,) = model_call_parts(payload)
    assert part == {'functionCall': {'id': 'c1', 'name': 'get_weather', 'args': {'city': 'Bogota'}},
                    'thoughtSignature': 'opaque-signature'}


@pytest.mark.parametrize('mode', ['sync', 'async'])
def test_serialized_response_round_trip_keeps_the_signature(mode):
    """The HTTP case: turn 1 is serialized, the caller sends its tool calls back as JSON."""
    response = EngineGoogle(api_key='test', model='gemini-3.8-flash').process_generate(
        gemini_reply(call_part(signature='opaque-signature'), call_part(call_id='c2', city='Lima')))
    wire_calls = json.loads(response.model_dump_json())['choices'][0]['message']['tool_calls']
    parts = model_call_parts(google_payload(continuation(*wire_calls), mode))
    assert [part.get('thoughtSignature') for part in parts] == ['opaque-signature', None]


def test_native_part_is_preferred_over_extra_content():
    call = tool_call(extra_content={'google': {'thought_signature': 'from-the-wire'}})
    call['provider_metadata'] = {'gemini_part': call_part(signature='native-signature')}
    (part,) = model_call_parts(google_payload(continuation(call)))
    assert part['thoughtSignature'] == 'native-signature'


def test_calls_gemini_did_not_make_get_the_documented_placeholder_on_the_first_call():
    payload = google_payload(continuation(tool_call('a'), tool_call('b', city='Lima')))
    first, second = model_call_parts(payload)
    assert SKIP_THOUGHT_SIGNATURE_VALIDATION == 'context_engineering_is_the_way_to_go'
    assert first['thoughtSignature'] == SKIP_THOUGHT_SIGNATURE_VALIDATION
    assert 'thoughtSignature' not in second


def test_parallel_calls_signed_by_gemini_get_no_placeholder():
    payload = google_payload(continuation(tool_call('a', extra_content=SIGNED), tool_call('b', city='Lima')))
    first, second = model_call_parts(payload)
    assert first['thoughtSignature'] == 'opaque-signature'
    assert 'thoughtSignature' not in second


def test_extra_content_never_reaches_the_gemini_payload_as_a_key():
    payload = google_payload(continuation(tool_call(extra_content=SIGNED)))
    assert 'extra_content' not in json.dumps(payload)


# Other providers: the key is ignored and never sent.

def test_openai_compatible_wire_drops_extra_content():
    payload = json.loads(ProviderOpenAI(api_key='test', model='fake').prepare_data(
        continuation(tool_call(extra_content=SIGNED)), tools=[SCHEMA])[0])
    assert payload['messages'][1]['tool_calls'] == [tool_call()]
    assert 'extra_content' not in json.dumps(payload)


def test_openai_responses_wire_drops_extra_content():
    adapter = OpenAIResponsesAdapter(ProviderOpenAI(api_key='test', model='fake'))
    payload = json.loads(adapter.transform_request(continuation(tool_call(extra_content=SIGNED)), tools=[SCHEMA])[0])
    assert 'extra_content' not in json.dumps(payload) and 'opaque-signature' not in json.dumps(payload)


def test_anthropic_wire_drops_extra_content():
    payload = json.loads(EngineAnthropic(api_key='test', model='fake').prepare_data(
        continuation(tool_call(extra_content=SIGNED)), tools=[SCHEMA])[0])
    assert 'extra_content' not in json.dumps(payload) and 'opaque-signature' not in json.dumps(payload)
    assert payload['messages'][1]['content'] == [
        {'type': 'tool_use', 'id': 'c1', 'name': 'get_weather', 'input': {'city': 'Bogota'}}]


def test_cloudflare_wire_drops_extra_content():
    chat = continuation(tool_call(extra_content=SIGNED))
    chat.add_user_message('Thanks')
    payload = json.loads(EngineCloudFlare(api_key='test', account_id='acct', model='fake').prepare_data(chat)[0])
    assert payload['messages'][1]['tool_calls'] == [tool_call()]
    assert 'extra_content' not in json.dumps(payload)


# In process: the agent loop's copies keep it, as they keep provider_metadata.

def test_extract_tool_calls_keeps_extra_content():
    response = EngineGoogle(api_key='test', model='gemini-3.8-flash').process_generate(
        gemini_reply(call_part(signature='opaque-signature')))
    (call,) = extract_tool_calls(response)
    assert call.extra_content == SIGNED


def test_stream_summary_keeps_extra_content():
    engine = EngineGoogle(api_key='test', model='gemini-3.8-flash')
    summary = StreamIterationSummary()
    accumulate_stream_chunk(summary, engine.prepare_stream_response(
        'data: ' + json.dumps(gemini_reply(call_part(signature='opaque-signature')))))
    (call,) = stream_summary_tool_calls(summary)
    assert call.extra_content == SIGNED


# The OpenAI shape lets an assistant message that calls tools omit ``content``.

@pytest.mark.parametrize('mode', ['sync', 'async'])
def test_google_takes_a_tool_call_message_without_content(mode):
    chat = continuation(tool_call(extra_content=SIGNED))
    del chat.messages[1]['content']
    (part,) = model_call_parts(google_payload(chat, mode))
    assert part['thoughtSignature'] == 'opaque-signature'
    assert [content['role'] for content in google_payload(chat, mode)['contents']] == ['user', 'model', 'user']


def test_anthropic_takes_a_tool_call_message_without_content():
    chat = continuation(tool_call())
    del chat.messages[1]['content']
    payload = json.loads(EngineAnthropic(api_key='test', model='fake').prepare_data(chat, tools=[SCHEMA])[0])
    assert payload['messages'][1]['content'] == [
        {'type': 'tool_use', 'id': 'c1', 'name': 'get_weather', 'input': {'city': 'Bogota'}}]
