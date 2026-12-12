"""Every engine sends a system or developer message wherever it is, or refuses
the conversation before sending; never a raw ``KeyError``.

Request shapes follow each provider's documentation:

* Cohere v1 chat: https://docs.cohere.com/v1/reference/chat (``preamble``,
  ``chat_history`` with ``USER`` / ``CHATBOT`` / ``SYSTEM`` turns,
  ``message``), stream events https://docs.cohere.com/v1/reference/chat-stream
* Anthropic Messages: https://platform.claude.com/docs/en/api/messages
  (top-level ``system``)
* Gemini: ``systemInstruction``
* Amazon Nova: https://docs.aws.amazon.com/nova/latest/userguide/complete-request-schema.html
  (top-level ``system`` list, ``user`` / ``assistant`` messages)
"""
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.engine.amazon_adapters.amazon_nova import ProviderAmazonNova
from magic_llm.exception.ChatException import (
    ChatException, ProviderProtocolError, UnsupportedFeatureError,
)
from magic_llm.model import ModelChat


def mid_conversation_system(first_role='system', later_role='system'):
    chat = ModelChat()
    chat.add_message(first_role, 'Answer briefly.')
    chat.add_user_message('Weather in Paris?')
    chat.add_assistant_message('Sunny.')
    chat.add_message(later_role, 'From now on answer in French.')
    chat.add_user_message('And tomorrow?')
    return chat


# ─── Cohere v1 ─────────────────────────────────────────────────────────────


def cohere():
    return MagicLLM(engine='cohere', model='command-r-plus', private_key='test-only', retries=1).llm


COHERE_META = {'tokens': {'input_tokens': 8, 'output_tokens': 2}}


def cohere_reply(mode, *middle_events):
    response = {'text': 'Ensoleillé', 'generation_id': 'gen-1', 'response_id': 'resp-1',
                'finish_reason': 'COMPLETE', 'meta': COHERE_META}
    if 'stream' not in mode:
        return response
    events = [{'event_type': 'stream-start', 'generation_id': 'gen-1'}, *middle_events,
              {'event_type': 'text-generation', 'text': 'Ensoleillé'},
              {'event_type': 'stream-end', 'finish_reason': 'COMPLETE', 'response': response}]
    return [json.dumps(event) for event in events]


@pytest.mark.parametrize('first_role, later_role', [('system', 'system'), ('developer', 'developer')])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_keeps_a_later_system_message_in_place(mode, first_role, later_role, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(mode))
    await call(cohere(), mid_conversation_system(first_role, later_role), mode)
    sent = wire.requests[0]
    assert sent['preamble'] == 'Answer briefly.'
    assert sent['chat_history'] == [
        {'role': 'USER', 'message': 'Weather in Paris?'},
        {'role': 'CHATBOT', 'message': 'Sunny.'},
        {'role': 'SYSTEM', 'message': 'From now on answer in French.'},
    ]
    assert sent['message'] == 'And tomorrow?'
    assert 'messages' not in sent


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_without_a_leading_system_message_sends_no_preamble(mode, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(mode))
    chat = ModelChat()
    chat.add_user_message('Hi')
    await call(cohere(), chat, mode)
    assert 'preamble' not in wire.requests[0]
    assert (wire.requests[0]['chat_history'], wire.requests[0]['message']) == ([], 'Hi')


def tool_turn():
    chat = ModelChat('Answer briefly.')
    chat.add_user_message('Weather in Paris?')
    chat.add_tool_call_message([{'id': 'call_1', 'type': 'function',
                                 'function': {'name': 'get_weather', 'arguments': '{"location": "Paris"}'}}])
    chat.add_tool_result('call_1', 'Sunny')
    chat.add_user_message('Thanks')
    return chat


def ends_with_assistant():
    chat = ModelChat('Answer briefly.')
    chat.add_user_message('Weather in Paris?')
    chat.add_assistant_message('It is')
    return chat


@pytest.mark.parametrize('conversation', [tool_turn, ends_with_assistant])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_refuses_what_the_v1_api_cannot_take_before_sending(mode, conversation, provider_wire):
    wire = provider_wire('engine_cohere')
    with pytest.raises(UnsupportedFeatureError) as raised:
        await call(cohere(), conversation(), mode)
    assert wire.requests == []
    assert raised.value.error_code == 'PROVIDER_FEATURE_UNSUPPORTED'


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_cohere_stream_skips_events_without_reply_text(mode, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(
        mode,
        {'event_type': 'search-queries-generation', 'search_queries': [{'text': 'paris weather'}]},
        {'event_type': 'search-results', 'documents': [], 'search_results': []},
        {'event_type': 'citation-generation', 'citations': []},
        {'event_type': 'debug', 'prompt': 'internal'},
        {'event_type': 'a-future-event', 'data': {}},
    ))
    chunks = await call(cohere(), mid_conversation_system(), mode)
    assert ''.join(chunk.choices[0].delta.content or '' for chunk in chunks) == 'Ensoleillé'
    assert chunks[-1].choices[0].finish_reason == 'stop'
    assert chunks[-1].usage.provider_usage == COHERE_META


@pytest.mark.parametrize('event', [
    {'event_type': 'tool-calls-generation', 'tool_calls': [{'name': 'get_weather', 'parameters': {}}]},
    {'event_type': 'tool-calls-chunk', 'tool_call_delta': {'index': 0, 'name': 'get_weather'}},
])
@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_cohere_stream_tool_call_without_tools_fails_loudly(mode, event, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append([json.dumps({'event_type': 'stream-start', 'generation_id': 'gen-1'}), json.dumps(event)])
    with pytest.raises(ChatException) as raised:
        await call(cohere(), mid_conversation_system(), mode)
    assert isinstance(raised.value.__cause__, ProviderProtocolError)


# ─── Anthropic ─────────────────────────────────────────────────────────────


def anthropic_reply(mode):
    usage = {'input_tokens': 10, 'output_tokens': 2}
    if 'stream' not in mode:
        return {'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
                'content': [{'type': 'text', 'text': 'Ensoleillé'}], 'stop_reason': 'end_turn',
                'stop_sequence': None, 'usage': usage}
    return sse(
        {'type': 'message_start', 'message': {'id': 'msg_01', 'type': 'message', 'role': 'assistant',
                                              'content': [], 'model': 'claude-opus-5-5', 'usage': usage}},
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Ensoleillé'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 2}},
        {'type': 'message_stop'}, named=True)


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_sends_every_system_and_developer_message_as_system_in_order(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply(mode))
    chat = mid_conversation_system('system', 'developer')
    chat.add_message('system', [{'type': 'text', 'text': 'Use'}, {'type': 'text', 'text': 'Celsius.'}])
    chat.add_user_message('Please.')
    llm = MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=1).llm
    await call(llm, chat, mode)
    sent = wire.requests[0]
    system = sent['system'] if isinstance(sent['system'], str) else ''.join(b['text'] for b in sent['system'])
    assert system == 'Answer briefly.\n\nFrom now on answer in French.\n\nUse\n\nCelsius.'
    assert {message['role'] for message in sent['messages']} == {'user', 'assistant'}


# ─── Gemini ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_sends_developer_messages_as_system_instruction(mode, provider_wire):
    payload = {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Ensoleillé'}]},
                               'finishReason': 'STOP', 'index': 0}],
               'usageMetadata': {'promptTokenCount': 10, 'candidatesTokenCount': 2, 'totalTokenCount': 12}}
    wire = provider_wire('engine_google')
    wire.replies.append(sse(payload) if 'stream' in mode else payload)
    llm = MagicLLM(engine='google', model='gemini-3.8-flash', private_key='test-only', retries=1).llm
    await call(llm, mid_conversation_system('developer', 'developer'), mode)
    sent = wire.requests[0]
    assert sent['systemInstruction'] == {
        'parts': [{'text': 'Answer briefly.\n\nFrom now on answer in French.'}]}
    assert [content['role'] for content in sent['contents']] == ['user', 'model', 'user']


# ─── Amazon Nova ───────────────────────────────────────────────────────────


def test_nova_sends_system_and_developer_messages_as_the_system_list():
    nova = ProviderAmazonNova(model='amazon.nova-lite-v1:0')
    body = json.loads(nova.transform_request(mid_conversation_system('system', 'developer')))
    assert body['system'] == [{'text': 'Answer briefly.'}, {'text': 'From now on answer in French.'}]
    assert body['messages'] == [
        {'role': 'user', 'content': [{'text': 'Weather in Paris?'}]},
        {'role': 'assistant', 'content': [{'text': 'Sunny.'}]},
        {'role': 'user', 'content': [{'text': 'And tomorrow?'}]},
    ]


def test_nova_refuses_tool_turns_before_sending():
    with pytest.raises(UnsupportedFeatureError):
        ProviderAmazonNova(model='amazon.nova-lite-v1:0').transform_request(tool_turn())
