"""Reasoning is its own output: ``reasoning_content``, never part of ``content``.

Fixtures are named after the provider payloads they reproduce (Anthropic
``message`` / ``content_block_*`` events, Gemini ``GenerateContentResponse``,
OpenAI-compatible ``chat.completion`` / ``chat.completion.chunk``, Mistral
content chunks, OpenAI Responses ``reasoning`` items).
"""
import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.agent.agent_loop import AgentLoop
from magic_llm.agent.async_agent_loop import AsyncAgentLoop
from magic_llm.engine.attempt_control import ProviderStreamInterrupted
from magic_llm.exception.ChatException import ChatException, UnsupportedFeatureError
from magic_llm.model import ModelChat
from magic_llm.output_controls import ReasoningConfig
from magic_llm.util.private_limits import PrivateRequestLimits

THINKING = 'The user wants the weather in Paris. I have get_weather; call it.'
SIGNATURE = 'WaUjzkypQ2mUEVM36O2Txu5Z2CkSGbmT'
REDACTED = 'EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP'
TOOL = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather for a city',
        'parameters': {'type': 'object', 'properties': {'location': {'type': 'string'}}, 'required': ['location']}}}


def conversation(text='What is the weather in Paris?'):
    chat = ModelChat('You are helpful.')
    chat.add_user_message(text)
    return chat


def joined(chunks, field):
    return ''.join(getattr(chunk.choices[0].delta, field) or '' for chunk in chunks)


# ─── Anthropic ────────────────────────────────────────────────────────────

ANTHROPIC_MESSAGE_THINKING_TEXT_TOOL_USE = {
    'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
    'content': [
        {'type': 'thinking', 'thinking': THINKING, 'signature': SIGNATURE},
        {'type': 'text', 'text': 'Let me check '},
        {'type': 'text', 'text': 'the weather.'},
        {'type': 'tool_use', 'id': 'toolu_01', 'name': 'get_weather', 'input': {'location': 'Paris'}},
    ],
    'stop_reason': 'tool_use', 'stop_sequence': None,
    'usage': {'input_tokens': 40, 'output_tokens': 30},
}
ANTHROPIC_MESSAGE_END_TURN = {
    'id': 'msg_02', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
    'content': [{'type': 'thinking', 'thinking': 'It is sunny.', 'signature': 'c2Vjb25k'},
                {'type': 'text', 'text': 'It is sunny in Paris.'}],
    'stop_reason': 'end_turn', 'stop_sequence': None,
    'usage': {'input_tokens': 60, 'output_tokens': 10},
}


def anthropic_events(message):
    """The ``message_start`` … ``message_stop`` stream of a complete message."""
    events = [{'type': 'message_start', 'message': {**message, 'content': [], 'stop_reason': None,
                                                   'usage': {'input_tokens': message['usage']['input_tokens'],
                                                             'output_tokens': 1}}}]
    for index, block in enumerate(message['content']):
        kind = block['type']
        if kind == 'thinking':
            events.append({'type': 'content_block_start', 'index': index,
                           'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''}})
            half = len(block['thinking']) // 2
            for piece in (block['thinking'][:half], block['thinking'][half:]):
                events.append({'type': 'content_block_delta', 'index': index,
                               'delta': {'type': 'thinking_delta', 'thinking': piece}})
            events.append({'type': 'content_block_delta', 'index': index,
                           'delta': {'type': 'signature_delta', 'signature': block['signature']}})
        elif kind == 'redacted_thinking':
            events.append({'type': 'content_block_start', 'index': index, 'content_block': copy.deepcopy(block)})
        elif kind == 'text':
            events.append({'type': 'content_block_start', 'index': index,
                           'content_block': {'type': 'text', 'text': ''}})
            events.append({'type': 'content_block_delta', 'index': index,
                           'delta': {'type': 'text_delta', 'text': block['text']}})
        elif kind == 'tool_use':
            events.append({'type': 'content_block_start', 'index': index,
                           'content_block': {'type': 'tool_use', 'id': block['id'], 'name': block['name'], 'input': {}}})
            events.append({'type': 'content_block_delta', 'index': index,
                           'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}})
        events.append({'type': 'content_block_stop', 'index': index})
    events.append({'type': 'message_delta', 'delta': {'stop_reason': message['stop_reason'], 'stop_sequence': None},
                   'usage': {'output_tokens': message['usage']['output_tokens']}})
    events.append({'type': 'message_stop'})
    return sse(*events, named=True)


def anthropic(**kwargs):
    return MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=1, **kwargs).llm


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_anthropic_message_keeps_every_text_block_and_maps_thinking(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(ANTHROPIC_MESSAGE_THINKING_TEXT_TOOL_USE)
    response = await call(anthropic(), conversation(), mode, tools=[TOOL])
    assert response.content == 'Let me check the weather.'
    assert response.reasoning_content == THINKING
    assert response.choices[0].message.reasoning_content == THINKING
    assert THINKING not in response.content
    assert [(c.id, c.function.name, json.loads(c.function.arguments)) for c in response.tool_calls] == [
        ('toolu_01', 'get_weather', {'location': 'Paris'})]
    assert response.finish_reason == 'tool_calls'


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_anthropic_stream_delivers_thinking_deltas_as_reasoning(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_events(ANTHROPIC_MESSAGE_THINKING_TEXT_TOOL_USE))
    chunks = await call(anthropic(), conversation(), mode, tools=[TOOL])
    assert joined(chunks, 'reasoning_content') == THINKING
    assert joined(chunks, 'content') == 'Let me check the weather.'
    calls = [call for chunk in chunks for call in chunk.choices[0].delta.tool_calls or []]
    assert calls[0].id == 'toolu_01' and calls[0].function.name == 'get_weather'
    assert ''.join(c.function.arguments or '' for c in calls) == '{"location": "Paris"}'
    assert chunks[-1].choices[0].finish_reason == 'tool_calls'


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_redacted_thinking_adds_no_text(mode, provider_wire):
    message = copy.deepcopy(ANTHROPIC_MESSAGE_END_TURN)
    message['content'].insert(0, {'type': 'redacted_thinking', 'data': REDACTED})
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_events(message) if 'stream' in mode else message)
    result = await call(anthropic(), conversation(), mode)
    if 'stream' in mode:
        assert joined(result, 'reasoning_content') == 'It is sunny.'
        assert joined(result, 'content') == 'It is sunny in Paris.'
    else:
        assert result.reasoning_content == 'It is sunny.'
        assert result.content == 'It is sunny in Paris.'
    assert REDACTED not in json.dumps([c.model_dump() for c in result] if 'stream' in mode else result.model_dump())


def run_loop(loop, mode, chat):
    if mode == 'generate':
        return loop.run(None, initial_chat=chat)
    if mode == 'stream':
        return list(loop.stream(None, initial_chat=chat))
    if mode == 'async_generate':
        return asyncio.run(loop.run(initial_chat=chat))

    async def collect():
        return [chunk async for chunk in loop.stream(initial_chat=chat)]
    return asyncio.run(collect())


@pytest.mark.parametrize('redacted', [False, True], ids=['thinking', 'with-redacted'])
@pytest.mark.parametrize('mode', CALL_MODES)
def test_anthropic_tool_loop_sends_thinking_blocks_back_unmodified(mode, redacted, provider_wire):
    first = copy.deepcopy(ANTHROPIC_MESSAGE_THINKING_TEXT_TOOL_USE)
    if redacted:
        first['content'].insert(1, {'type': 'redacted_thinking', 'data': REDACTED})
    wire = provider_wire('engine_anthropic')
    stream = 'stream' in mode
    wire.replies.extend([anthropic_events(first) if stream else first,
                         anthropic_events(ANTHROPIC_MESSAGE_END_TURN) if stream else ANTHROPIC_MESSAGE_END_TURN])
    seen = []
    hooks = SimpleNamespace(on_llm_response=lambda response, state: seen.append(response))
    cls = AsyncAgentLoop if mode.startswith('async') else AgentLoop
    loop = cls(SimpleNamespace(llm=anthropic()), tools=[TOOL], hooks=hooks, builtin_todo_tools=False,
               tool_functions={'get_weather': lambda location: f'Sunny in {location}'})
    run_loop(loop, mode, conversation())

    assert len(wire.requests) == 2
    assistant = wire.requests[1]['messages'][-2]
    expected = copy.deepcopy(first['content'])
    if stream:
        # A streamed text block is rebuilt from its deltas.
        expected = [{'type': 'text', 'text': block['text']} if block['type'] == 'text' else block
                    for block in expected]
    assert assistant == {'role': 'assistant', 'content': expected}
    assert wire.requests[1]['messages'][-1]['content'][0]['type'] == 'tool_result'
    assert [response.reasoning_content for response in seen] == [THINKING, 'It is sunny.']


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_anthropic_error_event_fails_the_stream(mode, provider_wire):
    error = {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}
    start = {'type': 'message_start', 'message': {'id': 'msg_03', 'type': 'message', 'role': 'assistant',
                                                  'content': [], 'model': 'claude-opus-5-5',
                                                  'usage': {'input_tokens': 5, 'output_tokens': 1}}}
    text = [{'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Partial'}}]
    wire = provider_wire('engine_anthropic')
    wire.replies.append(sse(start, error, named=True))
    with pytest.raises(ChatException) as raised:
        await call(anthropic(), conversation(), mode)
    assert raised.value.error_code == 'STREAM_GENERATION_ERROR'

    wire.replies.append(sse(start, *text, error, named=True))
    with pytest.raises(ProviderStreamInterrupted):
        await call(anthropic(), conversation(), mode)


# ─── Gemini ───────────────────────────────────────────────────────────────

THOUGHT_SUMMARY = '**Adding the numbers**\n\nTwo plus two is four.'
USAGE_METADATA = {'promptTokenCount': 10, 'candidatesTokenCount': 5, 'thoughtsTokenCount': 20, 'totalTokenCount': 35}
GENERATE_CONTENT_RESPONSE_THOUGHT_AND_TEXT = {
    'candidates': [{'content': {'role': 'model', 'parts': [
        {'text': THOUGHT_SUMMARY, 'thought': True},
        {'text': 'The answer is 4.', 'thoughtSignature': 'c2lnbmF0dXJl'},
    ]}, 'finishReason': 'STOP', 'index': 0}],
    'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-1',
}
GENERATE_CONTENT_RESPONSE_THOUGHT_AND_FUNCTION_CALL = {
    'candidates': [{'content': {'role': 'model', 'parts': [
        {'text': 'Need the weather tool.', 'thought': True},
        {'text': 'Checking.'},
        {'functionCall': {'id': 'fc_1', 'name': 'get_weather', 'args': {'location': 'Paris'}},
         'thoughtSignature': 'PFNpZ25hdHVyZSBBPg=='},
    ]}, 'finishReason': 'STOP', 'index': 0}],
    'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-2',
}
GENERATE_CONTENT_STREAM_THOUGHT_TEXT_MAX_TOKENS = sse(
    {'candidates': [{'content': {'role': 'model', 'parts': [{'text': '**Adding the numbers**\n\n', 'thought': True}]},
                     'index': 0}], 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-3'},
    {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Two plus two is four.', 'thought': True}]},
                     'index': 0}], 'usageMetadata': {'promptTokenCount': 10, 'totalTokenCount': 10},
     'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-3'},
    {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'The answer '}, {'text': 'is 4'}]},
                     'finishReason': 'MAX_TOKENS', 'index': 0}],
     'usageMetadata': USAGE_METADATA, 'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-3'},
)
GENERATE_CONTENT_RESPONSE_PROMPT_BLOCKED = {
    'promptFeedback': {'blockReason': 'PROHIBITED_CONTENT', 'safetyRatings': [
        {'category': 'HARM_CATEGORY_DANGEROUS_CONTENT', 'probability': 'HIGH', 'blocked': True}]},
    'usageMetadata': {'promptTokenCount': 8, 'totalTokenCount': 8},
    'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-4',
}
GENERATE_CONTENT_RESPONSE_CANDIDATE_SAFETY = {
    'candidates': [{'finishReason': 'SAFETY', 'index': 0, 'safetyRatings': [
        {'category': 'HARM_CATEGORY_HARASSMENT', 'probability': 'HIGH', 'blocked': True}]}],
    'usageMetadata': {'promptTokenCount': 8, 'totalTokenCount': 8},
    'modelVersion': 'gemini-3.8-flash', 'responseId': 'resp-5',
}


def google(**kwargs):
    return MagicLLM(engine='google', model='gemini-3.8-flash', private_key='test-only', retries=1, **kwargs).llm


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_gemini_thought_parts_are_reasoning_not_content(mode, provider_wire):
    wire = provider_wire('engine_google')
    wire.replies.append(GENERATE_CONTENT_RESPONSE_THOUGHT_AND_TEXT)
    response = await call(google(), conversation('2+2?'), mode, thinking_config={'includeThoughts': True})
    assert response.content == 'The answer is 4.'
    assert response.reasoning_content == THOUGHT_SUMMARY
    assert response.gemini_parts == GENERATE_CONTENT_RESPONSE_THOUGHT_AND_TEXT['candidates'][0]['content']['parts']
    assert response.usage.completion_tokens_details.reasoning_tokens == 20


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_gemini_reasoning_text_and_function_call_in_one_response(mode, provider_wire):
    wire = provider_wire('engine_google')
    wire.replies.append(GENERATE_CONTENT_RESPONSE_THOUGHT_AND_FUNCTION_CALL)
    response = await call(google(), conversation(), mode, tools=[TOOL])
    assert response.reasoning_content == 'Need the weather tool.'
    assert response.content == 'Checking.'
    assert [(c.id, c.function.name) for c in response.tool_calls] == [('fc_1', 'get_weather')]
    assert response.tool_calls[0].provider_metadata['gemini_part']['thoughtSignature'] == 'PFNpZ25hdHVyZSBBPg=='


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_gemini_stream_separates_thoughts_and_reports_finish_reason(mode, provider_wire):
    wire = provider_wire('engine_google')
    wire.replies.append(GENERATE_CONTENT_STREAM_THOUGHT_TEXT_MAX_TOKENS)
    chunks = await call(google(), conversation('2+2?'), mode)
    assert joined(chunks, 'reasoning_content') == THOUGHT_SUMMARY
    assert joined(chunks, 'content') == 'The answer is 4'
    assert [chunk.choices[0].finish_reason for chunk in chunks] == [None, None, 'length']
    assert chunks[-1].usage.total_tokens == 35


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_blocked_prompt_ends_with_content_filter(mode, provider_wire):
    wire = provider_wire('engine_google')
    reply = GENERATE_CONTENT_RESPONSE_PROMPT_BLOCKED
    wire.replies.append(sse(reply) if 'stream' in mode else reply)
    result = await call(google(), conversation(), mode)
    if 'stream' in mode:
        assert [chunk.choices[0].finish_reason for chunk in result] == ['content_filter']
        assert joined(result, 'content') == ''
        assert result[0].extras == {'prompt_block_reason': 'PROHIBITED_CONTENT'}
    else:
        assert result.finish_reason == 'content_filter'
        assert result.content is None and result.reasoning_content is None
        assert result.provider_extra == {'prompt_block_reason': 'PROHIBITED_CONTENT'}
        assert result.usage.prompt_tokens == 8


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_gemini_candidate_blocked_without_content_ends_with_content_filter(mode, provider_wire):
    wire = provider_wire('engine_google')
    reply = GENERATE_CONTENT_RESPONSE_CANDIDATE_SAFETY
    wire.replies.append(sse(reply) if 'stream' in mode else reply)
    result = await call(google(), conversation(), mode)
    if 'stream' in mode:
        assert result[-1].choices[0].finish_reason == 'content_filter'
        assert joined(result, 'content') == ''
    else:
        assert result.finish_reason == 'content_filter' and result.content is None
        assert result.gemini_parts is None


# ─── OpenAI-compatible providers ──────────────────────────────────────────


def openai(base_url, **kwargs):
    return MagicLLM(engine='openai', model='provider-model', private_key='test-only', base_url=base_url,
                    retries=1, **kwargs).llm


def chat_completion(message, finish_reason='stop'):
    return {'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 1, 'model': 'provider-model',
            'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30}}


def chat_completion_chunks(*deltas):
    events = [{'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'provider-model',
               'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]} for delta in deltas]
    events[-1]['choices'][0]['finish_reason'] = 'stop'
    return sse(*events) + ['data: [DONE]']


@pytest.mark.parametrize('base_url, message', [
    ('https://api.deepseek.com/v1', {'role': 'assistant', 'content': '9.11 is smaller.',
                                     'reasoning_content': 'Compare 9.11 with 9.8.'}),
    ('https://openrouter.ai/api/v1', {'role': 'assistant', 'content': '9.11 is smaller.',
                                      'reasoning': 'Compare 9.11 with 9.8.',
                                      'reasoning_details': [{'type': 'reasoning.text', 'text': 'Compare 9.11 with 9.8.',
                                                             'id': 'r1', 'index': 0, 'format': 'unknown'}]}),
    ('https://api.sambanova.ai/v1', {'role': 'assistant', 'content': '9.11 is smaller.',
                                     'reasoning': 'Compare 9.11 with 9.8.'}),
    ('https://api.mistral.ai/v1', {'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': [{'type': 'text', 'text': 'Compare 9.11 with 9.8.'}]},
        {'type': 'text', 'text': '9.11 is smaller.'}]}),
])
@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_non_stream_reasoning_lands_in_reasoning_content(mode, base_url, message, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chat_completion(message))
    response = await call(openai(base_url), conversation('Which is smaller, 9.11 or 9.8?'), mode)
    assert response.content == '9.11 is smaller.'
    assert response.reasoning_content == 'Compare 9.11 with 9.8.'


@pytest.mark.parametrize('base_url, deltas', [
    ('https://api.deepseek.com/v1', [{'role': 'assistant', 'reasoning_content': 'Compare '},
                                     {'reasoning_content': '9.11 with 9.8.'}, {'content': '9.11 is smaller.'}]),
    ('https://api.groq.com/openai/v1', [{'role': 'assistant', 'reasoning': 'Compare '},
                                        {'reasoning': '9.11 with 9.8.'}, {'content': '9.11 is smaller.'}]),
    ('https://api.mistral.ai/v1', [
        {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': [{'type': 'text', 'text': 'Compare '}]}]},
        {'content': [{'type': 'thinking', 'thinking': [{'type': 'text', 'text': '9.11 with 9.8.'}], 'closed': True},
                     {'type': 'text', 'text': '9.11 is '}]},
        {'content': 'smaller.'}]),
])
@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_stream_reasoning_lands_in_reasoning_content(mode, base_url, deltas, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chat_completion_chunks(*deltas))
    chunks = await call(openai(base_url), conversation('Which is smaller, 9.11 or 9.8?'), mode)
    assert joined(chunks, 'reasoning_content') == 'Compare 9.11 with 9.8.'
    assert joined(chunks, 'content') == '9.11 is smaller.'


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_reasoning_text_and_tool_call_in_one_chat_completion(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chat_completion({
        'role': 'assistant', 'content': 'Checking.', 'reasoning_content': 'Need the weather tool.',
        'tool_calls': [{'id': 'call_1', 'type': 'function',
                        'function': {'name': 'get_weather', 'arguments': '{"location": "Paris"}'}}]},
        finish_reason='tool_calls'))
    response = await call(openai('https://api.deepseek.com/v1'), conversation(), mode, tools=[TOOL])
    assert (response.content, response.reasoning_content) == ('Checking.', 'Need the weather tool.')
    assert response.tool_calls[0].function.name == 'get_weather'


RESPONSES_REASONING_ITEM = {'type': 'reasoning', 'id': 'rs_1', 'encrypted_content': 'opaque',
                            'summary': [{'type': 'summary_text', 'text': '**Answering**\n\nSimple sum.'}]}
RESPONSES_MESSAGE_ITEM = {'type': 'message', 'id': 'msg_1', 'role': 'assistant', 'status': 'completed',
                          'content': [{'type': 'output_text', 'text': 'Four.', 'annotations': []}]}


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_responses_reasoning_summary_lands_in_reasoning_content(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append({'id': 'resp_1', 'created_at': 1, 'model': 'gpt-6-luna', 'status': 'completed',
                         'output': [RESPONSES_REASONING_ITEM, RESPONSES_MESSAGE_ITEM],
                         'usage': {'input_tokens': 5, 'output_tokens': 7, 'total_tokens': 12}})
    llm = MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', endpoint='responses', retries=1).llm
    response = await call(llm, conversation('2+2?'), mode, reasoning={'summary': 'auto'})
    assert response.content == 'Four.'
    assert response.reasoning_content == '**Answering**\n\nSimple sum.'


# ─── The request knob: reasoning_config ───────────────────────────────────


def body_of(llm, **kwargs):
    return json.loads(llm.transform_request(conversation(), **kwargs)[0])


@pytest.mark.parametrize('make, config, expected', [
    (lambda: openai('https://api.openai.com/v1'), ReasoningConfig(effort='high'), {'reasoning_effort': 'high'}),
    (lambda: openai('https://api.deepseek.com/v1'), {'effort': 'max'}, {'reasoning_effort': 'max'}),
    (lambda: MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', endpoint='responses').llm,
     ReasoningConfig(effort='low'), {'reasoning': {'effort': 'low'}}),
    (lambda: openai('https://openrouter.ai/api/v1'), ReasoningConfig(effort='high'), {'reasoning': {'effort': 'high'}}),
    (lambda: openai('https://openrouter.ai/api/v1'), ReasoningConfig(budget_tokens=2048),
     {'reasoning': {'max_tokens': 2048}}),
    (anthropic, ReasoningConfig(effort='medium'), {'output_config': {'effort': 'medium'}}),
    (anthropic, ReasoningConfig(budget_tokens=2048), {'thinking': {'type': 'enabled', 'budget_tokens': 2048}}),
    (google, ReasoningConfig(effort='high'), {'generationConfig': {'thinkingConfig': {'thinkingLevel': 'HIGH'}}}),
    (google, ReasoningConfig(budget_tokens=1024), {'generationConfig': {'thinkingConfig': {'thinkingBudget': 1024}}}),
])
def test_reasoning_config_sets_each_providers_own_knob(make, config, expected):
    body = body_of(make(), reasoning_config=config)
    for key, value in expected.items():
        assert body[key] == value
    assert 'reasoning_config' not in json.dumps(body)


def test_reasoning_config_merges_with_native_gemini_thinking_options():
    body = body_of(google(), reasoning_config=ReasoningConfig(effort='low'), thinking_config={'includeThoughts': True})
    assert body['generationConfig']['thinkingConfig'] == {'includeThoughts': True, 'thinkingLevel': 'LOW'}


def test_reasoning_config_and_structured_output_share_anthropic_output_config():
    body = body_of(anthropic(), reasoning_config={'effort': 'low'},
                   structured_output={'schema': {'type': 'object', 'properties': {}}})
    assert body['output_config'] == {'effort': 'low', 'format': {'type': 'json_schema',
                                                                 'schema': {'type': 'object', 'properties': {}}}}


@pytest.mark.parametrize('make', [
    lambda: openai('https://api.openai.com/v1'),
    lambda: MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', endpoint='responses').llm,
    anthropic,
    google,
])
def test_without_reasoning_config_no_reasoning_setting_is_sent(make):
    body = body_of(make())
    assert not {'reasoning_effort', 'reasoning', 'thinking', 'output_config'} & body.keys()
    assert 'thinkingConfig' not in body.get('generationConfig', {})


@pytest.mark.parametrize('make, module, mode, provider', [
    (lambda: openai('https://api.openai.com/v1'), 'engine_openai', 'generate', 'openai'),
    (lambda: MagicLLM(engine='cohere', model='command-r-plus', private_key='test-only', retries=3).llm,
     'engine_cohere', 'stream', 'cohere'),
    (lambda: MagicLLM(engine='cloudflare', model='@cf/meta/llama-3.1-8b-instruct', private_key='test-only',
                      account_id='account', retries=3).llm, 'engine_cloudflare', 'async_generate', 'cloudflare'),
    (lambda: MagicLLM(engine='amazon', model='amazon.nova-lite-v1:0', private_key='AKIATEST',
                      aws_secret_access_key='test-only', retries=3).llm, None, 'async_stream', 'amazon'),
])
async def test_reasoning_config_without_a_provider_knob_fails_before_any_request(make, module, mode, provider,
                                                                                 provider_wire):
    wire = provider_wire(module) if module else None
    config = ReasoningConfig(effort='high', budget_tokens=2048) if provider == 'openai' else ReasoningConfig(effort='high')
    with pytest.raises(UnsupportedFeatureError) as raised:
        await call(make(), conversation(), mode, reasoning_config=config)
    assert raised.value.provider == provider
    assert raised.value.feature.startswith('reasoning_config')
    if wire is not None:
        assert wire.requests == []


async def test_execution_profile_effort_replaces_reasoning_config(monkeypatch, offline_token_estimator):
    limits = PrivateRequestLimits(model='approved-model', max_input_tokens=1024, max_output_tokens=64,
                                  max_messages=10, timeout_seconds=12, reasoning_effort='low')
    calls = []

    class Provider:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None

        async def post_json(self, **kwargs):
            calls.append(json.loads(kwargs['data']))
            return chat_completion({'role': 'assistant', 'content': 'ok'})

    monkeypatch.setattr('magic_llm.engine.engine_openai.PrivateAsyncHttpClient', Provider)
    llm = MagicLLM(engine='openai', model='approved-model', private_key='test-only',
                   base_url='https://provider.example/v1', private_transport=True, private_limits=limits,
                   retries=1).llm
    await llm.async_generate(conversation(), reasoning_config=ReasoningConfig(effort='high'))
    assert calls[0]['reasoning_effort'] == 'low'
