"""What each engine sends: option precedence, empty content, stream usage, forced tools.

Request and reply shapes follow each provider's documentation:

* Workers AI: https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/
* Cohere v1 chat: https://docs.cohere.com/v1/reference/chat
* SambaNova: https://docs.sambanova.ai/docs/api-reference/chat-completions/create-chat-based-completion
* Anthropic Messages: https://platform.claude.com/docs/en/api/messages
* OpenRouter: https://openrouter.ai/docs/api-reference/chat-completion
* Responses: https://developers.openai.com/api/reference/resources/responses
"""
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.exception.ChatException import ChatException, RequestOptionsError
from magic_llm.model import ModelChat
from magic_llm.output_controls import ReasoningConfig

TOOL = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Weather for a city',
    'parameters': {'type': 'object', 'properties': {'location': {'type': 'string'}},
                   'required': ['location']}}}


def conversation():
    chat = ModelChat('You are helpful.')
    chat.add_user_message('What is the weather in Paris?')
    return chat


# ─── Engine defaults and call options ──────────────────────────────────────


def workers_ai(**defaults):
    return MagicLLM(engine='cloudflare', model='@cf/meta/llama-3.3-70b-instruct-fp8-fast',
                    private_key='test-only', account_id='account', retries=1, **defaults).llm


def workers_ai_reply(mode):
    usage = {'prompt_tokens': 8, 'completion_tokens': 1, 'total_tokens': 9}
    if 'stream' in mode:
        return sse({'response': 'Sunny', 'p': 'abc'}, {'response': '', 'usage': usage}) + ['data: [DONE]']
    return {'result': {'response': 'Sunny', 'usage': usage}, 'success': True, 'errors': [], 'messages': []}


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_workers_ai_call_options_override_engine_defaults(mode, provider_wire):
    wire = provider_wire('engine_cloudflare')
    wire.replies.append(workers_ai_reply(mode))
    await call(workers_ai(temperature=0.2, max_tokens=64), conversation(), mode, temperature=0.9)
    sent = wire.requests[0]
    assert sent['temperature'] == 0.9
    assert sent['max_tokens'] == 64
    assert 'timeout' not in sent


def cohere(**defaults):
    return MagicLLM(engine='cohere', model='command-r-plus', private_key='test-only', retries=1, **defaults).llm


def cohere_reply(mode):
    response = {'text': 'Sunny', 'generation_id': 'gen-1', 'response_id': 'resp-1', 'finish_reason': 'COMPLETE',
                'meta': {'tokens': {'input_tokens': 8, 'output_tokens': 1}}}
    if 'stream' not in mode:
        return response
    return [json.dumps(event) for event in (
        {'event_type': 'stream-start', 'generation_id': 'gen-1'},
        {'event_type': 'text-generation', 'text': 'Sunny'},
        {'event_type': 'stream-end', 'finish_reason': 'COMPLETE', 'response': response},
    )]


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_cohere_sends_engine_defaults_and_never_drops_history(mode, provider_wire):
    wire = provider_wire('engine_cohere')
    wire.replies.append(cohere_reply(mode))
    await call(cohere(temperature=0.2, max_tokens=64), conversation(), mode, temperature=0.9)
    sent = wire.requests[0]
    assert (sent['temperature'], sent['max_tokens']) == (0.9, 64)
    # OFF: a request over the context limit fails instead of losing history.
    assert sent['prompt_truncation'] == 'OFF'


# ─── Stream usage ──────────────────────────────────────────────────────────


def sambanova():
    return MagicLLM(engine='openai', model='Meta-Llama-3.3-70B-Instruct', private_key='test-only',
                    base_url='https://api.sambanova.ai/v1', retries=1).llm


def chunks_with_usage(model):
    def chunk(delta, finish=None):
        return {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': model,
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
    return sse(chunk({'role': 'assistant', 'content': 'Sunny'}), chunk({}, 'stop'),
               {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': model,
                'choices': [], 'usage': {'prompt_tokens': 8, 'completion_tokens': 1, 'total_tokens': 9}}
               ) + ['data: [DONE]']


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_sambanova_stream_asks_for_usage(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chunks_with_usage('Meta-Llama-3.3-70B-Instruct'))
    chunks = await call(sambanova(), conversation(), mode)
    assert wire.requests[0]['stream_options'] == {'include_usage': True}
    assert chunks[-1].usage.total_tokens == 9


DEEPSEEK_USAGE = {'prompt_tokens': 12, 'completion_tokens': 3, 'total_tokens': 15,
                  'prompt_cache_hit_tokens': 8, 'prompt_cache_miss_tokens': 4,
                  'completion_tokens_details': {'reasoning_tokens': 1}}


def deepseek_reply(mode, *, usage_only_frame=False):
    """DeepSeek's stream with include_usage: ``usage`` is null on every chunk
    but the last, which has one choice with the finish reason
    (https://api-docs.deepseek.com/api/create-chat-completion)."""
    if 'stream' not in mode:
        return {'id': 'ds-1', 'object': 'chat.completion', 'created': 1, 'model': 'deepseek-chat',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Sunny'},
                             'finish_reason': 'stop'}], 'usage': DEEPSEEK_USAGE}

    def chunk(delta, finish=None, usage=None):
        return {'id': 'ds-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'deepseek-chat',
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}], 'usage': usage}
    if usage_only_frame:
        last = [chunk({}, 'stop'), {'id': 'ds-1', 'object': 'chat.completion.chunk', 'created': 1,
                                    'model': 'deepseek-chat', 'choices': [], 'usage': DEEPSEEK_USAGE}]
    else:
        last = [chunk({'content': ''}, 'stop', DEEPSEEK_USAGE)]
    return [': keep-alive', ''] + sse(chunk({'role': 'assistant', 'content': 'Sunny'}), *last) + ['data: [DONE]']


@pytest.mark.parametrize('usage_only_frame', [False, True])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_deepseek_asks_for_stream_usage_and_keeps_it(mode, usage_only_frame, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(deepseek_reply(mode, usage_only_frame=usage_only_frame))
    llm = MagicLLM(engine='openai', model='deepseek-chat', private_key='test-only',
                   base_url='https://api.deepseek.com/v1', retries=1).llm
    result = await call(llm, conversation(), mode)
    sent = wire.requests[0]
    if 'stream' in mode:
        assert sent['stream_options'] == {'include_usage': True}
        assert ''.join(chunk.choices[0].delta.content or '' for chunk in result) == 'Sunny'
        assert result[-1].choices[0].finish_reason == 'stop'
        usage = result[-1].usage
    else:
        # stream_options without stream: true is a 400 at DeepSeek.
        assert 'stream_options' not in sent
        usage = result.usage
    assert usage.provider_usage == DEEPSEEK_USAGE
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (12, 3, 15)
    assert usage.prompt_tokens_details.cached_tokens == 8
    assert usage.completion_tokens_details.reasoning_tokens == 1


@pytest.mark.parametrize('mode', ['stream', 'async_stream'])
async def test_deepinfra_stream_goes_through_the_common_request(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(chunks_with_usage('meta-llama/Llama-3.3-70B-Instruct'))
    llm = MagicLLM(engine='openai', model='meta-llama/Llama-3.3-70B-Instruct', private_key='test-only',
                   base_url='https://api.deepinfra.com/v1/openai', retries=1).llm
    chunks = await call(llm, conversation(), mode, timeout=5)
    sent = wire.requests[0]
    assert sent['stream'] is True and 'timeout' not in sent
    assert chunks[-1].usage.total_tokens == 9


# ─── Anthropic: no empty content ───────────────────────────────────────────


def anthropic():
    return MagicLLM(engine='anthropic', model='claude-opus-5-5', private_key='test-only', retries=3).llm


def anthropic_reply(mode):
    if 'stream' not in mode:
        return {'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
                'content': [{'type': 'text', 'text': 'Sunny'}], 'stop_reason': 'end_turn',
                'stop_sequence': None, 'usage': {'input_tokens': 40, 'output_tokens': 2}}
    return sse(
        {'type': 'message_start', 'message': {'id': 'msg_01', 'type': 'message', 'role': 'assistant',
                                              'content': [], 'model': 'claude-opus-5-5', 'stop_reason': None,
                                              'usage': {'input_tokens': 40, 'output_tokens': 1}}},
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Sunny'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
         'usage': {'output_tokens': 2}},
        {'type': 'message_stop'},
        named=True,
    )


def tool_exchange(assistant_content, result_content):
    chat = conversation()
    chat.add_tool_call_message([{
        'id': 'toolu_01', 'type': 'function',
        'function': {'name': 'get_weather', 'arguments': '{"location": "Paris"}'}}], assistant_content)
    chat.messages.append({'role': 'tool', 'tool_call_id': 'toolu_01', 'content': result_content,
                          'is_error': False})
    return chat


@pytest.mark.parametrize('assistant_content', [None, ''])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_tool_turn_without_text_sends_no_empty_block(mode, assistant_content, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply(mode))
    await call(anthropic(), tool_exchange(assistant_content, None), mode, tools=[TOOL])
    assistant, result = wire.requests[0]['messages'][1:]
    assert assistant['content'] == [{'type': 'tool_use', 'id': 'toolu_01', 'name': 'get_weather',
                                     'input': {'location': 'Paris'}}]
    # ``content`` is optional on a tool_result; null is not sent.
    assert result['content'] == [{'type': 'tool_result', 'tool_use_id': 'toolu_01', 'is_error': False}]


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_anthropic_message_with_nothing_to_send_is_refused_before_the_request(mode, provider_wire):
    wire = provider_wire('engine_anthropic')
    chat = conversation()
    chat.add_assistant_message('')
    chat.add_user_message('And tomorrow?')
    with pytest.raises(ChatException) as raised:
        await call(anthropic(), chat, mode)
    assert raised.value.error_code == 'EMPTY_MESSAGE_CONTENT'
    assert wire.requests == []


# ─── OpenRouter reasoning: one answer per setting ──────────────────────────


def openrouter(**defaults):
    return MagicLLM(engine='openai', model='anthropic/claude-haiku-5.5', private_key='test-only',
                    base_url='https://openrouter.ai/api/v1', retries=3, **defaults).llm


def openrouter_reply(mode):
    if 'stream' in mode:
        return chunks_with_usage('anthropic/claude-haiku-5.5')
    return {'id': 'gen-1', 'object': 'chat.completion', 'created': 1, 'model': 'anthropic/claude-haiku-5.5',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Sunny'},
                         'finish_reason': 'stop', 'native_finish_reason': 'end_turn'}],
            'usage': {'prompt_tokens': 8, 'completion_tokens': 1, 'total_tokens': 9}}


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_openrouter_reasoning_config_replaces_a_default_reasoning_effort(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(openrouter_reply(mode))
    await call(openrouter(reasoning_effort='high'), conversation(), mode,
               reasoning_config=ReasoningConfig(effort='low'))
    sent = wire.requests[0]
    assert sent['reasoning'] == {'effort': 'low'}
    assert 'reasoning_effort' not in sent


@pytest.mark.parametrize('options', [
    {'reasoning_effort': 'high', 'reasoning': {'effort': 'low'}},
    {'reasoning_effort': 'high', 'reasoning': {'max_tokens': 2000}},
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_openrouter_conflicting_raw_reasoning_is_refused_before_the_request(mode, options, provider_wire):
    wire = provider_wire('engine_openai')
    with pytest.raises(RequestOptionsError) as raised:
        await call(openrouter(), conversation(), mode, **options)
    assert raised.value.error_code == 'INVALID_REQUEST_OPTIONS'
    assert wire.requests == []


@pytest.mark.parametrize('mode', ['generate', 'async_generate'])
async def test_openrouter_native_finish_reason_is_kept(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(openrouter_reply(mode))
    response = await call(openrouter(), conversation(), mode)
    assert (response.finish_reason, response.choices[0].native_finish_reason) == ('stop', 'end_turn')


# ─── Responses endpoint: forced tool choice on a model that rejects it ─────


RESPONSE = {
    'id': 'resp_1', 'object': 'response', 'created_at': 1, 'status': 'completed',
    'model': 'anthropic/claude-sonnet-5.5',
    'output': [{'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'get_weather',
                'arguments': '{"location": "Paris"}', 'status': 'completed'}],
    'usage': {'input_tokens': 40, 'output_tokens': 20, 'total_tokens': 60},
}


def responses_reply(mode):
    if 'stream' not in mode:
        return RESPONSE
    started = {**RESPONSE, 'status': 'in_progress', 'output': [], 'usage': None}
    return sse(
        {'type': 'response.created', 'sequence_number': 0, 'response': started},
        {'type': 'response.output_item.added', 'sequence_number': 1, 'output_index': 0,
         'item': {**RESPONSE['output'][0], 'arguments': '', 'status': 'in_progress'}},
        {'type': 'response.function_call_arguments.delta', 'sequence_number': 2, 'output_index': 0,
         'item_id': 'fc_1', 'delta': '{"location": "Paris"}'},
        {'type': 'response.completed', 'sequence_number': 3, 'response': RESPONSE},
        named=True,
    )


NAMED = {'type': 'function', 'function': {'name': 'get_weather'}}


@pytest.mark.parametrize('choice', ['required', NAMED])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_responses_endpoint_sends_auto_instead_of_a_rejected_forced_tool(mode, choice, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(responses_reply(mode))
    llm = MagicLLM(engine='openai', model='anthropic/claude-sonnet-5.5', private_key='test-only',
                   base_url='https://openrouter.ai/api/v1', endpoint='responses', retries=1).llm
    result = await call(llm, conversation(), mode, tools=[TOOL], tool_choice=choice)
    assert wire.urls[0].endswith('/responses')
    assert wire.requests[0]['tool_choice'] == 'auto'
    extra = result[0].extras if 'stream' in mode else result.provider_extra
    assert extra['request_adjustments'] == [{'option': 'tool_choice', 'requested': choice, 'sent': 'auto',
                                             'reason': 'model_rejects_forced_tool_use'}]


# ─── Rendering a chat ──────────────────────────────────────────────────────


def test_a_chat_that_does_not_fit_a_request_still_renders(offline_token_estimator):
    chat = ModelChat('policy', max_input_tokens=20, max_messages=1)
    chat.add_user_message('x' * 100)
    chat.add_assistant_message('reply')

    assert str(chat) == 'system: policy\nuser: ' + 'x' * 100 + '\nassistant: reply'
    assert chat.generic_chat() == ModelChat.generic_chat(_unbounded(chat))
    with pytest.raises(ChatException):
        chat.generic_chat(messages=chat.get_messages())


def _unbounded(chat):
    copy = ModelChat()
    copy.messages = list(chat.messages)
    return copy
