"""Forced tool choice on Claude models and setups that reject it.

Anthropic documents two cases where ``tool_choice`` ``{"type": "any"}`` or
``{"type": "tool", ...}`` returns a 400, and names ``auto`` as what to use
instead (https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use,
https://platform.claude.com/docs/en/api/errors#forced-tool-use-not-supported):

* Claude Opus and Sonnet 5.5 / 5.6, Fable and Mythos 5.1 / 5.2, on every
  request. OpenRouter passes the Chat Completions forms (``"required"``, a
  named function) through to the same 400
  (https://openrouter.ai/docs/cookbook/evaluate-and-optimize/model-migrations/claude-5-5).
* Manual extended thinking (``thinking: {"type": "enabled"}``) on any model.

The library sends ``auto`` instead and reports the change on the response
(``provider_extra``) or on the first stream chunk (``extras``).

Replies follow the providers' documented payloads: Anthropic ``message`` and
its stream events, OpenRouter ``chat.completion`` / ``chat.completion.chunk``.
"""
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.engine.tooling import StreamIterationSummary, accumulate_stream_chunk, stream_summary_tool_calls
from magic_llm.model import ModelChat
from magic_llm.output_controls import ReasoningConfig

TOOL = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Weather for a city',
    'parameters': {'type': 'object', 'properties': {'location': {'type': 'string'}},
                   'required': ['location'], 'additionalProperties': False},
    'strict': True}}
NAMED = {'type': 'function', 'function': {'name': 'get_weather'}}

MODEL_ADJUSTMENT_REASON = 'model_rejects_forced_tool_use'
THINKING_ADJUSTMENT_REASON = 'extended_thinking_rejects_forced_tool_use'


def conversation():
    chat = ModelChat('You are helpful.')
    chat.add_user_message('What is the weather in Paris? Use the get_weather tool.')
    return chat


def adjustment(requested, sent, reason=MODEL_ADJUSTMENT_REASON):
    return {'option': 'tool_choice', 'requested': requested, 'sent': sent, 'reason': reason}


def adjustments_of(result, mode):
    """What the call reported: response ``provider_extra`` or the stream's first chunk ``extras``."""
    if 'stream' in mode:
        assert all(chunk.extras is None for chunk in result[1:]), 'reported once, on the first chunk'
        return (result[0].extras or {}).get('request_adjustments')
    return (result.provider_extra or {}).get('request_adjustments')


def called_tools(result, mode):
    if 'stream' not in mode:
        return [call.function.name for call in result.tool_calls or []]
    summary = StreamIterationSummary()
    for chunk in result:
        accumulate_stream_chunk(summary, chunk)
    return [call.name for call in stream_summary_tool_calls(summary)]


# ─── Anthropic Messages API ───────────────────────────────────────────────


def anthropic(model, **kwargs):
    return MagicLLM(engine='anthropic', model=model, private_key='test-only', retries=1, **kwargs).llm


def anthropic_tool_use(model):
    return {
        'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': model,
        'content': [{'type': 'text', 'text': 'Checking the weather.'},
                    {'type': 'tool_use', 'id': 'toolu_01', 'name': 'get_weather', 'input': {'location': 'Paris'}}],
        'stop_reason': 'tool_use', 'stop_sequence': None,
        'usage': {'input_tokens': 40, 'output_tokens': 20},
    }


def anthropic_tool_use_events(model):
    return sse(
        {'type': 'message_start', 'message': {'id': 'msg_01', 'type': 'message', 'role': 'assistant',
                                              'content': [], 'model': model, 'stop_reason': None,
                                              'usage': {'input_tokens': 40, 'output_tokens': 1}}},
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Checking the weather.'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'content_block_start', 'index': 1,
         'content_block': {'type': 'tool_use', 'id': 'toolu_01', 'name': 'get_weather', 'input': {}}},
        {'type': 'content_block_delta', 'index': 1,
         'delta': {'type': 'input_json_delta', 'partial_json': '{"location": "Paris"}'}},
        {'type': 'content_block_stop', 'index': 1},
        {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use', 'stop_sequence': None},
         'usage': {'output_tokens': 20}},
        {'type': 'message_stop'},
        named=True,
    )


def anthropic_reply(model, mode):
    return anthropic_tool_use_events(model) if 'stream' in mode else anthropic_tool_use(model)


@pytest.mark.parametrize('choice, requested', [('required', {'type': 'any'}),
                                               (NAMED, {'type': 'tool', 'name': 'get_weather'})])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_claude_55_receives_auto_instead_of_a_forced_tool_and_the_change_is_reported(
        mode, choice, requested, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply('claude-sonnet-5-5', mode))
    result = await call(anthropic('claude-sonnet-5-5'), conversation(), mode, tools=[TOOL], tool_choice=choice)
    sent = wire.requests[0]
    assert sent['tool_choice'] == {'type': 'auto'}
    # Only the selection changes: the strict tool schema is sent as defined.
    assert sent['tools'] == [{'name': 'get_weather', 'description': 'Weather for a city',
                              'input_schema': TOOL['function']['parameters']}]
    assert adjustments_of(result, mode) == [adjustment(requested, {'type': 'auto'})]
    assert called_tools(result, mode) == ['get_weather']


@pytest.mark.parametrize('model', [
    'claude-opus-5-5', 'claude-sonnet-5-5', 'claude-sonnet-5-5-20260929',
    'claude-opus-5-6', 'claude-sonnet-5-6',
    'claude-fable-5-1', 'claude-mythos-5-1', 'claude-fable-5-2', 'claude-mythos-5-2',
])
def test_every_documented_model_without_forced_tool_use_is_sent_auto(model):
    body = json.loads(anthropic(model).transform_request(conversation(), tools=[TOOL], tool_choice='required')[0])
    assert body['tool_choice'] == {'type': 'auto'}


@pytest.mark.parametrize('model', [
    'claude-haiku-5-5', 'claude-opus-5', 'claude-sonnet-5', 'claude-fable-5', 'claude-mythos-5',
    'claude-opus-4-8', 'claude-opus-4-6', 'claude-sonnet-4-6',
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_models_that_accept_forced_tool_use_keep_the_callers_choice(mode, model, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply(model, mode))
    result = await call(anthropic(model), conversation(), mode, tools=[TOOL], tool_choice='required')
    assert wire.requests[0]['tool_choice'] == {'type': 'any'}
    assert adjustments_of(result, mode) is None


@pytest.mark.parametrize('choice, sent', [('auto', {'type': 'auto'}), ('none', {'type': 'none'}), (None, None)])
def test_unforced_choices_are_never_changed(choice, sent):
    body = json.loads(anthropic('claude-opus-5-5').transform_request(conversation(), tools=[TOOL], tool_choice=choice)[0])
    assert body.get('tool_choice') == sent


@pytest.mark.parametrize('thinking', [
    {'reasoning_config': ReasoningConfig(budget_tokens=2048)},
    {'thinking': {'type': 'enabled', 'budget_tokens': 2048}},
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_manual_extended_thinking_receives_auto_instead_of_a_forced_tool(mode, thinking, provider_wire):
    wire = provider_wire('engine_anthropic')
    wire.replies.append(anthropic_reply('claude-opus-4-6', mode))
    result = await call(anthropic('claude-opus-4-6'), conversation(), mode, tools=[TOOL], tool_choice=NAMED,
                        **thinking)
    sent = wire.requests[0]
    assert sent['thinking'] == {'type': 'enabled', 'budget_tokens': 2048}
    assert sent['tool_choice'] == {'type': 'auto'}
    assert adjustments_of(result, mode) == [adjustment({'type': 'tool', 'name': 'get_weather'}, {'type': 'auto'},
                                                       THINKING_ADJUSTMENT_REASON)]


def test_adaptive_thinking_keeps_forced_tool_use_on_models_that_accept_it():
    body = json.loads(anthropic('claude-opus-4-6').transform_request(
        conversation(), tools=[TOOL], tool_choice='required', thinking={'type': 'adaptive'})[0])
    assert body['tool_choice'] == {'type': 'any'}


def test_engine_default_tool_choice_is_adapted_too():
    llm = anthropic('claude-opus-5-5', tools=[TOOL], tool_choice='required')
    body = json.loads(llm.transform_request(conversation())[0])
    assert body['tool_choice'] == {'type': 'auto'}


def test_payload_guard_sees_the_tool_choice_that_is_sent():
    seen = []
    chat = conversation()
    chat.set_provider_payload_guard(lambda payload: seen.append(payload['tool_choice']))
    anthropic('claude-opus-5-5').transform_request(chat, tools=[TOOL], tool_choice='required')
    assert seen == [{'type': 'auto'}]


# ─── OpenRouter (Chat Completions) ────────────────────────────────────────


def openrouter(model, **kwargs):
    return MagicLLM(engine='openai', model=model, private_key='test-only',
                    base_url='https://openrouter.ai/api/v1', retries=1, **kwargs).llm


TOOL_CALL = {'id': 'call_1', 'type': 'function',
             'function': {'name': 'get_weather', 'arguments': '{"location": "Paris"}'}}


def chat_completion(model):
    return {'id': 'gen-1', 'object': 'chat.completion', 'created': 1, 'model': model,
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': None, 'tool_calls': [TOOL_CALL]},
                         'finish_reason': 'tool_calls'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}


def chat_completion_chunks(model):
    def chunk(delta, finish=None, **extra):
        return {'id': 'gen-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': model,
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}], **extra}
    return [': OPENROUTER PROCESSING'] + sse(
        chunk({'role': 'assistant', 'content': None,
               'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function',
                               'function': {'name': 'get_weather', 'arguments': ''}}]}),
        chunk({'tool_calls': [{'index': 0, 'function': {'arguments': '{"location": "Paris"}'}}]}),
        chunk({}, 'tool_calls', usage={'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}),
    ) + ['data: [DONE]']


def openrouter_reply(model, mode):
    return chat_completion_chunks(model) if 'stream' in mode else chat_completion(model)


@pytest.mark.parametrize('choice', ['required', NAMED])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_openrouter_claude_55_receives_auto_instead_of_a_forced_tool_and_the_change_is_reported(
        mode, choice, provider_wire):
    model = 'anthropic/claude-opus-5.5'
    wire = provider_wire('engine_openai')
    wire.replies.append(openrouter_reply(model, mode))
    result = await call(openrouter(model), conversation(), mode, tools=[TOOL], tool_choice=choice)
    sent = wire.requests[0]
    assert sent['tool_choice'] == 'auto'
    assert sent['tools'] == [{'type': 'function', 'function': TOOL['function']}]
    assert adjustments_of(result, mode) == [adjustment(choice, 'auto')]
    assert called_tools(result, mode) == ['get_weather']


# ML-8: both 5.6 releases rejected required on OpenRouter. Exercise the real
# request builder with the public model IDs and the dated catalog slugs.
@pytest.mark.parametrize('model', [
    'anthropic/claude-sonnet-5.5', 'anthropic/claude-fable-5.2', 'anthropic/claude-mythos-5.1',
    'anthropic/claude-sonnet-5.6', 'anthropic/claude-opus-5.6',
    'anthropic/claude-sonnet-5.6-20261221', 'anthropic/claude-opus-5.6-20261221',
])
@pytest.mark.parametrize('choice', ['required', NAMED])
def test_openrouter_slugs_of_documented_models_are_sent_auto(model, choice):
    from magic_llm.engine.request_adjustments import collect_request_adjustments

    with collect_request_adjustments() as changes:
        raw, _ = openrouter(model).transform_request(conversation(), tools=[TOOL], tool_choice=choice, stream=True)
    body = json.loads(raw)
    assert body['model'] == model
    assert body['tools'] == [TOOL]
    assert body['tool_choice'] == 'auto'
    assert [change.to_dict() for change in changes] == [adjustment(choice, 'auto')]


@pytest.mark.parametrize('model', ['anthropic/claude-sonnet-5-20260630', 'anthropic/claude-opus-5-20260723'])
def test_openrouter_release_date_does_not_change_the_version_of_a_model_supporting_forced_tools(model):
    raw, _ = openrouter(model).transform_request(conversation(), tools=[TOOL], tool_choice='required')
    assert json.loads(raw)['tool_choice'] == 'required'


@pytest.mark.parametrize('model', ['anthropic/claude-haiku-5.5', 'anthropic/claude-sonnet-5', 'openai/gpt-6-luna'])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_openrouter_models_that_accept_forced_tool_use_keep_it(mode, model, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(openrouter_reply(model, mode))
    result = await call(openrouter(model), conversation(), mode, tools=[TOOL], tool_choice='required')
    assert wire.requests[0]['tool_choice'] == 'required'
    assert adjustments_of(result, mode) is None


@pytest.mark.parametrize('model', ['anthropic/claude-sonnet-5.5', 'anthropic/claude-sonnet-5.6', 'anthropic/claude-opus-5.6'])
def test_openrouter_responses_endpoint_receives_auto_too(model):
    llm = openrouter(model, endpoint='responses')
    body = json.loads(llm.transform_request(conversation(), tools=[TOOL], tool_choice=NAMED)[0])
    assert body['tool_choice'] == 'auto'


# ─── OpenRouter reasoning off: sent as the caller wrote it ────────────────


@pytest.mark.parametrize('options, expected', [
    ({'reasoning_effort': 'none'}, {'reasoning_effort': 'none'}),
    ({'reasoning_config': ReasoningConfig(effort='none')}, {'reasoning': {'effort': 'none'}}),
])
@pytest.mark.parametrize('mode', CALL_MODES)
async def test_openrouter_reasoning_effort_none_reaches_the_gateway_unchanged(mode, options, expected, provider_wire):
    # OpenRouter documents ``reasoning_effort`` as shorthand for
    # ``reasoning.effort`` and, for Claude Haiku 5.5, ``effort: "none"`` as
    # sending ``thinking: {"type": "disabled"}`` like ``enabled: false`` does.
    model = 'anthropic/claude-haiku-5.5'
    wire = provider_wire('engine_openai')
    wire.replies.append(openrouter_reply(model, mode))
    result = await call(openrouter(model), conversation(), mode, **options)
    sent = wire.requests[0]
    assert {key: sent[key] for key in expected} == expected
    assert not {'reasoning', 'reasoning_effort'} - expected.keys() & sent.keys()
    assert adjustments_of(result, mode) is None
