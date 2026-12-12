"""ModelChat.get_messages over max_input_tokens: a history window, never a cut.

Older turns may be left out whole, oldest first. System messages and the
current turn are always sent, or the request is rejected. Token counts use the
offline estimator (one token per UTF-8 byte), so each message below costs
3 + len(role) + len(content) tokens, plus 3 for the whole request.
"""
import copy
import json

import pytest

from magic_llm.engine.engine_openai import EngineOpenAI
from magic_llm.exception.ChatException import ChatException, RequestValidationError
from magic_llm.model import ModelChat


def _rejected(chat):
    with pytest.raises(RequestValidationError) as caught:
        chat.get_messages()
    return caught.value


def _tool_call(arguments='{}'):
    return [{'id': 'call-1', 'type': 'function',
             'function': {'name': 'search', 'arguments': arguments}}]


def _add_tool_result(chat, shape):
    if shape == 'openai':
        chat.add_tool_result('call-1', 'found')
    elif shape == 'anthropic':
        chat.add_tool_messages([{'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'call-1', 'content': 'found'}]}])
    else:
        chat.add_tool_messages([{'role': 'user', 'content': [
            {'functionResponse': {'id': 'call-1', 'name': 'search', 'response': {'output': 'found'}}}]}])


def _has_tool_message(messages):
    return any(message['role'] == 'tool' or message.get('tool_calls')
               or isinstance(message.get('content'), list) for message in messages)


def test_current_turn_that_does_not_fit_is_rejected_not_dropped(offline_token_estimator):
    chat = ModelChat(system='policy', max_input_tokens=60)
    chat.add_user_message('hello')
    chat.add_assistant_message('hi')
    chat.add_user_message('x' * 500)
    before = copy.deepcopy(chat.messages)

    error = _rejected(chat)

    assert error.error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'
    assert chat.messages == before


def test_system_messages_that_do_not_fit_are_rejected(offline_token_estimator):
    chat = ModelChat(system='p' * 500, max_input_tokens=60)
    chat.add_user_message('hello')

    assert _rejected(chat).error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'


def test_older_turns_leave_whole_and_the_window_has_no_gaps(offline_token_estimator):
    chat = ModelChat(system='policy', max_input_tokens=80)
    chat.add_user_message('a' * 5)
    chat.add_assistant_message('b' * 300)
    chat.add_user_message('c' * 5)
    chat.add_assistant_message('d' * 5)
    chat.add_user_message('e' * 5)
    before = copy.deepcopy(chat.messages)

    messages = chat.get_messages()

    # The first turn's answer does not fit, so its question goes with it: a
    # small older message is never kept on the far side of a dropped one.
    assert messages == [before[0], before[3], before[4], before[5]]
    assert chat.num_tokens_from_messages(messages) <= 80
    assert chat.messages == before


@pytest.mark.parametrize('shape', ['openai', 'anthropic', 'google'])
def test_an_older_tool_exchange_leaves_whole(offline_token_estimator, shape):
    chat = ModelChat(system='policy', max_input_tokens=80)
    chat.add_user_message('find it')
    chat.add_tool_call_message(_tool_call(), content='y' * 300)
    _add_tool_result(chat, shape)
    chat.add_assistant_message('done')
    chat.add_user_message('thanks')
    chat.add_assistant_message('ok')
    chat.add_user_message('next')

    messages = chat.get_messages()

    assert [message['content'] for message in messages] == ['policy', 'thanks', 'ok', 'next']
    assert not _has_tool_message(messages)


@pytest.mark.parametrize('shape', ['openai', 'anthropic', 'google'])
def test_the_current_turn_keeps_its_tool_exchange(offline_token_estimator, shape):
    chat = ModelChat(system='policy', max_input_tokens=300)
    chat.add_user_message('old question ' * 30)
    chat.add_assistant_message('old answer')
    chat.add_user_message('task')
    chat.add_tool_call_message(_tool_call())
    _add_tool_result(chat, shape)
    before = copy.deepcopy(chat.messages)

    messages = chat.get_messages()

    assert messages == [before[0], *before[3:]]


@pytest.mark.parametrize('shape', ['openai', 'anthropic', 'google'])
def test_a_current_tool_exchange_that_does_not_fit_is_rejected(offline_token_estimator, shape):
    chat = ModelChat(system='policy', max_input_tokens=80)
    chat.add_user_message('hello')
    chat.add_assistant_message('hi')
    chat.add_user_message('task')
    chat.add_tool_call_message(_tool_call(), content='y' * 300)
    _add_tool_result(chat, shape)

    assert _rejected(chat).error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'


def test_a_request_built_by_an_engine_always_carries_the_current_message(offline_token_estimator):
    chat = ModelChat(system='policy', max_input_tokens=60)
    chat.add_user_message('hello')
    chat.add_assistant_message('hi')
    chat.add_user_message('x' * 500)
    engine = EngineOpenAI(api_key='test-only', model='gpt-4o')

    with pytest.raises(ChatException) as caught:
        engine.transform_request(chat)
    assert caught.value.error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'

    chat.max_input_tokens = 600
    sent = json.loads(engine.transform_request(chat)[0])['messages']
    assert sent[-1] == {'role': 'user', 'content': 'x' * 500}


def test_reject_mode_still_refuses_any_window(offline_token_estimator):
    chat = ModelChat(system='policy', max_input_tokens=80)
    chat.add_user_message('a' * 200)
    chat.add_assistant_message('b')
    chat.add_user_message('c')
    chat.require_complete_context()

    assert _rejected(chat).error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'
