"""ModelChat.get_messages over max_messages: a history window by message count.

``max_messages`` counts the messages other than system messages. Over it,
older turns are left out whole, oldest first; system messages and the current
turn are always sent or the request is rejected with
``COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT``. It combines with
``max_input_tokens``: a turn stays only if it fits both.
"""
import copy
import json

import pytest

from conftest import CALL_MODES, call, sse
from magic_llm import MagicLLM
from magic_llm.agent.async_agent_loop import AsyncAgentLoop
from magic_llm.agent.control import AgentLoopCheckpoint
from magic_llm.exception.ChatException import ChatException, RequestValidationError
from magic_llm.model import ModelChat
from magic_llm.util.provider_errors import provider_error_detail


def history(max_messages=None, **kwargs):
    chat = ModelChat('policy', max_messages=max_messages, **kwargs)
    for turn in (1, 2, 3):
        chat.add_user_message(f'question {turn}')
        if turn < 3:
            chat.add_assistant_message(f'answer {turn}')
    return chat


def contents(messages):
    return [message['content'] for message in messages]


def rejected(chat):
    with pytest.raises(RequestValidationError) as caught:
        chat.get_messages()
    return caught.value


def test_older_turns_leave_whole_and_system_messages_are_not_counted():
    chat = history(max_messages=3)
    before = copy.deepcopy(chat.messages)

    assert contents(chat.get_messages()) == ['policy', 'question 2', 'answer 2', 'question 3']
    # A turn that does not fit whole leaves whole: never just its answer.
    assert contents(history(max_messages=4).get_messages()) == contents(chat.get_messages())
    assert chat.messages == before


def test_a_chat_within_the_limit_is_sent_as_it_is():
    chat = history(max_messages=5)
    assert chat.get_messages() == chat.messages


def test_a_current_turn_over_the_limit_is_rejected_not_cut():
    chat = history(max_messages=2)
    chat.add_tool_call_message([{'id': 'call-1', 'type': 'function',
                                 'function': {'name': 'search', 'arguments': '{}'}}])
    chat.add_tool_result('call-1', 'found')

    error = rejected(chat)
    assert error.error_code == 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'
    assert provider_error_detail(error)['message'] == (
        'The messages that must be sent are more than the message limit set for this model.')


def test_an_older_tool_exchange_leaves_with_its_turn():
    chat = ModelChat(max_messages=2)
    chat.add_user_message('find it')
    chat.add_tool_call_message([{'id': 'call-1', 'type': 'function',
                                 'function': {'name': 'search', 'arguments': '{}'}}])
    chat.add_tool_result('call-1', 'found')
    chat.add_assistant_message('it is here')
    chat.add_user_message('thanks')

    assert contents(chat.get_messages()) == ['thanks']


def test_complete_context_mode_rejects_any_window():
    chat = history(max_messages=3)
    chat.require_complete_context()
    assert rejected(chat).error_code == 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'


def test_both_limits_apply_and_the_token_budget_is_reported_first(offline_token_estimator):
    chat = history(max_messages=4, max_input_tokens=10_000)
    assert contents(chat.get_messages()) == ['policy', 'question 2', 'answer 2', 'question 3']

    # Over both: the token code.
    chat = history(max_messages=1, max_input_tokens=5)
    chat.require_complete_context()
    assert rejected(chat).error_code == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'


@pytest.mark.parametrize('limit', [0, -1])
def test_a_limit_below_one_is_invalid(limit):
    with pytest.raises(ChatException) as caught:
        history(max_messages=limit).get_messages()
    assert caught.value.error_code == 'INVALID_MESSAGE_LIMIT'


# ─── Through an engine and the agent loop ─────────────────────────────────


def openai():
    return MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', retries=3)


def completion(content='done'):
    return {'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 1, 'model': 'gpt-6-luna',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11}}


def completion_chunks(content='done'):
    def chunk(delta, finish=None):
        return {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-6-luna',
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
    return sse(chunk({'role': 'assistant', 'content': content}), chunk({}, 'stop')) + ['data: [DONE]']


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_an_engine_sends_the_window(mode, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(completion_chunks() if 'stream' in mode else completion())
    await call(openai().llm, history(max_messages=3), mode)
    assert contents(wire.requests[0]['messages']) == ['policy', 'question 2', 'answer 2', 'question 3']


@pytest.mark.parametrize('mode', CALL_MODES)
async def test_an_engine_rejects_before_sending_and_does_not_retry(mode, provider_wire):
    wire = provider_wire('engine_openai')
    chat = history(max_messages=3)
    chat.require_complete_context()
    with pytest.raises(RequestValidationError) as caught:
        await call(openai().llm, chat, mode)
    assert caught.value.error_code == 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'
    assert wire.requests == []


@pytest.mark.parametrize('stream', [False, True])
async def test_the_agent_loop_keeps_the_window_of_its_initial_chat(stream, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(completion_chunks() if stream else completion())
    loop = AsyncAgentLoop(openai(), builtin_todo_tools=False)
    if stream:
        [chunk async for chunk in loop.stream(initial_chat=history(max_messages=3))]
    else:
        await loop.run(initial_chat=history(max_messages=3))
    assert contents(wire.requests[0]['messages']) == ['policy', 'question 2', 'answer 2', 'question 3']


class Control:
    """In-memory loop control and attempt admission."""

    def __init__(self):
        self.saved = []

    async def before_turn(self, checkpoint):
        return []

    async def checkpoint(self, checkpoint, boundary):
        self.saved.append(checkpoint.detached())

    async def finish_candidate(self, checkpoint):
        return 'candidate_ready'

    async def before_attempt(self, attempt):
        pass

    async def after_attempt(self, attempt, outcome):
        pass


async def test_a_checkpoint_keeps_the_limit_and_a_resumed_loop_applies_it(provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(completion())
    control = Control()
    first = AsyncAgentLoop(openai(), control=control, provider_attempt_control=control, builtin_todo_tools=False)
    chat = ModelChat(max_messages=4)
    chat.add_user_message('question 1')
    await first.run(initial_chat=chat)

    checkpoint = AgentLoopCheckpoint.model_validate_json(first.checkpoint.model_dump_json())
    assert checkpoint.max_messages == 4
    # A loop under control sends its whole context: two more messages and
    # the resumed request is over the limit, so it is refused unsent.
    checkpoint = checkpoint.model_copy(update={'messages': checkpoint.messages + [
        {'role': 'user', 'content': 'question 2'}, {'role': 'assistant', 'content': 'answer 2'},
        {'role': 'user', 'content': 'question 3'}]})
    control = Control()
    second = AsyncAgentLoop(openai(), control=control, provider_attempt_control=control, builtin_todo_tools=False)
    with pytest.raises(RequestValidationError) as caught:
        await second.run(continuation=checkpoint)
    assert caught.value.error_code == 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT'
    assert len(wire.requests) == 1
