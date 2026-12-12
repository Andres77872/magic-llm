"""What the agent loops send to the provider besides the conversation.

Extra keyword arguments of a loop are provider options sent with every model
call; names of ``run()`` arguments and values that are not JSON data are
refused when the loop is built. The built-in todo tools are switched per loop
with ``builtin_todo_tools``.
"""
import pytest

from conftest import sse
from magic_llm import MagicLLM
from magic_llm.agent.agent_loop import AgentLoop
from magic_llm.agent.async_agent_loop import AsyncAgentLoop
from magic_llm.output_controls import ReasoningConfig

LOOPS = [AgentLoop, AsyncAgentLoop]


def client():
    return MagicLLM(engine='openai', model='gpt-6-luna', private_key='test-only', retries=1)


def completion():
    return {'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 1, 'model': 'gpt-6-luna',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'done'},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11}}


def completion_chunks():
    def chunk(delta, finish=None):
        return {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-6-luna',
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
    return sse(chunk({'role': 'assistant', 'content': 'done'}), chunk({}, 'stop')) + ['data: [DONE]']


async def run(loop, stream):
    if isinstance(loop, AgentLoop):
        return list(loop.stream(user_input='hi')) if stream else loop.run(user_input='hi')
    if stream:
        return [chunk async for chunk in loop.stream(user_input='hi')]
    return await loop.run(user_input='hi')


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('loop_class', LOOPS)
async def test_provider_options_are_sent_with_each_call(loop_class, stream, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(completion_chunks() if stream else completion())
    loop = loop_class(client(), builtin_todo_tools=False, temperature=0.3, seed=7,
                      reasoning_config=ReasoningConfig(effort='low'))
    await run(loop, stream)
    sent = wire.requests[0]
    assert (sent['temperature'], sent['seed'], sent['reasoning_effort']) == (0.3, 7, 'low')


@pytest.mark.parametrize('name', ['user_input', 'system_prompt', 'max_iterations', 'initial_chat',
                                  'continuation', 'stream'])
@pytest.mark.parametrize('loop_class', LOOPS)
def test_a_run_argument_given_to_the_constructor_is_refused(loop_class, name):
    with pytest.raises(TypeError, match=name):
        loop_class(client(), **{name: 'value'})


@pytest.mark.parametrize('value', [object(), lambda: None, float('nan'), {'nested': {1, 2}}])
@pytest.mark.parametrize('loop_class', LOOPS)
def test_a_value_that_is_not_json_data_is_refused(loop_class, value):
    with pytest.raises(TypeError, match='top_p'):
        loop_class(client(), top_p=value)


def test_a_sync_loop_refuses_the_async_loops_heartbeat():
    with pytest.raises(TypeError, match='heartbeat_cb'):
        AgentLoop(client(), heartbeat_cb=lambda: None)


@pytest.mark.parametrize('enabled, expected', [(False, set()), (True, {'todowrite', 'todoread'})])
@pytest.mark.parametrize('loop_class', LOOPS)
async def test_builtin_todo_tools_are_switched_per_loop(loop_class, enabled, expected, provider_wire):
    wire = provider_wire('engine_openai')
    wire.replies.append(completion())
    await run(loop_class(client(), builtin_todo_tools=enabled), stream=False)
    sent = {tool['function']['name'] for tool in wire.requests[0].get('tools') or []}
    assert sent == expected
    # The loop adds no system text of its own.
    assert [m for m in wire.requests[0]['messages'] if m['role'] == 'system'] == []
