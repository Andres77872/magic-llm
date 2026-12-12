# Agents

Magic LLM includes ReAct-style agent loops on top of the chat API. Agents repeatedly call an LLM, extract tool calls, execute tools, append tool results, and stop when the provider indicates completion or a budget is exceeded.

## Main entry points

```python
client.run_agent(...)
client.run_agent_stream(...)
await client.run_agent_async(...)
async for chunk in client.run_agent_stream_async(...): ...
```

## Minimal callable tool

```python
from magic_llm import MagicLLM

client = MagicLLM(engine="openai", model="gpt-4o-mini", private_key="sk-your-key")

def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

response = client.run_agent(
    user_input="Add 17 and 25, then explain the result.",
    tools=[add],
    tool_choice="auto",
    max_iterations=4,
)

print(response.content)
```

## Tool support by provider

Tool calling is supported for OpenAI (Chat Completions and `endpoint="responses"`), Anthropic, Google, and OpenAI-compatible adapters, which pass tools through to the provider. Amazon Bedrock, Cohere, Cloudflare, and Azure raise `TOOL_WIRING_NOT_IMPLEMENTED` when tools are passed.

## Agent loop behavior

- Sync loop executes tools through thread-based parallelism.
- Async loop supports sync and async callables and executes parallel tool calls with `asyncio.gather`.
- `AgentBudget` can limit iterations, input tokens, output tokens, and wall-clock time.
- Lifecycle hooks observe loop progress.
- `deduplicate=True` avoids repeated tool-call fingerprints.
- Agent loop instances are guarded against concurrent `.run()` / `.stream()` calls.
- Extra keyword arguments of `AgentLoop`, `AsyncAgentLoop` and the `run_agent*` wrappers (`model`, `temperature`, `reasoning_effort`, `structured_output`, `reasoning_config`...) are provider options sent with every model call. The name of a `run()` / `stream()` argument (`user_input`, `system_prompt`, `extra_messages`, `initial_chat`, `continuation`, `max_iterations`, `task_executor`, `messages`, `chat`, `stream`) or of an option only the other loop has (`heartbeat_cb`, `control_clock`), and a value that is not JSON data, raise `TypeError` when the loop is built, before any request. `engine_type` is ignored.
- `builtin_todo_tools` switches the built-in `todowrite` / `todoread` tools on each loop (`None`, the default, follows `magic_llm.agent.config.ENABLE_BUILTIN_TODO_TOOLS`, which is `True`). The loops add only their schemas, never system text; a tool manifest in the system prompt is the caller's.

Read next: [production integration](production-integration.md), [request integrity](request-integrity.md), [tool calling](tool-calling.md), [budgets and hooks](budget-hooks.md), [subagents](subagents.md).
