"""TaskExecutor — ToolExecutor subclass for task/subagent runtime.

Handles BOTH task tools AND ordinary tools via routing:
- execute_async() checks if tool_call.name is in _task_registry
- If YES: use wrapped callable with depth/timeout/semaphore safeguards
- If NO: delegate to super().execute_async() (ordinary tool behavior)

This design enables ONE executor injection point with automatic fallback.

Nested LLM Node Support:
When a task manifest contains nested_tools, the wrapped callable instantiates
a child AsyncAgentLoop instead of invoking the provided callable. The child
loop runs to completion (buffered), returning a TaskResult JSON string.

Global depth tracking (GLOBAL_DEPTH) prevents unbounded nesting across
different task IDs. Per-task depth tracking (TASK_DEPTH) continues for
observability/debugging.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
import uuid
from typing import Any, Callable, Optional

from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry
from magic_llm.util import is_async_callable
from magic_llm.util.async_bridge import run_sync_in_thread

# Global depth helpers and budget cascade helper
from magic_llm.agent._loop_shared import (
    DEPTH,
    PARENT_BUDGET,
    PARENT_HOOKS,
    PARENT_STATE,
    PARENT_TODO_TOOLS,
    get_global_depth,
    increment_global_depth,
    decrement_global_depth,
    reset_global_depth,
    _compute_child_budget,
    _register_tools_with_executor,
)
# Config for nested LLM node feature flag and depth cap
from magic_llm.agent.config import (
    MAX_GLOBAL_DEPTH,
    is_nested_llm_nodes_enabled,
)
from magic_llm.agent.normalizer import ResultNormalizer
from magic_llm.agent.tool_executor import ToolExecutor
from magic_llm.agent.types import (
    AgentBudgetExceeded,
    CanonicalToolCall,
    TaskError,
    TaskManifest,
    TaskResult,
    ToolResult,
)

logger = logging.getLogger(__name__)

# ContextVar for depth tracking (async task isolation)
# Each asyncio task has isolated context, ensuring per-execution isolation
TASK_DEPTH: contextvars.ContextVar[dict[str, int]] = contextvars.ContextVar(
    'task_depth',
    default={}
)


class TaskExecutor(ToolExecutor):
    """ToolExecutor subclass that handles BOTH task tools AND ordinary tools.

    Routing Logic:
        - execute_async() checks if tool_call.name is in _task_registry
        - If YES: use wrapped callable with depth/timeout/semaphore safeguards
        - If NO: delegate to super().execute_async() (ordinary tool behavior)

    This design enables ONE executor injection point with automatic fallback,
    making it seamless for AsyncAgentLoop to use task subagents alongside
    regular tools (MCP, Fetch, etc.).

    Nested LLM Node Support:
        When a task manifest contains nested_tools, the wrapped callable
        instantiates a child AsyncAgentLoop using the provided client reference.
        The child uses the same MagicLLM instance with optional model override.

    Args:
        client: Optional MagicLLM client instance for nested LLM node execution.
            Required when tasks have nested_tools config.
        per_tool_timeout: Default timeout for ordinary tools (default: 30.0).
        enable_dedup: Enable fingerprint-based deduplication (default: False).
    """

    def __init__(
        self,
        client: Optional[Any] = None,
        per_tool_timeout: float = 30.0,
        enable_dedup: bool = False,
        nested_llm_nodes: Optional[bool] = None,
        **executor_options: Any,
    ) -> None:
        super().__init__(per_tool_timeout=per_tool_timeout, enable_dedup=enable_dedup, **executor_options)
        self._nested_llm_nodes = nested_llm_nodes
        # Client reference for nested LLM node execution (same MagicLLM instance reuse)
        self._client = client
        # Task-specific registry (manifest + wrapped callable)
        self._task_registry: dict[str, TaskManifest] = {}
        # Per-task semaphores for concurrency control
        self._task_semaphores: dict[str, asyncio.Semaphore] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        """Keep task safeguards when a loop also supplies its raw callable."""
        if name in self._task_registry:
            manifest = self._task_registry[name]
            # Keep the existing semaphore: a new binding must not bypass active
            # concurrency limits on other runs using this task executor.
            super().register(name, self._wrap_task_callable(manifest, fn))
        else:
            super().register(name, fn)

    def fork(self):
        """Isolate per-run tools/cache while sharing registered task capacity."""
        clone = super().fork()
        clone._task_registry = dict(self._task_registry)
        clone._task_semaphores = dict(self._task_semaphores)
        return clone

    def register_task(
        self,
        manifest: TaskManifest,
        callable: Callable[..., Any],
    ) -> None:
        """Register a task/subagent with manifest and callable.

        Creates:
            - Semaphore(manifest.max_concurrency) for concurrency control
            - Wrapped callable with depth/timeout/semaphore safeguards
            - Entry in _task_registry for routing
            - Entry in base _registry for execution

        Args:
            manifest: TaskManifest with policy (id, timeout, concurrency, depth).
            callable: Async callable to execute (graph-side implementation from wrapper).

        Example:
            >>> executor = TaskExecutor()
            >>> manifest = TaskManifest(
            ...     id="web_search",
            ...     name="Web Search",
            ...     description="Search the web",
            ...     input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            ...     timeout_seconds=30,
            ...     max_concurrency=5,
            ...     max_depth=3,
            ... )
            >>> async def search(query: str) -> dict:
            ...     return {"results": [...]}
            >>> executor.register_task(manifest, search)
        """
        Draft202012Validator.check_schema(manifest.input_schema)
        manifest = manifest.model_copy(deep=True)
        # Create per-task semaphore for concurrency control
        semaphore = asyncio.Semaphore(manifest.max_concurrency)
        self._task_semaphores[manifest.id] = semaphore

        # Store manifest for routing and policy lookup
        self._task_registry[manifest.id] = manifest

        # Wrap callable with safeguards and register in base registry
        wrapped = self._wrap_task_callable(manifest, callable)
        super().register(manifest.id, wrapped)

        logger.debug(
            f"Registered task '{manifest.id}' with timeout={manifest.timeout_seconds}s, "
            f"max_concurrency={manifest.max_concurrency}, max_depth={manifest.max_depth}"
        )

    async def execute_async(self, tool_call: CanonicalToolCall) -> ToolResult:
        """Execute a tool call with routing logic.

        Routing:
            - If tool_call.name in _task_registry → wrapped callable (safeguards applied)
            - Else → super().execute_async() (ordinary tool behavior)

        Args:
            tool_call: CanonicalToolCall from LLM response.

        Returns:
            ToolResult with content as TaskResult JSON (for tasks) or plain string (for ordinary tools).
        """
        malformed = self._malformed_arguments_result(tool_call)
        if malformed is not None:
            return malformed
        if tool_call.name in self._task_registry:
            # Task tool — use wrapped callable (safeguards already applied in registration)
            start = time.monotonic()

            try:
                # The wrapped callable returns TaskResult JSON string
                result_content = await self._registry[tool_call.name](**tool_call.arguments)
                duration_ms = (time.monotonic() - start) * 1000
                envelope = TaskResult.model_validate_json(result_content)
                limit = self.content_limit(tool_call.name)
                if len(result_content) > limit:
                    # The limit keeps tool results within the model's context
                    # window: the whole result or the ToolOutputLimitError
                    # result, never a cut (as for every other tool).
                    return self.output_limit_result(tool_call, len(result_content), limit, duration_ms)

                return ToolResult(
                    tool_call_id=tool_call.id,
                    name=tool_call.name,
                    content=result_content,
                    is_error=envelope.status != "ok",
                    error=envelope.error.message if envelope.error else None,
                    error_type=envelope.error.error_type if envelope.error else None,
                    duration_ms=duration_ms,
                )
            except Exception as exc:
                duration_ms = (time.monotonic() - start) * 1000
                logger.error(f"TaskExecutor routing error for '{tool_call.name}': {exc}")
                return ToolResult(
                    tool_call_id=tool_call.id,
                    name=tool_call.name,
                    content=json.dumps({"error": str(exc), "type": type(exc).__name__}),
                    is_error=True,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    duration_ms=duration_ms,
                )
        else:
            # Ordinary tool — delegate to base executor (MCP, Fetch, etc.)
            return await super().execute_async(tool_call)

    def _wrap_task_callable(
        self,
        manifest: TaskManifest,
        callable: Callable[..., Any],
    ) -> Callable[..., Any]:
        """Wrap callable with safeguards and optional nested LLM node support.

        Safeguards (in order):
            1. Generate unique task_id
            2. Check GLOBAL_DEPTH limit (safety cap for unbounded nesting)
            3. Check TASK_DEPTH limit (per-task-id depth tracking)
            4. Acquire semaphore
            5. Increment both depth counters
            6. Apply timeout wrapper
            7. Execute: nested_tools → child AsyncAgentLoop, else → callable
            8. Normalize result via ResultNormalizer
            9. Decrement both depth counters (finally)
            10. Release semaphore (finally)

        Nested LLM Node Detection:
            - If manifest.nested_tools is provided AND feature enabled → child AsyncAgentLoop
            - If manifest.nested_tools is None OR feature disabled → legacy callable

        Args:
            manifest: TaskManifest with policy and optional nested config.
            callable: Async callable from wrapper (graph-side implementation).

        Returns:
            Wrapped async callable that returns TaskResult JSON string.
        """

        validator = Draft202012Validator(manifest.input_schema, registry=Registry())
        semaphore = self._task_semaphores[manifest.id]

        async def invoke(**kwargs: Any) -> Any:
            if is_async_callable(callable):
                return await callable(**kwargs)
            return await run_sync_in_thread(callable, **kwargs)

        async def execute_task(task_id: str, **kwargs: Any) -> str:
            try:
                validator.validate(kwargs)
            except ValidationError as exc:
                return TaskResult(
                    task_id=task_id, task_type=manifest.id, status="failed",
                    summary="Task input does not match its declared schema.",
                    error=TaskError(error_type=TaskError.VALIDATION, message=exc.message),
                ).to_tool_result_json()

            # Step 1: Check TASK_DEPTH limit (per-task-id depth tracking)
            # This prevents recursion for a specific task ID (applies to ALL tasks)
            current_depth = _get_depth(manifest.id)
            if current_depth >= manifest.max_depth:
                result = TaskResult(
                    task_id=task_id,
                    task_type=manifest.id,
                    status="cancelled",
                    summary=(
                        f"## Task Cancelled\n\n"
                        f"Depth limit exceeded for '{manifest.name}'.\n\n"
                        f"Current depth: {current_depth}, max allowed: {manifest.max_depth}"
                    ),
                    error=TaskError(
                        error_type=TaskError.DEPTH_LIMIT,
                        message=f"Depth {current_depth} >= max_depth {manifest.max_depth}",
                        retryable=False,
                    ),
                )
                return result.to_tool_result_json()

            # Step 2: Check GLOBAL_DEPTH limit for nested LLM nodes only
            # This prevents runaway nesting across different task IDs
            # Legacy tasks (nested_tools=None) are NOT subject to global depth check
            if manifest.nested_tools is not None:
                current_global_depth = get_global_depth()
                if current_global_depth >= MAX_GLOBAL_DEPTH:
                    result = TaskResult(
                        task_id=task_id,
                        task_type=manifest.id,
                        status="cancelled",
                        summary=(
                            f"## Task Cancelled\n\n"
                            f"Global depth limit exceeded.\n\n"
                            f"Current global depth: {current_global_depth}, max allowed: {MAX_GLOBAL_DEPTH}"
                        ),
                        error=TaskError(
                            error_type=TaskError.DEPTH_LIMIT,
                            message=f"Global depth {current_global_depth} >= MAX_GLOBAL_DEPTH {MAX_GLOBAL_DEPTH}",
                            retryable=False,
                        ),
                    )
                    return result.to_tool_result_json()

            # Step 3: Acquire semaphore (queues if limit reached)
            # Recursive execution must not wait on a slot held by its own ancestor.
            if current_depth and semaphore.locked():
                return TaskResult(
                    task_id=task_id, task_type=manifest.id, status="cancelled",
                    summary="Recursive task would deadlock waiting for its ancestor.",
                    error=TaskError(error_type=TaskError.DEPTH_LIMIT,
                                    message="Recursive task has no available concurrency slot"),
                ).to_tool_result_json()
            async with semaphore:
                # Step 4: Increment depth counters (before execution)
                # NOTE: GLOBAL_DEPTH only increments for nested LLM nodes
                # Legacy tasks (nested_tools=None) use per-task depth only (backward compatibility)
                if manifest.nested_tools is not None:
                    increment_global_depth()
                _increment_depth(manifest.id)

                try:
                    # Step 5: Detect nested LLM node configuration
                    nested_enabled = (is_nested_llm_nodes_enabled() if self._nested_llm_nodes is None
                                      else self._nested_llm_nodes)
                    if manifest.nested_tools is not None and nested_enabled:
                        # Nested LLM node: instantiate child AsyncAgentLoop
                        raw_output = await self._execute_nested_llm_node(
                            manifest=manifest,
                            kwargs=kwargs,
                            task_id=task_id,
                        )
                    elif manifest.nested_tools is not None and not nested_enabled:
                        # Feature disabled: log warning and fall back to legacy callable
                        logger.warning(
                            f"Task '{manifest.id}' has nested_tools config but "
                            f"ENABLE_NESTED_LLM_NODES=False. Falling back to legacy callable."
                        )
                        raw_output = await invoke(**kwargs)
                    else:
                        # Legacy callable pattern (no nested config)
                        raw_output = await invoke(**kwargs)

                    # Step 6: Normalize result
                    result = ResultNormalizer.normalize(
                        raw_output=raw_output,
                        manifest=manifest,
                        task_id=task_id,
                        status="ok",
                    )

                except asyncio.TimeoutError as exc:
                    result = TaskResult(
                        task_id=task_id,
                        task_type=manifest.id,
                        status="timeout",
                        summary=(
                            f"## Task Timeout\n\n"
                            f"Task '{manifest.name}' exceeded {manifest.timeout_seconds}s timeout."
                        ),
                        error=TaskError(
                            error_type=TaskError.TIMEOUT,
                            message=str(exc) or "Task reported a timeout",
                            retryable=True,
                        ),
                    )

                except AgentBudgetExceeded as exc:
                    # Budget exceeded (from child loop or callable)
                    result = TaskResult(
                        task_id=task_id,
                        task_type=manifest.id,
                        status="cancelled",
                        summary=(
                            f"## Task Cancelled\n\n"
                            f"Budget exceeded: {exc.budget_type}\n\n"
                            f"Limit: {exc.limit}, current: {exc.current}"
                        ),
                        error=TaskError(
                            error_type=TaskError.DEPTH_LIMIT if exc.budget_type == "max_iterations" else TaskError.EXECUTION,
                            message=f"Budget exceeded: {exc.budget_type} limit={exc.limit}, current={exc.current}",
                            retryable=False,
                        ),
                    )

                except json.JSONDecodeError as exc:
                    # Input validation error (from kwargs parsing edge case)
                    result = TaskResult(
                        task_id=task_id,
                        task_type=manifest.id,
                        status="failed",
                        summary=f"## Validation Error\n\n{exc.msg}",
                        error=TaskError(
                            error_type=TaskError.VALIDATION,
                            message=exc.msg,
                            retryable=False,
                        ),
                    )

                except Exception as exc:
                    # General execution error
                    error_msg = str(exc)
                    error_type_name = type(exc).__name__
                    logger.error(
                        f"Task '{manifest.id}' execution failed: {error_type_name}: {error_msg}"
                    )

                    result = TaskResult(
                        task_id=task_id,
                        task_type=manifest.id,
                        status="failed",
                        summary=f"## Task Failed\n\n{error_msg}",
                        error=TaskError(
                            error_type=TaskError.EXECUTION,
                            message=error_msg,
                            retryable=False,  # The host must classify retry-safe failures explicitly
                        ),
                    )

                finally:
                    # Step 7: Decrement depth counters (after execution, success or failure)
                    # NOTE: GLOBAL_DEPTH only decrements for nested LLM nodes (symmetric with increment)
                    if manifest.nested_tools is not None:
                        decrement_global_depth()
                    _decrement_depth(manifest.id)

                return result.to_tool_result_json()

        async def wrapped(**kwargs: Any) -> str:
            task_id = uuid.uuid4().hex[:8]
            try:
                return await asyncio.wait_for(execute_task(task_id, **kwargs), manifest.timeout_seconds)
            except asyncio.TimeoutError:
                return TaskResult(
                    task_id=task_id, task_type=manifest.id, status="timeout",
                    summary=f"Task '{manifest.name}' exceeded its {manifest.timeout_seconds}s deadline (including queue wait).",
                    error=TaskError(error_type=TaskError.TIMEOUT,
                                    message=f"Timeout after {manifest.timeout_seconds}s", retryable=True),
                ).to_tool_result_json()

        return wrapped

    async def _execute_nested_llm_node(
        self,
        manifest: TaskManifest,
        kwargs: dict[str, Any],
        task_id: str,
    ) -> str:
        """Execute a nested LLM node (child AsyncAgentLoop).

        Child execution uses:
            - Fresh ToolExecutor (isolated from parent)
            - manifest.nested_tools (explicit, NOT inherited from parent)
            - Child budget computed via _compute_child_budget()
            - Same MagicLLM client with optional model override
            - Parent hooks propagated via PARENT_HOOKS ContextVar
              (child events fire through parent's HookRelay)

        Buffered execution: child runs to completion, returns single result.

        Args:
            manifest: TaskManifest with nested_tools, nested_budget, nested_model_override.
            kwargs: Arguments from parent tool call (passed as user_input to child).
            task_id: Task invocation ID for logging.

        Returns:
            Raw output string (content from child ModelChatResponse).
        """
        # Import AsyncAgentLoop locally to avoid circular import at module level
        from magic_llm.agent.async_agent_loop import AsyncAgentLoop

        # Get parent budget/state from ContextVar for cascade computation
        parent_budget = PARENT_BUDGET.get()
        parent_state = PARENT_STATE.get()

        # Compute child budget based on cascade policy
        child_budget = _compute_child_budget(
            manifest=manifest,
            parent_budget=parent_budget,
            parent_state=parent_state,
        )

        # Create fresh ToolExecutor for child (isolated from parent)
        child_executor = ToolExecutor()

        # Register child's own tools (explicit, NOT inherited)
        _register_tools_with_executor(
            executor=child_executor,
            tools=manifest.nested_tools,
        )

        # Read parent hooks from ContextVar for propagation to child loop
        parent_hooks = PARENT_HOOKS.get()

        # Build kwargs for child AsyncAgentLoop
        child_kwargs: dict[str, Any] = {
            "client": self._client,
            "tools": manifest.nested_tools,
            "budget": child_budget,
            "tool_executor": child_executor,
            "hooks": parent_hooks,  # Propagated from parent context (was None)
            "builtin_todo_tools": PARENT_TODO_TOOLS.get(),
        }

        # Add model override if specified
        if manifest.nested_model_override is not None:
            child_kwargs["model"] = manifest.nested_model_override

        # Instantiate child AsyncAgentLoop
        child_loop = AsyncAgentLoop(**child_kwargs)

        # Build user_input from kwargs (fallback to string representation)
        user_input = kwargs.get("query") or kwargs.get("input") or str(kwargs)

        logger.debug(
            f"Nested LLM node '{manifest.id}' starting child loop "
            f"(task_id={task_id}, budget={child_budget}, tools={len(manifest.nested_tools or [])})"
        )

        # Increment DEPTH ContextVar for nested LLM hook correlation
        # This ensures child events carry the correct nesting depth
        depth_token = DEPTH.set(DEPTH.get() + 1)
        try:
            # Run child loop to completion (buffered)
            run_kwargs = {"user_input": user_input}
            if manifest.nested_system_prompt is not None:
                run_kwargs["system_prompt"] = manifest.nested_system_prompt
            child_response = await child_loop.run(**run_kwargs)
        finally:
            # Reset DEPTH ContextVar (prevent cross-nesting contamination)
            DEPTH.reset(depth_token)
            # Include completed/partial child usage, even on timeout or cancellation.
            if manifest.budget_cascade and parent_state is not None:
                child_state = child_loop.state
                parent_state.total_input_tokens += child_state.total_input_tokens
                parent_state.total_output_tokens += child_state.total_output_tokens

        # Extract content from response
        raw_output = child_response.content or ""

        logger.debug(
            f"Nested LLM node '{manifest.id}' completed "
            f"(task_id={task_id}, content_length={len(raw_output)})"
        )

        return raw_output

    def unregister_task(self, task_id: str) -> bool:
        """Remove a registered task by ID.

        Args:
            task_id: The task ID to remove.

        Returns:
            True if the task was found and removed, False otherwise.
        """
        if task_id in self._task_registry:
            del self._task_registry[task_id]
            self._task_semaphores.pop(task_id, None)
            # Also remove from base registry
            super().unregister(task_id)
            logger.debug(f"Unregistered task '{task_id}'")
            return True
        return False

    def get_registered_tasks(self) -> list[str]:
        """Get list of registered task IDs.

        Returns:
            List of task IDs currently registered.
        """
        return list(self._task_registry.keys())

    def get_task_manifest(self, task_id: str) -> Optional[TaskManifest]:
        """Get manifest for a specific task.

        Args:
            task_id: The task ID to look up.

        Returns:
            TaskManifest if found, None otherwise.
        """
        return self._task_registry.get(task_id)


# ─── ContextVar helpers for depth tracking ─────────────────────────────────────


def _get_depth(task_id: str) -> int:
    """Get current depth for a specific task_id.

    Args:
        task_id: The task ID to check.

    Returns:
        Current depth count for this task_id (0 if not set).
    """
    depths = TASK_DEPTH.get()
    return depths.get(task_id, 0)


def _increment_depth(task_id: str) -> int:
    """Increment depth for a specific task_id.

    Args:
        task_id: The task ID to increment.

    Returns:
        The new depth value after incrementing.
    """
    depths = TASK_DEPTH.get().copy()
    current = depths.get(task_id, 0)
    new_depth = current + 1
    depths[task_id] = new_depth
    TASK_DEPTH.set(depths)
    return new_depth


def _decrement_depth(task_id: str) -> int:
    """Decrement depth for a specific task_id.

    Args:
        task_id: The task ID to decrement.

    Returns:
        The new depth value after decrementing (min 0).
    """
    depths = TASK_DEPTH.get().copy()
    current = depths.get(task_id, 0)
    new_depth = max(0, current - 1)
    depths[task_id] = new_depth
    TASK_DEPTH.set(depths)
    return new_depth


def reset_depths() -> None:
    """Reset all depth counters.

    Used at execution start to ensure clean state.
    Resets both TASK_DEPTH (per-task-id) and GLOBAL_DEPTH (total nesting).
    """
    TASK_DEPTH.set({})
    reset_global_depth()


def get_all_depths() -> dict[str, int]:
    """Get all current depth values.

    Returns:
        Dict of task_id -> depth for debugging/logging.
    """
    return TASK_DEPTH.get().copy()
