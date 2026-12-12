"""ToolExecutor — isolated tool execution with parallel support and structured results.

This module provides the ToolExecutor class responsible for:
- Tool registration and lookup
- Synchronous and parallel execution via concurrent.futures
- Async execution variants (execute_async, execute_parallel_async)
- Per-tool timeout enforcement
- Fingerprint-based deduplication (opt-in)
- Structured error capture (ToolResult with is_error, error, error_type)
- Ordering of serial (stateful) tools, in batches and across single calls
- Cancellation of a running call by its id
- Results over their size limit: never cut; a fitter's smaller output or a
  ToolOutputLimitError result

Extension points for a subclass or a host (public, documented):
``error_result``, ``output_limit_result``, ``fingerprint``, ``timeout_for``,
``content_limit``, ``serialize_output``, ``fork``, ``cancel`` and
``set_result_fitter``.
"""

from __future__ import annotations

import asyncio
import copy
import contextvars
import hashlib
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable

from magic_llm.agent.types import CanonicalToolCall, ToolResult
from magic_llm.exception.ChatException import ToolOutputLimitError, tool_output_limit_message
from magic_llm.util import is_async_callable
from magic_llm.util.async_bridge import await_thread_future, submit_in_daemon_thread


CURRENT_TOOL_CALL: contextvars.ContextVar[CanonicalToolCall | None] = contextvars.ContextVar(
    'magic_llm_current_tool_call', default=None
)
"""Current invocation identity, isolated across concurrent tool tasks/threads."""

#: Default size limit of one tool result, in serialized characters. It
#: protects the model's context window: every result is sent back to the
#: model as a message of the conversation. A result over its limit is never
#: cut: the model receives a ``ToolOutputLimitError`` (see
#: ``ToolExecutor.output_limit_result``).
DEFAULT_MAX_CONTENT_SIZE = 50000

#: ``error_type`` of a result whose output was over its size limit.
TOOL_OUTPUT_LIMIT_ERROR = "ToolOutputLimitError"


class ToolExecutor:
    """Isolated tool execution with parallel support and structured results.

    Args:
        per_tool_timeout: Default timeout in seconds for each tool execution (default: 30.0).
        enable_dedup: Enable fingerprint-based deduplication (default: False).
        max_content_size: Size limit of one tool result, in serialized
            characters (default: ``DEFAULT_MAX_CONTENT_SIZE``, 50000). It
            protects the model's context window. A result over it is never
            cut: the model gets a ``ToolOutputLimitError`` result that gives
            the output's size and the limit and asks for a narrower call,
            and the ``ToolResult`` has ``output_limit_exceeded=True``,
            ``output_chars`` and ``output_limit_chars``.
        max_content_sizes: Per-tool-name max content size overrides.
            Key is tool name, value is max chars. Takes precedence over global.
        tool_timeouts: Per-tool-name timeout overrides in seconds.
            Key is tool name, value is timeout. Takes precedence over per_tool_timeout.
        serial_tools: Stateful tools. In a batch they are barriers; across
            concurrent single calls (``execute_async`` called by a host one
            call at a time) they run one at a time, in arrival order.
        result_fitter: ``fitter(tool_name, output, limit)`` called when a
            result's serialized size exceeds its limit. It returns a smaller
            output that says what it left out (a labelled preview, the first
            items of a list with their count), or None. The fitted output is
            sent with ``output_limit_exceeded=True`` and ``is_error=False``.
            None, or a fitted output still over the limit, gives the
            ``ToolOutputLimitError`` result.
    """

    def __init__(
        self,
        per_tool_timeout: float = 30.0,
        enable_dedup: bool = False,
        max_content_size: int = DEFAULT_MAX_CONTENT_SIZE,
        max_content_sizes: dict[str, int] | None = None,
        tool_timeouts: dict[str, float] | None = None,
        dedup_excluded_tools: set[str] | None = None,
        max_parallel_tools: int = 8,
        serial_tools: set[str] | None = None,
        result_fitter: Callable[[str, Any, int], Any] | None = None,
    ) -> None:
        if isinstance(max_parallel_tools, bool) or max_parallel_tools < 1:
            raise ValueError("max_parallel_tools must be a positive integer")
        self._max_parallel_tools = max_parallel_tools
        self._serial_tools = set(serial_tools or ())
        self._per_tool_timeout = per_tool_timeout
        self._enable_dedup = enable_dedup
        self._max_content_size = max_content_size
        self._max_content_sizes = max_content_sizes or {}
        self._tool_timeouts = tool_timeouts or {}
        self._dedup_excluded_tools = set(dedup_excluded_tools or set())
        self._registry: dict[str, Callable[..., Any]] = {}
        self._dedup_cache: dict[str, ToolResult] = {}
        self._complete_output_tools: set[str] = set()
        self._propagated_errors: tuple[type[Exception], ...] = ()
        self._result_fitter = result_fitter
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        # Per-run: the calls in flight, the cancellations asked for, and the
        # locks that order serial tools across single calls.
        self._running: dict[str, asyncio.Future[Any]] = {}
        self._cancel_requested: set[str] = set()
        self._async_serial_lock: asyncio.Lock | None = None
        self._sync_serial_lock = threading.Lock()

    def fork(self):
        """Return a per-run copy.

        The copy has its own registry, result cache, limits, calls in flight
        and serial-tool locks. Every other attribute, including a subclass's,
        is shared with the parent (a shallow copy); a subclass that needs its
        own copy of something overrides ``fork`` and calls this first.
        """
        clone = copy.copy(self)
        clone._registry = dict(self._registry)
        clone._dedup_cache = {}
        clone._dedup_excluded_tools = set(self._dedup_excluded_tools)
        clone._serial_tools = set(self._serial_tools)
        clone._max_content_sizes = dict(self._max_content_sizes)
        clone._tool_timeouts = dict(self._tool_timeouts)
        clone._complete_output_tools = set(self._complete_output_tools)
        clone._reset_run_state()
        return clone

    def set_result_fitter(self, fitter: Callable[[str, Any, int], Any] | None) -> None:
        """Set the fitter used for results over their size limit (see the class doc)."""
        if fitter is not None and not callable(fitter):
            raise TypeError("result fitter must be callable")
        self._result_fitter = fitter

    def cancel(self, tool_call_id: str) -> bool:
        """Cancel a call in flight in ``execute_async``, by its id.

        The call returns a ``ToolCallCancelled`` result instead of its
        output. An async tool is cancelled; a sync tool's thread cannot be
        stopped and finishes on its own, its result discarded. Call this from
        the event loop the call runs on. Returns whether a call was found.
        """
        waiter = self._running.get(tool_call_id)
        if waiter is None or waiter.done():
            return False
        self._cancel_requested.add(tool_call_id)
        waiter.cancel()
        return True

    def running_call_ids(self) -> frozenset[str]:
        """Ids of the calls in flight in ``execute_async``."""
        return frozenset(call_id for call_id, waiter in self._running.items() if not waiter.done())

    def with_options(self, options: dict[str, Any]):
        """Return a run-local executor with validated execution limit overrides.

        Forking preserves TaskExecutor manifests and shared task semaphores,
        while changes to ordinary tool limits never mutate the parent client.
        """
        allowed = {'per_tool_timeout', 'max_parallel_tools', 'max_content_size', 'enable_dedup'}
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unknown tool executor options: {sorted(unknown)}")
        for name, value in options.items():
            if name == 'enable_dedup':
                valid = isinstance(value, bool)
            elif name in {'max_parallel_tools', 'max_content_size'}:
                valid = isinstance(value, int) and not isinstance(value, bool) and value > 0
            else:
                valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"Invalid tool executor option {name}: {value!r}")
        clone = self.fork()
        for name, value in options.items():
            setattr(clone, '_' + name, value)
        return clone

    def propagate_errors(self, *exception_classes: type[Exception]) -> None:
        """Host-only terminal failure policy, preserved by isolated run forks.

        Authoritative admission failures must escape the native loop rather
        than become ordinary model-visible tool errors. This typed policy is
        deliberately absent from authored/JSON executor options. Ordinary
        tool failures and returned negative receipts retain their behavior.
        """
        if any(not isinstance(cls, type) or not issubclass(cls, Exception)
               for cls in exception_classes):
            raise TypeError("Terminal tool errors must be Exception subclasses")
        self._propagated_errors = tuple(dict.fromkeys(self._propagated_errors + exception_classes))

    @staticmethod
    def serialize_output(output: Any) -> str:
        """Exact untruncated content serialization used by ordinary tools."""
        try:
            return json.dumps(output)
        except (TypeError, ValueError):
            return str(output)

    def content_limit(self, tool_name: str) -> int:
        """Effective serialized character limit after per-tool overrides."""
        return self._max_content_sizes.get(tool_name, self._max_content_size)

    def require_complete_output(self, *names: str) -> None:
        """Hold these tools' every result, error results included, to the limit.

        Their results skip the result fitter, and an error result over the
        limit (a long exception message) becomes the ``ToolOutputLimitError``
        result too. Every tool's successful output is held to the limit.
        """
        self._complete_output_tools.update(names)
        for name in names:
            self._invalidate_tool_cache(name)

    def _requires_complete_output(self, name: str) -> bool:
        return (name in self._complete_output_tools or
                bool(getattr(self._registry.get(name), '_require_complete_output', False)))

    def _limit_complete_result(self, result: ToolResult) -> ToolResult:
        if (self._requires_complete_output(result.name) and
                len(result.content) > self.content_limit(result.name)):
            limited = self.output_limit_result(
                CanonicalToolCall(result.tool_call_id, result.name, {}),
                len(result.content), self.content_limit(result.name), result.duration_ms)
            return result.model_copy(update=limited.model_dump(
                include={"content", "is_error", "error", "error_type", "output_limit_exceeded",
                         "output_chars", "output_limit_chars"}))
        return result

    @staticmethod
    def output_limit_result(
        tool_call: CanonicalToolCall, output_chars: int, limit: int, duration_ms: float = 0.0,
        fit_within: int | None = None,
    ) -> ToolResult:
        """The result for an output of *output_chars* over its *limit*.

        Nothing of the output is sent. The model reads
        ``{"error": ..., "type": "ToolOutputLimitError", "output_chars": N,
        "limit_chars": L}``, where the error says the limit keeps tool results
        within its context window and asks for a narrower call. The content
        itself stays within *fit_within* (default: *limit*): a shorter
        envelope is used when the full one does not fit, and a limit too small
        for any error raises ``ValueError`` (a configuration error, not a tool
        failure).
        """
        fit_within = limit if fit_within is None else fit_within
        message = tool_output_limit_message(tool_call.name, output_chars, limit)
        for envelope in (
            {"error": message, "type": TOOL_OUTPUT_LIMIT_ERROR,
             "output_chars": output_chars, "limit_chars": limit},
            {"error": "Tool output exceeds limit", "type": TOOL_OUTPUT_LIMIT_ERROR,
             "output_chars": output_chars, "limit_chars": limit},
            {"error": "Tool output exceeds limit", "type": TOOL_OUTPUT_LIMIT_ERROR},
        ):
            content = json.dumps(envelope)
            if len(content) <= fit_within:
                break
        else:
            raise ValueError('Tool content limit cannot fit an atomic error result')
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=content,
            is_error=True,
            error=message,
            error_type=TOOL_OUTPUT_LIMIT_ERROR,
            duration_ms=duration_ms,
            output_limit_exceeded=True,
            output_chars=output_chars,
            output_limit_chars=limit,
        )

    @staticmethod
    def _invoke_sync(fn: Callable[..., Any], tool_call: CanonicalToolCall) -> Any:
        token = CURRENT_TOOL_CALL.set(tool_call)
        try:
            return fn(**tool_call.arguments)
        finally:
            CURRENT_TOOL_CALL.reset(token)

    @staticmethod
    async def _invoke_async(fn: Callable[..., Any], tool_call: CanonicalToolCall) -> Any:
        token = CURRENT_TOOL_CALL.set(tool_call)
        try:
            return await fn(**tool_call.arguments)
        finally:
            CURRENT_TOOL_CALL.reset(token)

    def _can_deduplicate(self, name: str) -> bool:
        """Invocation controls must observe every call, including repeated arguments.

        Graph adapters declare this on their callable; looking up the current
        registration also restores normal caching when a wrapper is replaced.
        Explicit caller-configured exclusions continue to apply independently.
        """
        return (
            self._enable_dedup
            and name not in self._dedup_excluded_tools
            and not getattr(self._registry.get(name), '_disable_dedup', False)
        )

    def exclude_from_dedup(self, *names: str) -> None:
        """Exclude stateful tools from fingerprint deduplication."""
        self._dedup_excluded_tools.update(names)

    def serialize_tools(self, *names: str) -> None:
        """Make stateful calls ordered barriers within each model tool batch."""
        self._serial_tools.update(names)

    def _invalidate_tool_cache(self, name: str) -> None:
        self._dedup_cache = {key: value for key, value in self._dedup_cache.items()
                             if value.name != name}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        """Register a tool callable under the given name.

        Args:
            name: The tool name used for lookup during execution.
            fn: The callable to invoke when the tool is executed.
        """
        self._invalidate_tool_cache(name)
        self._registry[name] = fn

    def registered_names(self) -> frozenset[str]:
        """Read-only names available for host collision checks before registration."""
        return frozenset(self._registry)

    def unregister(self, name: str) -> bool:
        """Remove a registered tool by name.

        Args:
            name: The tool name to remove.

        Returns:
            True if the tool was found and removed, False otherwise.
        """
        if name in self._registry:
            del self._registry[name]
            self._invalidate_tool_cache(name)
            return True
        return False

    def register_many(self, tools: list[tuple[str, Callable[..., Any]]]) -> None:
        """Register multiple tools at once.

        Args:
            tools: A list of (name, fn) tuples.
        """
        for name, fn in tools:
            self.register(name, fn)

    def execute(self, tool_call: CanonicalToolCall) -> ToolResult:
        """Execute a single tool call synchronously.

        Args:
            tool_call: The canonical tool call to execute.

        Returns:
            A ToolResult with the execution outcome (success or error).
        """
        # Refuse calls whose arguments failed to parse upstream — running the
        # tool with silently-emptied arguments executes it with wrong input.
        malformed = self._malformed_arguments_result(tool_call)
        if malformed is not None:
            return self._limit_complete_result(malformed)

        # Check dedup cache
        dedup_enabled = self._can_deduplicate(tool_call.name)
        if dedup_enabled:
            fingerprint = self.fingerprint(
                tool_call.name, tool_call.arguments
            )
            if fingerprint in self._dedup_cache:
                cached = self._dedup_cache[fingerprint].model_copy()
                cached.tool_call_id = tool_call.id
                cached.is_deduplicated = True
                return cached

        start = time.monotonic()

        # Look up tool
        fn = self._registry.get(tool_call.name)
        if fn is None:
            return self._limit_complete_result(self._unknown_tool_result(tool_call, start))

        # Execute with timeout (per-tool override supported)
        effective_timeout = self.timeout_for(tool_call.name)
        serial = tool_call.name in self._serial_tools
        if serial:
            self._sync_serial_lock.acquire()
        try:
            future = submit_in_daemon_thread(self._invoke_sync, fn, tool_call)
            output = future.result(timeout=effective_timeout)
        except FuturesTimeoutError as exc:
            if isinstance(exc, self._propagated_errors):
                raise
            # On 3.11+ concurrent.futures.TimeoutError is the builtin
            # TimeoutError, so a TimeoutError raised *inside* the tool lands
            # here too. The future tells the two apart: an expired deadline
            # leaves it unfinished; a tool-raised TimeoutError completed it.
            if future.done():
                return self._limit_complete_result(self.error_result(tool_call, start, exc))
            return self._limit_complete_result(self._deadline_result(tool_call, start, effective_timeout))
        except Exception as exc:
            if isinstance(exc, self._propagated_errors):
                raise
            return self._limit_complete_result(self.error_result(tool_call, start, exc))
        finally:
            if serial:
                self._sync_serial_lock.release()

        duration_ms = (time.monotonic() - start) * 1000
        result = self._build_output_result(tool_call, output, duration_ms)

        # Cache for dedup
        if dedup_enabled and not result.is_error:
            self._dedup_cache[fingerprint] = result

        return result

    def execute_parallel(
        self, tool_calls: list[CanonicalToolCall]
    ) -> list[ToolResult]:
        """Execute multiple tool calls in parallel using ThreadPoolExecutor.

        Results are returned in the same order as the input calls.

        Args:
            tool_calls: The list of canonical tool calls to execute.

        Returns:
            A list of ToolResult objects in input order.
        """
        if not tool_calls:
            return []

        results: list[ToolResult] = []
        for batch in self._ordered_batches(tool_calls):
            with ThreadPoolExecutor(max_workers=min(len(batch), self._max_parallel_tools)) as executor:
                results.extend(executor.map(self.execute, batch))
        return results

    def _ordered_batches(self, tool_calls: list[CanonicalToolCall]):
        # Stateful operations form barriers. Independent read tools may run
        # concurrently; repeated dedup fingerprints wait for their first result.
        batch: list[CanonicalToolCall] = []
        seen: set[str] = set()
        for call in tool_calls:
            fingerprint = self.fingerprint(call.name, call.arguments)
            duplicate = (self._can_deduplicate(call.name)
                         and fingerprint in seen)
            if call.name in self._serial_tools or duplicate:
                if batch:
                    yield batch
                    batch = []
                yield [call]
            else:
                batch.append(call)
            seen.add(fingerprint)
        if batch:
            yield batch

    async def execute_async(self, tool_call: CanonicalToolCall) -> ToolResult:
        """Execute a single tool call, supporting both sync and async callables.

        If the callable is async, it is awaited directly. If sync, it runs
        in a worker thread to avoid blocking the event loop.

        Args:
            tool_call: The canonical tool call to execute.

        Returns:
            A ToolResult with the execution outcome.
        """
        malformed = self._malformed_arguments_result(tool_call)
        if malformed is not None:
            return self._limit_complete_result(malformed)

        # Check dedup cache
        dedup_enabled = self._can_deduplicate(tool_call.name)
        if dedup_enabled:
            fingerprint = self.fingerprint(
                tool_call.name, tool_call.arguments
            )
            if fingerprint in self._dedup_cache:
                cached = self._dedup_cache[fingerprint].model_copy()
                cached.tool_call_id = tool_call.id
                cached.is_deduplicated = True
                return cached

        start = time.monotonic()

        # Look up tool
        fn = self._registry.get(tool_call.name)
        if fn is None:
            return self._limit_complete_result(self._unknown_tool_result(tool_call, start))

        effective_timeout = self.timeout_for(tool_call.name)
        call_id = tool_call.id or ""
        waiter = asyncio.ensure_future(
            self._invoke_with_deadline(fn, tool_call, start, effective_timeout))
        if call_id:
            self._running[call_id] = waiter
        try:
            output, failed = await waiter
        except asyncio.CancelledError:
            task = asyncio.current_task()
            outer_cancelled = bool(getattr(task, "cancelling", lambda: 0)())
            if call_id in self._cancel_requested and not outer_cancelled:
                return self._limit_complete_result(self._cancelled_result(tool_call, start))
            waiter.cancel()
            raise
        finally:
            if call_id and self._running.get(call_id) is waiter:
                del self._running[call_id]
            self._cancel_requested.discard(call_id)
        if failed is not None:
            return failed

        duration_ms = (time.monotonic() - start) * 1000
        result = self._build_output_result(tool_call, output, duration_ms)

        if dedup_enabled and not result.is_error:
            self._dedup_cache[fingerprint] = result

        return result

    async def _invoke_with_deadline(
        self, fn: Callable[..., Any], tool_call: CanonicalToolCall,
        start: float, effective_timeout: float,
    ) -> tuple[Any, ToolResult | None]:
        """Run one call under its deadline: ``(output, None)`` or ``(None, failure)``.

        A serial tool holds the run's serial lock for the whole call.
        """
        lock = None
        if tool_call.name in self._serial_tools:
            if self._async_serial_lock is None:
                self._async_serial_lock = asyncio.Lock()
            lock = self._async_serial_lock
            await lock.acquire()
        invocation: Any = None
        try:
            if is_async_callable(fn):
                invocation = asyncio.ensure_future(self._invoke_async(fn, tool_call))
                output = await asyncio.wait_for(
                    invocation, timeout=effective_timeout
                )
            else:
                invocation = submit_in_daemon_thread(self._invoke_sync, fn, tool_call)
                output = await await_thread_future(
                    invocation, timeout=effective_timeout
                )
            return output, None
        except asyncio.TimeoutError as exc:
            if isinstance(exc, self._propagated_errors):
                raise
            # asyncio.TimeoutError is the builtin TimeoutError on 3.11+, so a
            # TimeoutError raised *by the tool itself* is caught here as well.
            # An expired executor deadline cancels the task (or leaves the
            # thread future unfinished); a tool-raised TimeoutError completes
            # the invocation normally.
            if isinstance(invocation, asyncio.Task):
                hit_deadline = invocation.cancelled() or not invocation.done()
            else:
                hit_deadline = invocation is None or not invocation.done()
            if not hit_deadline:
                return None, self._limit_complete_result(self.error_result(tool_call, start, exc))
            return None, self._limit_complete_result(self._deadline_result(tool_call, start, effective_timeout))
        except asyncio.CancelledError:
            if isinstance(invocation, asyncio.Task) and not invocation.done():
                invocation.cancel()
            raise
        except Exception as exc:
            if isinstance(exc, self._propagated_errors):
                raise
            return None, self._limit_complete_result(self.error_result(tool_call, start, exc))
        finally:
            if lock is not None:
                lock.release()

    async def execute_parallel_async(
        self, tool_calls: list[CanonicalToolCall]
    ) -> list[ToolResult]:
        """Execute multiple tool calls in parallel using asyncio.gather.

        Args:
            tool_calls: The list of canonical tool calls to execute.

        Returns:
            A list of ToolResult objects in input order.
        """
        if not tool_calls:
            return []

        results: list[ToolResult] = []
        semaphore = asyncio.Semaphore(self._max_parallel_tools)

        async def execute_bounded(call: CanonicalToolCall) -> ToolResult:
            async with semaphore:
                return await self.execute_async(call)

        for batch in self._ordered_batches(tool_calls):
            tasks = [asyncio.create_task(execute_bounded(call)) for call in batch]
            try:
                results.extend(await asyncio.gather(*tasks))
            except BaseException:
                # gather does not cancel siblings when one child fails/cancels.
                # Never leave detached tools running after a batch has aborted.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        return results

    # ─── Internal helpers ───────────────────────────────────────────────

    @staticmethod
    def _malformed_arguments_result(tool_call: CanonicalToolCall) -> ToolResult | None:
        """Return an error result for calls whose arguments failed to parse."""
        arguments_error = getattr(tool_call, "arguments_error", None)
        if not arguments_error:
            return None
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=json.dumps(
                {"error": arguments_error, "type": "MalformedArgumentsError"}
            ),
            is_error=True,
            error=arguments_error,
            error_type="MalformedArgumentsError",
            duration_ms=0.0,
        )

    @staticmethod
    def _unknown_tool_result(
        tool_call: CanonicalToolCall, start: float
    ) -> ToolResult:
        duration_ms = (time.monotonic() - start) * 1000
        error_msg = f"Unknown tool: {tool_call.name}"
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            # The envelope, not "": an empty tool message tells the model
            # nothing, and it happily narrates the call as having worked.
            content=json.dumps({"error": error_msg, "type": "UnknownToolError"}),
            is_error=True,
            error=error_msg,
            error_type="UnknownToolError",
            duration_ms=duration_ms,
        )

    @staticmethod
    def _cancelled_result(tool_call: CanonicalToolCall, start: float) -> ToolResult:
        duration_ms = (time.monotonic() - start) * 1000
        error_msg = f"Tool '{tool_call.name}' was cancelled"
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=json.dumps({"error": error_msg, "type": "ToolCallCancelled"}),
            is_error=True,
            error=error_msg,
            error_type="ToolCallCancelled",
            duration_ms=duration_ms,
        )

    @staticmethod
    def _deadline_result(
        tool_call: CanonicalToolCall, start: float, effective_timeout: float
    ) -> ToolResult:
        duration_ms = (time.monotonic() - start) * 1000
        error_msg = (
            f"Tool '{tool_call.name}' timed out after {effective_timeout}s"
        )
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=json.dumps({"error": error_msg, "type": "TimeoutError"}),
            is_error=True,
            error=error_msg,
            error_type="TimeoutError",
            duration_ms=duration_ms,
        )

    @staticmethod
    def error_result(
        tool_call: CanonicalToolCall, start: float, exc: BaseException
    ) -> ToolResult:
        """The failed result for an exception a tool raised.

        The model reads ``{"error": str(exc), "type": <class name>}``. A
        subclass overrides this to report its own refusals another way, and
        calls ``ToolExecutor.error_result`` for everything else.
        """
        duration_ms = (time.monotonic() - start) * 1000
        if isinstance(exc, ToolOutputLimitError):
            # The tool held its own output to a limit: the same result as the
            # executor's limit gives, sizes included.
            return ToolExecutor.output_limit_result(
                tool_call, exc.output_chars, exc.limit_chars, duration_ms, fit_within=sys.maxsize)
        error_type = type(exc).__name__
        # str(exc) is "" for a bare raise of many exception types; an empty
        # error renders as an unexplained failure everywhere downstream.
        error_msg = str(exc) or f"Tool '{tool_call.name}' raised {error_type}"
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=json.dumps({"error": error_msg, "type": error_type}),
            is_error=True,
            error=error_msg,
            error_type=error_type,
            duration_ms=duration_ms,
        )

    def _build_output_result(
        self, tool_call: CanonicalToolCall, output: Any, duration_ms: float
    ) -> ToolResult:
        """Serialize a successful tool return; an output over its limit is never cut."""
        if self._requires_complete_output(tool_call.name):
            return self._limit_complete_result(ToolResult(
                tool_call_id=tool_call.id, name=tool_call.name,
                content=self.serialize_output(output), duration_ms=duration_ms,
            ))
        content, full_chars = self._serialize_output_with_size(
            output, tool_name=tool_call.name
        )
        limit = self._resolve_max_content_size(tool_call.name)
        if full_chars <= limit:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                content=content,
                is_error=False,
                duration_ms=duration_ms,
            )
        if self._result_fitter is not None:
            fitted = self._result_fitter(tool_call.name, output, limit)
            if fitted is not None:
                fitted_content, fitted_chars = self._serialize_output_with_size(
                    fitted, tool_name=tool_call.name
                )
                if fitted_chars <= limit:
                    return ToolResult(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        content=fitted_content,
                        is_error=False,
                        duration_ms=duration_ms,
                        output_limit_exceeded=True,
                        output_chars=full_chars,
                        output_limit_chars=limit,
                    )
        return self.output_limit_result(tool_call, full_chars, limit, duration_ms)

    def timeout_for(self, tool_name: str) -> float:
        """Resolve the effective timeout for a tool name.

        Per-tool override takes precedence over the global per_tool_timeout.

        Args:
            tool_name: The name of the tool.

        Returns:
            The effective timeout in seconds.
        """
        return self._tool_timeouts.get(tool_name, self._per_tool_timeout)

    def _execute_with_timeout(
        self, fn: Callable[..., Any], arguments: dict[str, Any],
        timeout: float | None = None,
    ) -> Any:
        """Execute a callable in a daemon thread with timeout enforcement.

        Args:
            fn: The callable to execute.
            arguments: The arguments to pass to the callable.
            timeout: Optional explicit timeout. Falls back to per_tool_timeout if None.

        Returns:
            The return value of the callable.

        Raises:
            FuturesTimeoutError: If execution exceeds the timeout.
        """
        effective_timeout = timeout if timeout is not None else self._per_tool_timeout
        future = submit_in_daemon_thread(fn, **arguments)
        return future.result(timeout=effective_timeout)

    def _resolve_max_content_size(self, tool_name: str) -> int:
        """Resolve the effective max content size for a tool name.

        Per-tool override takes precedence over the global max_content_size.

        Args:
            tool_name: The name of the tool.

        Returns:
            The effective max content size in characters.
        """
        return self.content_limit(tool_name)

    def _serialize_output_with_size(
        self, output: Any, tool_name: str | None = None
    ) -> tuple[str, int]:
        """Serialize tool output, returning ``(content, len(content))``, whole.

        The size limit is applied by the caller, which sends the
        ``ToolOutputLimitError`` result instead of a cut output.
        """
        result = self.serialize_output(output)
        return result, len(result)

    def _serialize_output(self, output: Any, tool_name: str | None = None) -> str:
        """Serialize tool output to a string, whole (retained for compatibility)."""
        content, _ = self._serialize_output_with_size(output, tool_name=tool_name)
        return content

    @staticmethod
    def fingerprint(name: str, arguments: dict[str, Any]) -> str:
        """Compute a SHA-256 fingerprint for a tool call (name and arguments).

        Uses json.dumps with sort_keys=True for deterministic hashing.

        Args:
            name: The tool name.
            arguments: The parsed arguments dict.

        Returns:
            A hex digest string.
        """
        try:
            payload = json.dumps({"name": name, "args": arguments}, sort_keys=True)
        except (TypeError, ValueError):
            # Fallback for non-serializable args
            payload = json.dumps(
                {"name": name, "args": str(arguments)}, sort_keys=True
            )
        return hashlib.sha256(payload.encode()).hexdigest()
