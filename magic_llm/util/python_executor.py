import asyncio
import json
import logging
import os
import signal
import subprocess
import sys

from magic_llm.exception.ChatException import ToolOutputLimitError, tool_output_limit_message

logger = logging.getLogger(__name__)

#: What ``PythonExecutor`` does with printed output over ``max_output_chars``.
OUTPUT_LIMIT_MODES = ('error', 'preview')

# Builtins to block in restricted mode
_RESTRICTED_BUILTINS_BLOCK = frozenset({
    'open', 'exec', 'eval', 'compile', '__import__', 'input', 'breakpoint',
})


class PythonExecutor:
    """Callable tool that executes Python code with configurable safety modes.

    Registered as a tool via its __call__ method.
    magic-llm's normalize_openai_tools() auto-extracts schema from
    the __call__ signature: (code: str) -> str

    Output limit: ``max_output_chars`` (default 8000) protects the model's
    context window, since the printed output is returned to the model as the
    tool result. Output over it is never cut silently. With
    ``output_limit="error"`` (the default) nothing of it is returned:
    ``execute_async`` raises ``ToolOutputLimitError`` and the synchronous call
    returns its JSON error (``{"error", "type": "ToolOutputLimitError",
    "output_chars", "limit_chars"}``). With ``output_limit="preview"`` the
    result is a preview that says so, with the sizes: a header line, the first
    and the last characters, and a line with how many characters in between
    were left out; the whole preview stays within ``max_output_chars``. A
    limit too small to hold a preview gives the error.

    Safety modes:
        - "subprocess" (default): Code runs in a separate process with no access
          to parent memory/state. Configurable timeout enforced.
        - "restricted_builtins": Code runs in-process with a restricted __builtins__
          dict. NOT a security boundary — determined users can escape it.
        - "in_process": Code runs in-process with full builtins. DANGER — requires
          explicit opt-in and logs a WARNING.
    """

    __name__ = "execute_python"

    def __init__(
        self,
        safety_mode: str = "subprocess",
        timeout: float = 30.0,
        max_output_chars: int = 8000,
        output_limit: str = 'error',
    ):
        if output_limit not in OUTPUT_LIMIT_MODES:
            raise ValueError(f"output_limit must be one of {OUTPUT_LIMIT_MODES}")
        self.safety_mode = safety_mode
        self.timeout = timeout
        # Protects the model's context window (see the class doc).
        self.max_output_chars = max_output_chars
        self.output_limit = output_limit

        if self.safety_mode == "in_process":
            logger.warning(
                "PythonExecutor running with safety_mode='in_process' — "
                "arbitrary code execution is enabled. Do not use with untrusted code."
            )

    @property
    def tool_schema(self) -> dict:
        """OpenAI-compatible tool definition dict."""
        return {
            "type": "function",
            "function": {
                "name": "execute_python",
                "description": "Execute Python code and return stdout output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python source code to execute",
                        }
                    },
                    "required": ["code"],
                },
            },
        }

    @property
    def tool_callable(self):
        """Return self as the callable executor."""
        return self

    def __call__(self, code: str) -> str:
        """Execute Python code and return stdout output.

        Args:
            code: Python source code to execute.

        Returns:
            stdout output as a string, or an error JSON string on failure.
        """
        if self.safety_mode == "subprocess":
            return self._exec_subprocess(code)
        elif self.safety_mode == "restricted_builtins":
            return self._exec_restricted(code)
        else:
            return self._exec_in_process(code)

    async def execute_async(self, code: str) -> str:
        """Execute as a tool, raising failures and reaping cancelled subprocesses.

        The synchronous API keeps its historical JSON-error return value.
        Explicit in-process modes run in a thread and cannot forcibly stop
        arbitrary Python code; subprocess is the cancellable default.
        """
        if self.safety_mode != "subprocess":
            execute = self._exec_restricted if self.safety_mode == "restricted_builtins" else self._exec_in_process
            return await asyncio.to_thread(execute, code, raise_errors=True)

        # Shield creation so cancellation cannot lose ownership of a child
        # between OS spawn and asyncio returning its Process object.
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, "-u", "-c", code,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        ))
        try:
            process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            process = await spawn
            await self._terminate_subprocess(process)
            raise

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=self.timeout)
        except asyncio.TimeoutError as exc:
            await self._terminate_subprocess(process)
            raise TimeoutError(f"Execution timed out after {self.timeout}s") from exc
        except BaseException:
            await self._terminate_subprocess(process)
            raise
        if process.returncode != 0:
            raise RuntimeError(stderr.decode(errors="replace").strip() or "Unknown error")
        return self._limit_output(stdout.decode(errors="replace"), raise_errors=True)

    @staticmethod
    async def _terminate_subprocess(process) -> None:
        # A grandchild can retain the parent's stdout/stderr pipes after the
        # parent exits. Terminate the owned group, even with a returncode set,
        # before waiting for communication to finish.
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            elif process.returncode is None:
                process.kill()
        except ProcessLookupError:
            pass
        await process.communicate()

    def _exec_subprocess(self, code: str) -> str:
        """Execute code in a separate subprocess with timeout."""
        # Use -u for unbuffered output, -c to run code string
        cmd = [sys.executable, "-u", "-c", code]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            output = result.stdout
            if result.returncode != 0:
                error_info = result.stderr.strip() if result.stderr else "Unknown error"
                return json.dumps({"error": error_info})
            return self._limit_output(output, raise_errors=False)
        except subprocess.TimeoutExpired:
            return json.dumps({
                "error": f"Execution timed out after {self.timeout}s"
            })
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _exec_restricted(self, code: str, *, raise_errors: bool = False) -> str:
        """Execute code in-process with restricted builtins.

        NOTE: This is NOT a security boundary. Determined users can escape
        via object introspection (e.g., ().__class__.__bases__[0].__subclasses__()).
        """
        # Build a restricted builtins dict
        safe_builtins = {}
        for name, value in __builtins__.items() if isinstance(__builtins__, dict) else dir(__builtins__):
            if isinstance(__builtins__, dict):
                if name not in _RESTRICTED_BUILTINS_BLOCK:
                    safe_builtins[name] = value
            else:
                if name not in _RESTRICTED_BUILTINS_BLOCK:
                    safe_builtins[name] = getattr(__builtins__, name)

        # Remove blocked names explicitly
        for blocked in _RESTRICTED_BUILTINS_BLOCK:
            safe_builtins.pop(blocked, None)

        globals_dict = {"__builtins__": safe_builtins}

        try:
            # Capture stdout
            import io
            import contextlib

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, globals_dict)  # noqa: S102
        except Exception as e:
            if raise_errors:
                raise
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        return self._limit_output(buf.getvalue(), raise_errors=raise_errors)

    def _exec_in_process(self, code: str, *, raise_errors: bool = False) -> str:
        """Execute code in-process with full builtins access.

        WARNING: This allows arbitrary code execution. Only use with trusted code.
        """
        try:
            import io
            import contextlib

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, {})  # noqa: S102
        except Exception as e:
            if raise_errors:
                raise
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        return self._limit_output(buf.getvalue(), raise_errors=raise_errors)

    def _limit_output(self, output: str, *, raise_errors: bool) -> str:
        """*output* within ``max_output_chars``: whole, a labelled preview, or the error."""
        size, limit = len(output), self.max_output_chars
        if size <= limit:
            return output
        if self.output_limit == 'preview':
            preview = self._preview(output, limit)
            if preview is not None:
                return preview
        if raise_errors:
            raise ToolOutputLimitError(self.__name__, size, limit)
        return json.dumps({"error": tool_output_limit_message(self.__name__, size, limit),
                           "type": "ToolOutputLimitError", "output_chars": size, "limit_chars": limit})

    @staticmethod
    def _preview(output: str, limit: int) -> str | None:
        """The first and last characters of *output*, labelled, within *limit*; None if none fit."""
        size = len(output)
        header = (f"[Output preview: the output is {size} characters, over the {limit}-character "
                  "limit. Its first and last characters follow; the middle is left out.]\n")
        # Sized for the largest count the gap line can hold, so the preview fits.
        gap_room = len(f"\n[... {size} characters left out ...]\n")
        budget = limit - len(header) - gap_room
        if budget < 2:
            return None
        head, tail = budget - budget // 2, budget // 2
        gap = f"\n[... {size - head - tail} characters left out ...]\n"
        return header + output[:head] + gap + output[size - tail:]
