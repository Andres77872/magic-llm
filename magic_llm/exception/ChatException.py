from copy import deepcopy

class ChatException(Exception):
    """Custom exception class for chat-related errors"""

    def __init__(self, message="A chat error occurred", error_code=None):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)

    @property
    def failure(self):
        """What failed, as a :class:`magic_llm.util.provider_errors.ProviderFailure`.

        Read from the exception chain (``__cause__``, or this error when it
        has none): the safe classification (``code``), whether a retry can
        help and why (``retry_class``: ``"rate_limit"``, ``"timeout"``,
        ``"unavailable"`` or ``None``), the HTTP status, the typed provider
        error kind, ``retry_after`` and the original exception's class name.
        A refusal the library made itself has its ``error_code`` as ``code``
        and no status. ``HttpError`` has the same property.
        """
        if '_failure' in self.__dict__:
            return self.__dict__['_failure']
        from magic_llm.util.provider_errors import provider_failure
        return provider_failure(self.__cause__ if self.__cause__ is not None else self)

    @failure.setter
    def failure(self, value):
        # Subclasses written before this property may assign their own value.
        self.__dict__['_failure'] = value


class ProviderGenerationError(ChatException):
    """Every attempt of a generation failed and no fallback answered.

    Raised by the default retry wrappers of ``generate`` / ``async_generate``
    (``error_code="GENERATION_ERROR"``) and ``stream_generate`` /
    ``async_stream_generate`` (``"STREAM_GENERATION_ERROR"``) when no output
    reached the caller. The last attempt's error is ``__cause__``; its
    classification is :attr:`failure`. ``attempts`` is how many attempts
    were made. ``usage``: for a stream, the token usage the failed attempts
    reported (a ``UsageModel`` with ``provider_extra["attempts"]``), or
    ``None`` when they reported none.

    A stream raises it; it never yields a chunk for the failure.
    """

    def __init__(self, message: str, *, error_code: str, attempts: int, usage=None):
        self.attempts = attempts
        self.usage = usage
        super().__init__(message, error_code=error_code)


class ProviderProtocolError(ValueError):
    """A provider response or stream broke the wire protocol.

    Raised by the library's own checks (a stream with no terminal event, a
    frame without choices). The message is the library's wording, never
    provider text, so it is kept in retries, logs and callbacks.
    """


class UnsupportedFeatureError(ChatException):
    """The selected provider path has no native mechanism for a requested feature.

    Raised before any request is sent. ``provider`` names the provider or
    engine and ``feature`` the request option it cannot honour, such as
    ``structured_output``. The library never falls back to an approximation
    (a prompt instruction, text extraction) in its place.
    """

    def __init__(self, provider: str, feature: str, detail: str | None = None):
        self.provider = provider
        self.feature = feature
        self.detail = detail
        message = f"Provider '{provider}' does not support {feature}"
        super().__init__(f'{message}: {detail}' if detail else message,
                         error_code='PROVIDER_FEATURE_UNSUPPORTED')


class RequestOptionsError(ChatException, ValueError):
    """Request options that contradict each other or cannot be mapped.

    Raised before any request is sent, so retrying cannot change it.
    """

    def __init__(self, message: str):
        super().__init__(message, error_code='INVALID_REQUEST_OPTIONS')


class StructuredOutputValidationError(ChatException):
    """A structured response is not valid JSON or does not match its schema.

    ``json_path`` locates the failing value (``$`` is the whole document,
    ``$.items[0].name`` a nested one). ``reason`` names the failed schema
    rule without quoting the response. ``detail`` is the validator's own
    message, which may quote the value, so keep it out of shared logs.
    """

    def __init__(self, json_path: str, reason: str, *, schema_path: str | None = None,
                 validator: str | None = None, detail: str | None = None):
        self.json_path = json_path
        self.reason = reason
        self.schema_path = schema_path
        self.validator = validator
        self.detail = detail
        super().__init__(f'Structured output is invalid at {json_path}: {reason}',
                         error_code='STRUCTURED_OUTPUT_INVALID')


class RequestValidationError(ChatException):
    """Mandatory input validation failure: never retry, log bodies or fallback.

    The original host error remains available for application error mapping;
    the outward message is safe for routine diagnostics.
    """
    def __init__(self, validation_error):
        self.validation_error = validation_error
        self.outcome = deepcopy(getattr(validation_error, "outcome", None))
        code = getattr(validation_error, 'code', None) or getattr(validation_error, 'error_code', None) or getattr(self.outcome, 'code', None) or 'REQUEST_VALIDATION_FAILED'
        self.code = code
        super().__init__('Provider request rejected by mandatory validation', error_code=code)


class ToolOutputLimitError(Exception):
    """A tool's output is larger than the limit that keeps it within the model's context window.

    A tool raises it instead of returning a cut output (``PythonExecutor``
    does, from ``execute_async``). ``ToolExecutor`` turns it into a
    ``ToolOutputLimitError`` result with ``output_limit_exceeded=True``.
    ``output_chars`` is the size of the whole output and ``limit_chars``
    the limit.
    """

    def __init__(self, tool_name: str, output_chars: int, limit_chars: int):
        self.tool_name = tool_name
        self.output_chars = output_chars
        self.limit_chars = limit_chars
        super().__init__(tool_output_limit_message(tool_name, output_chars, limit_chars))


def tool_output_limit_message(tool_name: str, output_chars: int, limit_chars: int) -> str:
    """What the model reads when a tool's output is over its limit."""
    return (
        f"Tool '{tool_name}' produced {output_chars} characters, over its "
        f"{limit_chars}-character limit, which keeps tool results within the model's "
        "context window. None of the output was sent. Call the tool again with a "
        "narrower request (a filter, a smaller range, fewer items or fields, less "
        "printed output) so the result fits."
    )
