import asyncio
from magic_llm.util.provider_errors import (
    ERROR_TYPES, MESSAGES, failure_code, mentions_context_overflow, mentions_rejected_key,
    response_code, response_retry_after, response_type,
)
import json
import logging
import zlib
from typing import Any, Generator, AsyncGenerator, Optional, TypeVar, Literal

import aiohttp
import requests
import urllib3
from requests import RequestException

logger = logging.getLogger(__name__)

T = TypeVar('T')


ResponseDecodeFormat = Literal['json', 'text', 'srt', 'vtt', 'bytes']


def _decode_response(content: bytes, response_format: ResponseDecodeFormat) -> Any:
    if response_format == 'bytes':
        return content
    text = content.decode('utf-8')
    if response_format in {'text', 'srt', 'vtt'}:
        return text
    return json.loads(text)


def _headers_without_multipart_content_type(headers: Optional[dict[str, str]]) -> dict[str, str]:
    sanitized = dict(headers or {})
    for key in list(sanitized.keys()):
        if key.lower() == 'content-type':
            sanitized.pop(key)
    return sanitized


class HttpError(Exception):
    """A failed provider request, carrying only what is safe to keep.

    ``status_code``: the HTTP status, when there was one.
    ``provider_code``: a recognized provider code (auth, quota, rate limit).
    ``error_type``: a recognized typed error kind (``ERROR_TYPES``), such as
    ``context_length_exceeded``; given by the caller or read from the body.
    ``code``: the classification (``MESSAGES`` keys), e.g.
    ``PROVIDER_CONTEXT_EXCEEDED`` for a request too large for the model.
    ``retry_after``: a numeric ``retry_after`` the body gave, in seconds.

    *response_content* is classified and dropped: raw provider bodies can
    contain the supplied key or prompt text, so neither the body nor a
    message taken from it is kept. With a body, the text is the safe message
    for the classification and the status. Without one, *message* is the
    library's own wording and is kept as given.
    """

    def __init__(self, message: str, status_code: Optional[int] = None,
                 response_content: Optional[bytes] = None, error_type: Optional[str] = None):
        self.status_code = status_code
        self.provider_code = response_code(response_content)
        if not (isinstance(error_type, str) and error_type in ERROR_TYPES):
            error_type = response_type(response_content)
        self.error_type = error_type
        self.retry_after = response_retry_after(response_content)
        self.code = failure_code(status_code, self.provider_code, error_type,
                                 mentions_context_overflow(response_content),
                                 mentions_rejected_key(response_content))
        self.response_content = None
        if response_content is not None:
            message = MESSAGES[self.code] + (f' (HTTP {status_code})' if status_code is not None else '')
        super().__init__(message)

    @property
    def failure(self):
        """This failure as a ``ProviderFailure``, like ``ChatException.failure``."""
        from magic_llm.util.provider_errors import provider_failure
        return provider_failure(self)


def _requests_timed_out(error: RequestException) -> Optional[str]:
    """``'timeout'`` when a ``requests`` failure is a connect or read timeout.

    ``requests`` raises ``Timeout`` (``ConnectTimeout``, ``ReadTimeout``) for
    a request, but a read timeout while a streamed body is read arrives as a
    ``ConnectionError`` wrapping urllib3's ``ReadTimeoutError``.
    """
    if isinstance(error, requests.exceptions.Timeout):
        return 'timeout'
    if any(isinstance(arg, urllib3.exceptions.TimeoutError) for arg in error.args):
        return 'timeout'
    return None


def disable_automatic_retries(session):
    """Qualify aiohttp's retry switch instead of hiding another paid request.

    aiohttp 3.13 may retry idempotent methods after a disconnected connection.
    A missing switch is an unsupported transport, never silent compatibility.
    """
    if type(getattr(session, '_retry_connection', None)) is not bool:
        raise RuntimeError('HTTP transport does not expose qualified retry control')
    session._retry_connection = False


async def read_bounded_response(response, max_bytes: int) -> bytes:
    """Read encoded and decoded bytes under the same finite ceiling.

    Callers must disable transport auto-decompression. Unknown encodings,
    truncated streams and concatenated compressed members reject explicitly.
    """
    if type(max_bytes) is not int or not 0 < max_bytes <= 16 * 1024 * 1024:
        raise ValueError('Response byte ceiling must be a bounded positive integer')
    encoding = response.headers.get('Content-Encoding', 'identity').strip().lower()
    if encoding not in ('', 'identity', 'gzip', 'deflate'):
        raise HttpError('Unsupported controlled HTTP content encoding', response.status)
    decoder = zlib.decompressobj(31 if encoding == 'gzip' else 15) if encoding in ('gzip', 'deflate') else None
    output, wire_bytes = bytearray(), 0
    try:
        async for chunk in response.content.iter_chunked(65536):
            wire_bytes += len(chunk)
            if wire_bytes > max_bytes:
                raise HttpError('HTTP response exceeds admitted byte limit', response.status)
            decoded = decoder.decompress(chunk, max_bytes - len(output) + 1) if decoder else chunk
            if len(output) + len(decoded) > max_bytes:
                raise HttpError('HTTP response exceeds admitted byte limit', response.status)
            if decoder and (decoder.unused_data or decoder.unconsumed_tail):
                raise HttpError('Invalid or oversized controlled HTTP compression', response.status)
            output.extend(decoded)
        if decoder and not decoder.eof:
            raise HttpError('Truncated controlled HTTP compression', response.status)
    except zlib.error as error:
        raise HttpError('Invalid controlled HTTP compression', response.status) from error
    return bytes(output)


class AsyncHttpClient:
    """
    A reusable HTTP client for making asynchronous requests using aiohttp.
    """

    def __init__(self):
        self.session = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    def _ensure_session(self):
        """Ensures the session is initialized."""
        if not self.session:
            raise RuntimeError("Session not initialized. Use 'with' block or call 'connect()'.")

    async def request(
        self,
        method: str,
        url: str,
        **kwargs,
    ) -> bytes:
        """
        Makes an HTTP request.

        :param method: The HTTP method (e.g., 'POST', 'GET', etc.).
        :param url: The endpoint URL.
        :param kwargs: Additional arguments for aiohttp's request.
        :return: The response content as bytes.
        :raises: HttpError if the request fails or returns a non-200 status code.
        """
        self._ensure_session()
        timeout = aiohttp.ClientTimeout(total=kwargs.pop('timeout', 30))
        max_response_bytes = kwargs.pop('max_response_bytes', None)
        if max_response_bytes is not None and (
                type(max_response_bytes) is not int or not 0 < max_response_bytes <= 16 * 1024 * 1024):
            raise ValueError('max_response_bytes must be an integer between 1 and 16777216')
        if max_response_bytes is not None:
            # Decoding is bounded below; aiohttp automatic decompression can
            # allocate an arbitrarily expanded buffer before a consumer sees it.
            disable_automatic_retries(self.session)
            kwargs['auto_decompress'] = False
            if timeout.total is None or not 0 < timeout.total <= 300:
                raise ValueError('Controlled HTTP requires a finite timeout <= 300 seconds')
            timeout = aiohttp.ClientTimeout(total=timeout.total, connect=min(30, timeout.total),
                                            sock_read=min(30, timeout.total))
        try:
            async with self.session.request(
                method,
                url,
                timeout=timeout,
                **kwargs,
            ) as response:
                if max_response_bytes is None:
                    content = await response.read()
                else:
                    content = await read_bounded_response(response, max_response_bytes)
                if response.status != 200:
                    if max_response_bytes is not None:
                        # Controlled requests do not log private URLs or bodies.
                        raise HttpError(f'HTTP {response.status}', response.status)
                    error_msg = f"HTTP {response.status}"
                    logger.error("Provider request failed status=%s", response.status)
                    raise HttpError(error_msg, response.status, content)
                return content
        except aiohttp.ClientError as e:
            # A read or connect timeout is a ClientError too: keep it told apart
            # from a broken connection (PROVIDER_TIMEOUT, not PROVIDER_UNAVAILABLE).
            timed_out = 'timeout' if isinstance(e, asyncio.TimeoutError) else None
            if max_response_bytes is not None:
                raise HttpError('Controlled HTTP transport failed', error_type=timed_out) from e
            logger.error("Provider HTTP transport failed")
            raise HttpError(f"Provider HTTP transport failed ({type(e).__name__})", error_type=timed_out) from None
        except asyncio.TimeoutError as e:
            if max_response_bytes is not None:
                raise HttpError('Controlled HTTP request timed out', error_type='timeout') from e
            # aiohttp raises a bare asyncio.TimeoutError (not a ClientError) when
            # the total timeout elapses; normalize it so callers only see HttpError.
            logger.error("Provider request timed out")
            raise HttpError(f"Request timed out after {timeout.total}s", error_type='timeout') from e

    async def post_json(self, url: str, **kwargs) -> Any:
        """
        Sends a POST request with a JSON payload and returns the parsed JSON response.

        :param url: The endpoint URL.
        :param kwargs: Additional arguments for the `request` method.
        :return: The parsed JSON response.
        :raises: HttpError, json.JSONDecodeError
        """
        response = await self.request("POST", url, **kwargs)
        try:
            return json.loads(response.decode('utf-8'))
        except json.JSONDecodeError as e:
            if kwargs.get('max_response_bytes') is None:
                logger.error("Provider returned invalid JSON")
            raise

    async def post_raw_binary(self, url: str, **kwargs) -> bytes:
        """
        Sends a POST request and returns the raw binary response.

        :param url: The endpoint URL.
        :param kwargs: Additional arguments for the `request` method.
        :return: The raw binary response content.
        :raises: HttpError
        """
        return await self.request("POST", url, **kwargs)

    async def post_multipart(
        self,
        url: str,
        *,
        fields: dict[str, Any],
        file_field: str,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        headers: Optional[dict[str, str]] = None,
        response_format: ResponseDecodeFormat = 'json',
        timeout: int = 30,
        **kwargs,
    ) -> Any:
        """POST multipart/form-data with explicit file metadata and decoding.

        Let aiohttp generate the multipart boundary; callers must not provide a
        manual ``Content-Type: multipart/form-data`` header.
        """
        form = aiohttp.FormData()
        for name, value in fields.items():
            if value is not None:
                form.add_field(name, str(value))
        form.add_field(
            file_field,
            file_bytes,
            filename=filename,
            content_type=content_type,
        )
        kwargs.pop('json', None)
        kwargs.pop('data', None)
        content = await self.request(
            "POST",
            url,
            data=form,
            headers=_headers_without_multipart_content_type(headers),
            timeout=timeout,
            **kwargs,
        )
        return _decode_response(content, response_format)

    async def stream_request(
        self,
        method: str,
        url: str,
        **kwargs
    ) -> AsyncGenerator[bytes, None]:
        """
        Makes a streaming HTTP request.

        :param method: The HTTP method (e.g., 'POST', 'GET', etc.).
        :param url: The endpoint URL.
        :param kwargs: Additional arguments for aiohttp's request.
        :yield: Chunks of data as bytes.
        :raises: HttpError
        """
        self._ensure_session()

        read_timeout = kwargs.pop('timeout', 30)
        timeout = aiohttp.ClientTimeout(total=None, sock_read=read_timeout)
        try:
            async with self.session.request(
                method,
                url,
                timeout=timeout,
                **kwargs
            ) as response:
                if response.status != 200:
                    content = await response.read()
                    error_msg = f"HTTP {response.status}"
                    logger.error("Provider stream failed status=%s", response.status)
                    raise HttpError(error_msg, response.status, content)

                buffer = b''
                async for chunk in response.content:
                    buffer += chunk
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        if line:
                            yield line
                if buffer.strip():
                    yield buffer
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.error("Provider streaming transport failed")
            raise HttpError(f"Provider streaming transport failed ({type(e).__name__})",
                            error_type='timeout' if isinstance(e, asyncio.TimeoutError) else None) from None

    async def post_stream(self, url: str, **kwargs) -> AsyncGenerator[bytes, None]:
        """
        Sends a POST request and returns a streaming response.

        :param url: The endpoint URL.
        :param kwargs: Additional arguments for the request method.
        :yield: Chunks of data as bytes.
        :raises: HttpError
        """
        async for chunk in self.stream_request("POST", url, **kwargs):
            yield chunk


class HttpClient:
    """
    A reusable HTTP client for making synchronous requests using the requests library.
    """

    def __init__(self):
        self.session = None

    def __enter__(self):
        self.session = requests.Session()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            self.session.close()
            self.session = None

    def _ensure_session(self):
        """Ensures the session is initialized."""
        if not self.session:
            raise RuntimeError("Session not initialized. Use 'with' block.")

    def request(
        self,
        method: str,
        url: str,
        **kwargs,
    ) -> bytes:
        """
        Makes an HTTP request.

        :param method: The HTTP method (e.g., 'POST', 'GET', etc.).
        :param url: The endpoint URL.
        :param kwargs: Additional arguments for requests.
        :return: The response content as bytes.
        :raises: HttpError, requests.exceptions.RequestException
        """
        self._ensure_session()
        kwargs.setdefault('timeout', 30)
        try:
            response = self.session.request(method, url, **kwargs)
            if response.status_code != 200:
                error_msg = f"HTTP {response.status_code}"
                logger.error("Provider request failed status=%s", response.status_code)
                raise HttpError(error_msg, response.status_code, response.content)
            return response.content
        except RequestException as e:
            # Retain only the status and recognized error code.
            if hasattr(e, 'response') and hasattr(e.response, 'content'):
                error_message = "Provider HTTP request failed"
                logger.error("Provider HTTP request failed")
                raise HttpError(error_message,
                                getattr(e.response, 'status_code', None),
                                getattr(e.response, 'content', None)) from None
            logger.error("Provider HTTP transport failed")
            # A connect or read timeout is PROVIDER_TIMEOUT, not PROVIDER_UNAVAILABLE.
            raise HttpError(f"Provider HTTP transport failed ({type(e).__name__})",
                            error_type=_requests_timed_out(e)) from None

    def post_json(self, url: str, **kwargs) -> Any:
        """
        Sends a POST request with a JSON payload and returns the parsed JSON response.

        :param url: The endpoint URL.
        :param kwargs: Additional arguments for the `request` method.
        :return: The parsed JSON response.
        :raises: HttpError, json.JSONDecodeError
        """
        response = self.request("POST", url, **kwargs)
        try:
            return json.loads(response.decode('utf-8'))
        except json.JSONDecodeError as e:
            logger.error("Provider returned invalid JSON")
            raise

    def post_raw_binary(self, url: str, **kwargs) -> bytes:
        """
        Sends a POST request and returns the raw binary response.

        :param url: The endpoint URL.
        :param kwargs: Additional arguments for the `request` method.
        :return: The raw binary response content.
        :raises: HttpError
        """
        return self.request("POST", url, **kwargs)

    def post_multipart(
        self,
        url: str,
        *,
        fields: dict[str, Any],
        file_field: str,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        headers: Optional[dict[str, str]] = None,
        response_format: ResponseDecodeFormat = 'json',
        timeout: int = 30,
        **kwargs,
    ) -> Any:
        """POST multipart/form-data with explicit file metadata and decoding.

        ``requests`` receives non-file fields through ``data`` and the file part
        through ``files``. Do not set a manual multipart Content-Type header;
        requests creates the boundary when ``files`` is present.
        """
        kwargs.pop('json', None)
        kwargs.pop('data', None)
        content = self.request(
            "POST",
            url,
            data={k: str(v) for k, v in fields.items() if v is not None},
            files={file_field: (filename, file_bytes, content_type)},
            headers=_headers_without_multipart_content_type(headers),
            timeout=timeout,
            **kwargs,
        )
        return _decode_response(content, response_format)

    def stream_request(
        self,
        method: str,
        url: str,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Makes a streaming HTTP request.

        :param method: The HTTP method (e.g., 'POST', 'GET', etc.).
        :param url: The endpoint URL.
        :param kwargs: Additional arguments for requests.
        :yield: Lines of text from the response.
        :raises: HttpError
        """
        self._ensure_session()

        # Set stream=True for streaming response
        kwargs['stream'] = True
        if (d := kwargs.get('data')) and isinstance(d, dict):
            kwargs['data'] = json.dumps(d)
        try:
            with self.session.request(method, url, **kwargs) as response:
                if response.status_code != 200:
                    error_msg = f"HTTP {response.status_code}"
                    logger.error("Provider stream failed status=%s", response.status_code)
                    raise HttpError(error_msg, response.status_code, response.content)

                for line in response.iter_lines(decode_unicode=False):
                    if line:
                        yield line.decode('utf-8')
        except RequestException as e:
            # Retain only the status and recognized error code.
            if hasattr(e, 'response') and hasattr(e.response, 'content'):
                error_message = "Provider HTTP request failed"
                logger.error("Provider HTTP stream failed")
                raise HttpError(error_message,
                                getattr(e.response, 'status_code', None),
                                getattr(e.response, 'content', None)) from None
            logger.error("Provider streaming transport failed")
            raise HttpError(f"Provider streaming transport failed ({type(e).__name__})",
                            error_type=_requests_timed_out(e)) from None

    def stream_request_bytes(
        self,
        method: str,
        url: str,
        chunk_size: int = 8192,
        **kwargs
    ) -> Generator[bytes, None, None]:
        """
        Makes a streaming HTTP request yielding raw binary chunks.

        Unlike stream_request (which yields decoded text lines), this yields
        raw bytes — needed for binary protocols like AWS EventStream.

        :param method: The HTTP method (e.g., 'POST', 'GET', etc.).
        :param url: The endpoint URL.
        :param chunk_size: Size of each chunk in bytes (default 8192).
        :param kwargs: Additional arguments for requests.
        :yield: Raw bytes chunks from the response.
        :raises: HttpError
        """
        self._ensure_session()

        kwargs['stream'] = True
        if (d := kwargs.get('data')) and isinstance(d, dict):
            kwargs['data'] = json.dumps(d)
        try:
            with self.session.request(method, url, **kwargs) as response:
                if response.status_code != 200:
                    error_msg = f"HTTP {response.status_code}"
                    logger.error("Provider stream failed status=%s", response.status_code)
                    raise HttpError(error_msg, response.status_code, response.content)

                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        yield chunk
        except RequestException as e:
            if hasattr(e, 'response') and hasattr(e.response, 'content'):
                error_message = "Provider HTTP request failed"
                logger.error("Provider HTTP stream failed")
                raise HttpError(error_message,
                                getattr(e.response, 'status_code', None),
                                getattr(e.response, 'content', None)) from None
            logger.error("Provider streaming transport failed")
            raise HttpError(f"Provider streaming transport failed ({type(e).__name__})",
                            error_type=_requests_timed_out(e)) from None
