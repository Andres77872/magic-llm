import abc
import asyncio
import functools
import inspect
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterator, AsyncIterator, Callable, Awaitable, Optional, Union, List, Any, Dict, Tuple, TYPE_CHECKING, TypeVar

from magic_llm.engine.attempt_control import (
    ProviderAttemptControl, ProviderStreamInterrupted, controlled_generate, controlled_stream, has_semantic_output,
    reject_sync_control, is_permanent_provider_error, prepare_provider_attempt, skips_retries,
)
from magic_llm.engine._usage_factory import attach_attempt_metadata, usage_attempt_dict, usage_has_tokens
from magic_llm.exception.ChatException import ChatException, ProviderGenerationError, RequestValidationError
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.model.ModelAudio import AudioSpeechRequest, AudioTranscriptionsRequest
from magic_llm.util.http import HttpError
from magic_llm.util.provider_errors import failure_message, provider_error_detail

if TYPE_CHECKING:
    from magic_llm.model.discovery import NormalizedDiscoveredModel
from magic_llm.model.ModelChatStream import ChatCompletionModel, UsageModel, ChatMetaModel

logger = logging.getLogger(__name__)
T = TypeVar('T')


@dataclass
class RetryConfig:
    attempts: int
    delay: float = 1.0


@dataclass
class Metrics:
    start_time: float = 0.0
    ttfb: float = 0.0
    generation_time: float = 0.0

    def calculate_ttf(self) -> float:
        return time.time() - self.start_time - self.ttfb


def is_running_in_jupyter():
    try:
        from IPython import get_ipython
        if get_ipython():
            return True
        else:
            return False
    except ImportError:
        return False


class BaseChat(abc.ABC):
    def __init__(
        self,
        model: str | None = None,
        headers: Optional[dict] = None,
        callback: Optional[Callable] = None,
        fallback: Optional[Callable] = None,
        retries: int = 3,
        executor: Optional[ThreadPoolExecutor] = None,
        **kwargs
    ):
        self.model = model
        self.headers = headers or {}
        self.callback = callback
        self.fallback = fallback
        self.retry_config = RetryConfig(retries)
        self.executor = executor or ThreadPoolExecutor()
        self.kwargs = kwargs

    @staticmethod
    def _create_chat_meta_model(ttfb: float, ttf: float, usage: Optional[UsageModel]) -> ChatMetaModel:
        """Create a ChatMetaModel with calculated metrics."""
        try:
            tps = usage.completion_tokens / ttf if usage and ttf > 0 else 0
            return ChatMetaModel(TTFB=ttfb, TTF=ttf, TPS=tps)
        except Exception as e:
            logger.error(f"Error creating chat meta model: {e}")
            return ChatMetaModel(TTFB=ttfb, TTF=ttf, TPS=0)

    async def _execute_callback(
        self,
        chat: ModelChat,
        response_content: str,
        usage: Optional[UsageModel],
        model: str,
        meta: Optional[ChatMetaModel]
    ) -> None:
        """Execute callback with proper async/sync handling."""
        if not self.callback:
            return

        protected_request = chat.complete_context_required
        try:
            chat = chat.observer_projection()
            if inspect.iscoroutinefunction(self.callback):
                await self.callback(chat, response_content, usage, model, meta)
            else:
                await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.callback,
                    chat,
                    response_content,
                    usage,
                    model,
                    meta
                )
        except Exception as e:
            if protected_request:
                logger.error("Callback execution failed in protected request")
            else:
                logger.error(f"Callback execution failed: {e}")

    def _execute_callback_sync(
        self,
        chat: ModelChat,
        response_content: str,
        usage: Optional[UsageModel],
        model: str,
        meta: Optional[ChatMetaModel]
    ) -> None:
        """Execute callback from synchronous context without asyncio.run().

        Uses a dedicated thread with its own event loop to avoid
        'event loop already running' errors in async environments.
        """
        if not self.callback:
            return

        protected_request = chat.complete_context_required
        try:
            chat = chat.observer_projection()
            if inspect.iscoroutinefunction(self.callback):
                result = []
                exception = []

                def _run_in_thread():
                    try:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        loop.run_until_complete(
                            self.callback(chat, response_content, usage, model, meta)
                        )
                    except Exception as e:
                        exception.append(e)
                    finally:
                        loop.close()

                t = threading.Thread(target=_run_in_thread, daemon=True)
                t.start()
                t.join()
                if exception:
                    raise exception[0]
            else:
                self.executor.submit(
                    self.callback,
                    chat,
                    response_content,
                    usage,
                    model,
                    meta
                ).result()
        except Exception as e:
            if protected_request:
                logger.error("Callback execution failed in protected request")
            else:
                logger.error(f"Callback execution failed: {e}")

    def _update_metrics(self, item: ChatCompletionModel, metrics: Metrics, usage: Optional[UsageModel]) -> None:
        """Update metrics for a chat completion item."""
        try:
            generation_time = time.time() - metrics.generation_time
            item.usage.ttft = metrics.ttfb
            item.usage.ttf = metrics.calculate_ttf()
            if generation_time > 0 and usage:
                item.usage.tps = usage.completion_tokens / generation_time
        except Exception as e:
            logger.error(f"Error updating metrics: {e}")

    def _handle_fallback(self, is_async: bool = False) -> Optional[Callable]:
        """Configure and return appropriate fallback handler."""
        if not self.fallback:
            return None

        if self.callback:
            self.fallback.llm.callback = self.callback

        return (
            self.fallback.llm.async_stream_generate if is_async
            else self.fallback.llm.stream_generate
        )

    def _engine_label(self) -> str:
        """Return a human-readable engine/provider label for errors."""
        return getattr(self, 'engine', None) or self.__class__.__name__

    def _unsupported_media_operation(
        self,
        method: str,
        supported_alternative: Optional[str] = None,
    ) -> None:
        """Raise a clear, fail-fast error for unsupported media paths."""
        label = self._engine_label()
        alternative = (
            f" Supported alternative: {supported_alternative}."
            if supported_alternative else
            " Use a provider and method whose media support matrix marks this operation as supported."
        )
        raise ChatException(
            message=(
                f"Engine/provider '{label}' does not support media operation '{method}'."
                f"{alternative}"
            ),
            error_code='UNSUPPORTED_MEDIA_OPERATION',
        )

    @staticmethod
    def _is_retryable_media_error(error: Exception) -> bool:
        """Return True only for transient media failures safe to retry."""
        if isinstance(error, ChatException):
            return False
        if isinstance(error, (ValueError, TypeError, NotImplementedError)):
            return False
        if isinstance(error, HttpError):
            status = error.status_code
            if status in (408, 429):
                return True
            if status is not None:
                return 500 <= status <= 599
            # Transport errors from requests/aiohttp are wrapped as HttpError
            # without a status code by util.http.
            return True
        return False

    def _retry_sync_media(self, operation: Callable[[], T], *, method: str) -> T:
        """Retry a supported synchronous media operation on transient failures only."""
        attempts = max(1, self.retry_config.attempts)
        for attempt in range(attempts):
            try:
                return operation()
            except Exception as error:
                if not self._is_retryable_media_error(error) or attempt == attempts - 1:
                    raise
                logger.warning(
                    "Media operation %s attempt %d/%d failed transiently: %r",
                    method,
                    attempt + 1,
                    attempts,
                    error,
                )
                time.sleep(self.retry_config.delay)
        raise RuntimeError(f"Media operation {method} exhausted unexpectedly")

    async def _retry_async_media(self, operation: Callable[[], Awaitable[T]], *, method: str) -> T:
        """Retry a supported asynchronous media operation on transient failures only."""
        attempts = max(1, self.retry_config.attempts)
        for attempt in range(attempts):
            try:
                return await operation()
            except Exception as error:
                if not self._is_retryable_media_error(error) or attempt == attempts - 1:
                    raise
                logger.warning(
                    "Async media operation %s attempt %d/%d failed transiently: %r",
                    method,
                    attempt + 1,
                    attempts,
                    error,
                )
                await asyncio.sleep(self.retry_config.delay)
        raise RuntimeError(f"Async media operation {method} exhausted unexpectedly")

    @staticmethod
    def async_intercept_stream_generate(func: Callable[..., Awaitable[AsyncIterator[ChatCompletionModel]]]):
        @functools.wraps(func)
        async def wrapper(self, chat: ModelChat, *, provider_attempt_control: ProviderAttemptControl | None = None, **kwargs) -> AsyncIterator[ChatCompletionModel]:
            if provider_attempt_control is not None:
                source = controlled_stream(self, func, chat, kwargs, provider_attempt_control)
                try:
                    async for item in source:
                        yield item
                finally:
                    await source.aclose()
                return
            model = self.model or kwargs.get('model')
            usage = None
            response_content = ''
            metrics = Metrics()
            attempt_usages: list[dict[str, Any]] = []

            for attempt in range(self.retry_config.attempts):
                attempt_chat, options, _ = prepare_provider_attempt(self, chat, kwargs)
                # Whether the caller already holds part of this attempt's response.
                emitted = False
                try:
                    metrics.start_time = time.time()
                    first_token_received = False
                    current_item = None
                    current_attempt_usage = None

                    async for item in func(self, attempt_chat, **options):
                        current_item = item
                        if not first_token_received:
                            metrics.ttfb = time.time() - metrics.start_time
                            metrics.generation_time = time.time()
                            first_token_received = True

                        if usage_has_tokens(item.usage):
                            reported_usage = item.usage
                            reported_usage.attempt_index = reported_usage.attempt_index or attempt + 1
                            reported_usage.attempt_status = reported_usage.attempt_status or 'streaming'
                            current_attempt_usage = reported_usage
                            usage = reported_usage
                            reported_attempt = usage_attempt_dict(
                                reported_usage,
                                attempt_index=attempt + 1,
                                status='reported',
                            )
                            item.usage = attach_attempt_metadata(
                                reported_usage,
                                attempt_usages + [reported_attempt],
                            ) or reported_usage
                        if content := item.choices[0].delta.content:
                            response_content += content
                        emitted = emitted or has_semantic_output(item)
                        yield item

                    if first_token_received and current_item:
                        if usage_has_tokens(current_attempt_usage):
                            attempt_usages.append(
                                usage_attempt_dict(
                                    current_attempt_usage,
                                    attempt_index=attempt + 1,
                                    status='completed',
                                )
                            )
                            usage = attach_attempt_metadata(current_attempt_usage, attempt_usages)
                            current_item.usage = usage

                        self._update_metrics(current_item, metrics, usage)

                        meta = self._create_chat_meta_model(
                            metrics.ttfb,
                            metrics.calculate_ttf(),
                            usage
                        )
                        await self._execute_callback(attempt_chat, response_content, usage, model, meta)
                    break

                except Exception as e:
                    if is_permanent_provider_error(e):
                        raise
                    if usage_has_tokens(locals().get('current_attempt_usage')):
                        attempt_usages.append(
                            usage_attempt_dict(
                                current_attempt_usage,
                                attempt_index=attempt + 1,
                                status='failed',
                            )
                        )
                        usage = attach_attempt_metadata(current_attempt_usage, attempt_usages)
                    er = failure_message(e)
                    logger.error('Provider generation failed code=%s', provider_error_detail(e)['code'])
                    await self._execute_callback(attempt_chat,
                                                 response_content,
                                                 usage,
                                                 model,
                                                 ChatMetaModel(
                                                     TTFB=time.time() - metrics.start_time,
                                                     TTF=0,
                                                     TPS=0,
                                                     status='ERROR: ' + er))

                    if emitted:
                        # Output the caller already received cannot be taken back: a
                        # retry or a fallback would start a second response after it.
                        raise ProviderStreamInterrupted(er) from e
                    if attempt == self.retry_config.attempts - 1 or skips_retries(e):
                        fallback = self._handle_fallback(is_async=True)
                        if fallback:
                            async for i in fallback(chat, **kwargs):
                                if usage_has_tokens(i.usage):
                                    fallback_attempt = usage_attempt_dict(
                                        i.usage,
                                        attempt_index=attempt + 2,
                                        status='fallback',
                                    )
                                    i.usage = attach_attempt_metadata(i.usage, attempt_usages + [fallback_attempt])
                                yield i
                            return
                        # Raised, never yielded as a chunk: every finish_reason a
                        # stream carries is one of the standard set.
                        raise ProviderGenerationError(
                            f"Stream generation failed after {attempt + 1} attempts: {er}",
                            error_code='STREAM_GENERATION_ERROR', attempts=attempt + 1,
                            usage=usage,
                        ) from e
                    await asyncio.sleep(self.retry_config.delay)

        wrapper._provider_attempt_control_version = 1
        wrapper._provider_attempt_raw = func
        return wrapper

    @staticmethod
    def sync_intercept_stream_generate(func: Callable[..., Iterator[ChatCompletionModel]]):
        if is_running_in_jupyter():
            import nest_asyncio
            nest_asyncio.apply()

        @functools.wraps(func)
        def wrapper(self, chat: ModelChat, *, provider_attempt_control: ProviderAttemptControl | None = None, **kwargs) -> Iterator[ChatCompletionModel]:
            reject_sync_control(provider_attempt_control)
            model = self.model or kwargs.get('model')
            usage = None
            response_content = ''
            metrics = Metrics()
            attempt_usages: list[dict[str, Any]] = []

            for attempt in range(self.retry_config.attempts):
                # Whether the caller already holds part of this attempt's response.
                emitted = False
                try:
                    metrics.start_time = time.time()
                    first_token_received = False
                    current_item = None
                    current_attempt_usage = None

                    for item in func(self, chat, **kwargs):
                        current_item = item
                        if not first_token_received:
                            metrics.ttfb = time.time() - metrics.start_time
                            metrics.generation_time = time.time()
                            first_token_received = True

                        if usage_has_tokens(item.usage):
                            reported_usage = item.usage
                            reported_usage.attempt_index = reported_usage.attempt_index or attempt + 1
                            reported_usage.attempt_status = reported_usage.attempt_status or 'streaming'
                            current_attempt_usage = reported_usage
                            usage = reported_usage
                            reported_attempt = usage_attempt_dict(
                                reported_usage,
                                attempt_index=attempt + 1,
                                status='reported',
                            )
                            item.usage = attach_attempt_metadata(
                                reported_usage,
                                attempt_usages + [reported_attempt],
                            ) or reported_usage
                        if content := item.choices[0].delta.content:
                            response_content += content
                        emitted = emitted or has_semantic_output(item)
                        yield item

                    if first_token_received and current_item:
                        if usage_has_tokens(current_attempt_usage):
                            attempt_usages.append(
                                usage_attempt_dict(
                                    current_attempt_usage,
                                    attempt_index=attempt + 1,
                                    status='completed',
                                )
                            )
                            usage = attach_attempt_metadata(current_attempt_usage, attempt_usages)
                            current_item.usage = usage

                        self._update_metrics(current_item, metrics, usage)

                        meta = self._create_chat_meta_model(
                            metrics.ttfb,
                            metrics.calculate_ttf(),
                            usage
                        )
                        self._execute_callback_sync(chat, response_content, usage, model, meta)
                    break

                except Exception as e:
                    if is_permanent_provider_error(e):
                        raise
                    if usage_has_tokens(locals().get('current_attempt_usage')):
                        attempt_usages.append(
                            usage_attempt_dict(
                                current_attempt_usage,
                                attempt_index=attempt + 1,
                                status='failed',
                            )
                        )
                        usage = attach_attempt_metadata(current_attempt_usage, attempt_usages)
                    er = failure_message(e)
                    logger.error('Provider generation failed code=%s', provider_error_detail(e)['code'])
                    self._execute_callback_sync(chat,
                                                response_content,
                                                usage,
                                                model,
                                                ChatMetaModel(
                                                    TTFB=time.time() - metrics.start_time,
                                                    TTF=0,
                                                    TPS=0,
                                                    status='ERROR: ' + er))

                    if emitted:
                        # Output the caller already received cannot be taken back: a
                        # retry or a fallback would start a second response after it.
                        raise ProviderStreamInterrupted(er) from e
                    if attempt == self.retry_config.attempts - 1 or skips_retries(e):
                        fallback = self._handle_fallback(is_async=False)
                        if fallback:
                            for i in fallback(chat, **kwargs):
                                if usage_has_tokens(i.usage):
                                    fallback_attempt = usage_attempt_dict(
                                        i.usage,
                                        attempt_index=attempt + 2,
                                        status='fallback',
                                    )
                                    i.usage = attach_attempt_metadata(i.usage, attempt_usages + [fallback_attempt])
                                yield i
                            return
                        else:
                            raise ProviderGenerationError(
                                f"Stream generation failed after {attempt + 1} attempts: {er}",
                                error_code='STREAM_GENERATION_ERROR', attempts=attempt + 1,
                                usage=usage,
                            ) from e
                    else:
                        time.sleep(self.retry_config.delay)

        return wrapper

    @staticmethod
    def async_intercept_generate(func: Callable[..., Awaitable[ModelChatResponse]]):
        @functools.wraps(func)
        async def wrapper(self, chat: ModelChat, *, provider_attempt_control: ProviderAttemptControl | None = None, **kwargs) -> ModelChatResponse | None | Any:
            if provider_attempt_control is not None:
                return await controlled_generate(self, func, chat, kwargs, provider_attempt_control)
            model = self.model or kwargs.get('model')
            for attempt in range(self.retry_config.attempts):
                attempt_chat, options, _ = prepare_provider_attempt(self, chat, kwargs)
                start_time = time.time()
                usage = None
                try:
                    response = await func(self, attempt_chat, **options)
                    ttf = time.time() - start_time

                    usage = response.usage
                    meta = self._create_chat_meta_model(0, ttf, usage)
                    usage.tps = meta.TPS
                    usage.ttf = meta.TTF
                    usage.ttft = meta.TTFB

                    await self._execute_callback(attempt_chat, response.content, usage, model, meta)
                    return response

                except Exception as e:
                    if is_permanent_provider_error(e):
                        raise
                    er = failure_message(e)
                    logger.error('Provider generation failed code=%s', provider_error_detail(e)['code'])
                    await self._execute_callback(attempt_chat,
                                                  None,
                                                 usage,
                                                 model,
                                                 ChatMetaModel(
                                                     TTFB=time.time() - start_time,
                                                     TTF=0,
                                                     TPS=0,
                                                     status='ERROR: ' + er))
                    if attempt == self.retry_config.attempts - 1 or skips_retries(e):
                        if self.fallback:
                            return await self.fallback.llm.async_generate(chat, **kwargs)
                        else:
                            raise ProviderGenerationError(
                                f"Generation failed after {attempt + 1} attempts: {er}",
                                error_code='GENERATION_ERROR', attempts=attempt + 1,
                            ) from e
                    await asyncio.sleep(self.retry_config.delay)
            return None

        wrapper._provider_attempt_control_version = 1
        wrapper._provider_attempt_raw = func
        return wrapper

    @staticmethod
    def sync_intercept_generate(func: Callable[..., ModelChatResponse]):
        if is_running_in_jupyter():
            import nest_asyncio
            nest_asyncio.apply()

        @functools.wraps(func)
        def wrapper(self, chat: ModelChat, *, provider_attempt_control: ProviderAttemptControl | None = None, **kwargs) -> ModelChatResponse | None | Any:
            reject_sync_control(provider_attempt_control)
            model = self.model or kwargs.get('model')
            for attempt in range(self.retry_config.attempts):
                usage = None
                start_time = time.time()
                try:
                    response = func(self, chat, **kwargs)
                    ttf = time.time() - start_time

                    usage = response.usage
                    meta = self._create_chat_meta_model(0, ttf, usage)
                    usage.tps = meta.TPS
                    usage.ttf = meta.TTF
                    usage.ttft = meta.TTFB
                    self._execute_callback_sync(chat, response.content, usage, model, meta)
                    return response

                except Exception as e:
                    if is_permanent_provider_error(e):
                        raise
                    er = failure_message(e)
                    logger.error('Provider generation failed code=%s', provider_error_detail(e)['code'])
                    self._execute_callback_sync(chat,
                                                None,
                                                usage,
                                                model,
                                                ChatMetaModel(
                                                    TTFB=time.time() - start_time,
                                                    TTF=0,
                                                    TPS=0,
                                                    status='ERROR: ' + er))

                    if attempt == self.retry_config.attempts - 1 or skips_retries(e):
                        if self.fallback:
                            return self.fallback.llm.generate(chat, **kwargs)
                        else:
                            raise ProviderGenerationError(
                                f"Generation failed after {attempt + 1} attempts: {er}",
                                error_code='GENERATION_ERROR', attempts=attempt + 1,
                            ) from e
                    time.sleep(self.retry_config.delay)
            return None

        return wrapper

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)

    # ═══════════════════════════════════════════════════════════════════
    # VALIDATION METHODS (Provider-agnostic)
    # ═══════════════════════════════════════════════════════════════════

    def validate_input(self, chat: ModelChat) -> ModelChat:
        """
        Validate input chat before transformation.
        Override in subclass for provider-specific validation.

        Raises:
            ChatException: If validation fails
        """
        if not chat.messages:
            raise ChatException(
                message="Chat must have at least one message",
                error_code="EMPTY_CHAT"
            )
        return chat

    def validate_output(self, response: ModelChatResponse) -> ModelChatResponse:
        """
        Validate output response after transformation.
        Ensures response conforms to expected schema.

        Raises:
            ChatException: If validation fails
        """
        if not response.choices:
            raise ChatException(
                message="Response must have at least one choice",
                error_code="EMPTY_RESPONSE"
            )
        return response

    def validate_stream_chunk(self, chunk: ChatCompletionModel) -> ChatCompletionModel:
        """
        Validate streaming chunk after transformation.
        """
        if not chunk.choices:
            raise ChatException(
                message="Stream chunk must have at least one choice",
                error_code="EMPTY_CHUNK"
            )
        return chunk

    # ═══════════════════════════════════════════════════════════════════
    # ABSTRACT TRANSFORMATION METHODS (Provider-specific)
    # ═══════════════════════════════════════════════════════════════════

    def transform_request(
        self,
        chat: ModelChat,
        **kwargs
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        Transform ModelChat to provider request format.

        Args:
            chat: The input chat model
            **kwargs: Additional parameters (stream, tools, etc.)

        Returns:
            Tuple of (request_body_bytes, headers_dict)

        Note: This method should be implemented by each engine.
        Default implementation raises NotImplementedError.
        """
        raise NotImplementedError("Subclasses must implement transform_request")

    def transform_response(self, raw: Dict[str, Any]) -> ModelChatResponse:
        """
        Transform provider response to ModelChatResponse.

        Args:
            raw: Raw response from provider API

        Returns:
            Normalized ModelChatResponse

        Note: This method should be implemented by each engine.
        Default implementation raises NotImplementedError.
        """
        raise NotImplementedError("Subclasses must implement transform_response")

    def transform_stream_chunk(
        self,
        raw: Any,
        context: Optional[Dict] = None
    ) -> Optional[ChatCompletionModel]:
        """
        Transform streaming chunk to ChatCompletionModel.

        Args:
            raw: Raw chunk from provider stream
            context: Optional context dict for stateful transformations

        Returns:
            Normalized ChatCompletionModel or None if chunk should be skipped

        Note: This method should be implemented by each engine.
        Default implementation raises NotImplementedError.
        """
        raise NotImplementedError("Subclasses must implement transform_stream_chunk")

    # ═══════════════════════════════════════════════════════════════════
    # ABSTRACT GENERATION METHODS
    # ═══════════════════════════════════════════════════════════════════

    @abc.abstractmethod
    def generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        """Generate a chat response synchronously."""
        pass

    @abc.abstractmethod
    async def async_generate(self, chat: ModelChat, **kwargs) -> ModelChatResponse:
        """Generate a chat response asynchronously."""
        pass

    @abc.abstractmethod
    def stream_generate(self, chat: ModelChat, **kwargs) -> Iterator[ChatCompletionModel]:
        """Stream generate a chat response synchronously."""
        pass

    @abc.abstractmethod
    async def async_stream_generate(self, chat: ModelChat, **kwargs) -> AsyncIterator[ChatCompletionModel]:
        """Stream generate a chat response asynchronously."""
        pass

    # ═══════════════════════════════════════════════════════════════════
    # OPTIONAL METHODS (Not all providers support these)
    # ═══════════════════════════════════════════════════════════════════

    def embedding(self, text: Union[List[str], str], **kwargs) -> Any:
        """Generate embeddings for the given text."""
        pass

    async def async_embedding(self, text: Union[List[str], str], **kwargs) -> Any:
        """Generate embeddings for the given text asynchronously."""
        pass

    async def async_audio_speech(self, speech_request: AudioSpeechRequest, **kwargs) -> Any:
        """Generate audio speech asynchronously."""
        self._unsupported_media_operation(
            'async_audio_speech',
            'use audio_speech only if this engine supports sync TTS, or choose an async TTS-capable provider',
        )

    def audio_speech(self, speech_request: AudioSpeechRequest, **kwargs) -> Any:
        """Generate audio speech synchronously."""
        self._unsupported_media_operation(
            'audio_speech',
            'use async_audio_speech only if this engine supports async TTS, or choose a sync TTS-capable provider',
        )

    async def async_audio_transcriptions(self, speech_request: AudioTranscriptionsRequest, **kwargs) -> Any:
        """Generate audio transcriptions asynchronously."""
        self._unsupported_media_operation(
            'async_audio_transcriptions',
            'use sync_audio_transcriptions only if this engine supports sync STT, or choose an async STT-capable provider',
        )

    def sync_audio_transcriptions(self, speech_request: AudioTranscriptionsRequest, **kwargs) -> Any:
        """Generate audio transcriptions synchronously."""
        self._unsupported_media_operation(
            'sync_audio_transcriptions',
            'use async_audio_transcriptions only if this engine supports async STT, or choose a sync STT-capable provider',
        )

    # ═══════════════════════════════════════════════════════════════════
    # DISCOVERY METHODS (Optional — per spec.md Section "Optional Discovery Interface")
    # ═══════════════════════════════════════════════════════════════════

    def list_models(self) -> List["NormalizedDiscoveredModel"]:
        """Discover available models from the provider's listing API.

        Compatible providers are resolved from their actual chat origin.

        Returns:
            List of NormalizedDiscoveredModel objects

        Raises:
            NotImplementedError: Engine has no registered discovery adapter.
            DiscoveryError: Provider API unreachable or returned an error.
            DiscoveryAuthError: Invalid credentials.
            DiscoveryRateLimitError: Rate limited.
        """
        return self._discovery_adapter().discover()

    async def async_list_models(self) -> List["NormalizedDiscoveredModel"]:
        """Async variant of :meth:`list_models`.

        Delegates to the async discovery adapter path.

        Returns:
            List of NormalizedDiscoveredModel objects

        Raises:
            NotImplementedError: Engine has no registered discovery adapter.
            DiscoveryError: Provider API unreachable or returned an error.
            DiscoveryAuthError: Invalid credentials.
            DiscoveryRateLimitError: Rate limited.
        """
        return await self._discovery_adapter().async_discover()

    def _discovery_adapter(self):
        from urllib.parse import urlsplit
        from magic_llm.base import MagicLlmBase
        from magic_llm.engine.discovery import resolve_discovery_engine
        from magic_llm.engine.discovery.base_discovery import BaseDiscoveryAdapter

        creds = BaseDiscoveryAdapter.resolve_credentials(self)
        engine, base_url = self.engine, None
        if engine == 'openai':
            base_url = getattr(getattr(self, 'base', None), 'base_url', None) or creds['base_url']
            engine = resolve_discovery_engine(engine, base_url)
        adapter = MagicLlmBase._resolve_discovery_adapter(engine=engine, api_key=creds['api_key'])
        if base_url:
            # A dedicated provider may list at a different path (e.g. DeepInfra).
            # Use its default only on the same origin. Never send a proxy's key
            # to the canonical host, including for unrecognized/custom endpoints.
            configured = urlsplit(base_url)
            default = urlsplit(adapter.base_url)
            if engine == 'openai' or (configured.scheme, configured.netloc) != (default.scheme, default.netloc):
                adapter.base_url = base_url
        return adapter
