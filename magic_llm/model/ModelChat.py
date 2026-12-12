import base64
import logging
import json
import inspect
from copy import deepcopy
from typing import Any, Union

from magic_llm.exception.ChatException import ChatException, RequestValidationError
from magic_llm.model import ModelChatResponse
from magic_llm.util.tokenizer import from_openai

logger = logging.getLogger(__name__)


class ModelChat:
    TOKENS_PER_MESSAGE = 3
    TOKENS_PER_NAME = 1
    ASSISTANT_PRIME_TOKENS = 3  # <|start|>assistant<|message|>

    def __init__(self, system: str = None,
                 max_input_tokens: int = None,
                 extra_args=None,
                 max_messages: int = None) -> None:
        self.messages = [{"role": "system", "content": system}] if system else []
        self.max_input_tokens = max_input_tokens
        #: Most non-system messages a request carries (``get_messages``).
        self.max_messages = max_messages
        self.extra_args = extra_args
        self._require_complete_context = False
        self._provider_payload_guard = None
        self._observer_projection = None

    def require_complete_context(self) -> None:
        """Fail on context overflow instead of dropping any messages or tool pairs."""
        self._require_complete_context = True

    @property
    def complete_context_required(self) -> bool:
        return self._require_complete_context

    def set_provider_payload_guard(self, guard) -> None:
        """Set a mandatory validator for the actual mapped provider JSON payload."""
        if guard is not None and not callable(guard):
            raise TypeError('provider payload guard must be callable')
        self._provider_payload_guard = guard

    def validate_provider_payload(self, payload: dict) -> None:
        """Called by supported adapters after final mapping, before telemetry/I/O."""
        if self._provider_payload_guard is None:
            return
        try:
            result = self._provider_payload_guard(deepcopy(payload))
            if inspect.isawaitable(result):
                close = getattr(result, 'close', None)
                if close is not None:
                    close()
                raise TypeError('provider payload guard must be synchronous')
        except RequestValidationError:
            raise
        except Exception as exc:
            raise RequestValidationError(exc) from exc

    def set_observer_projection(self, projection) -> None:
        """Configure callback-only chat projection; canonical inference stays intact."""
        if projection is not None and not callable(projection):
            raise TypeError('observer projection must be callable')
        self._observer_projection = projection

    def observer_projection(self):
        """Return observer history, projecting a detached copy when configured."""
        if self._observer_projection is None:
            return self
        cloned = ModelChat(max_input_tokens=self.max_input_tokens, extra_args=deepcopy(self.extra_args),
                           max_messages=self.max_messages)
        cloned.messages = deepcopy(self.messages)
        result = self._observer_projection(cloned)
        if inspect.isawaitable(result):
            close = getattr(result, 'close', None)
            if close is not None:
                close()
            raise TypeError('observer projection must be synchronous')
        if not isinstance(result, ModelChat):
            raise TypeError('observer projection must return ModelChat')
        return result

    def set_system(self, system: str, index: int = 0):
        self.messages.insert(index, {"role": "system", "content": system})

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content
        })

    def add_user_message(self, content: str,
                         image: Union[str, bytes, list[Union[str, bytes]]] = None,
                         media_type: str = 'image/jpeg'):
        def process_image(i: Union[str, bytes], mt: str) -> dict:
            """Process a single image and return the appropriate format"""
            if isinstance(i, str):
                # Check if it's a URL
                if i.startswith(('http://', 'https://', 'data:')):
                    # Validate data URIs to ensure MIME type is present
                    if i.startswith('data:'):
                        # Expect "data:<mime>;base64,<payload>"
                        try:
                            header, _ = i.split(',', 1)
                        except ValueError:
                            raise ValueError("Invalid data URI. Expected 'data:<mime>;base64,<data>'")
                        if ';base64' not in header:
                            raise ValueError(
                                "Data URI for images must declare base64 encoding, e.g., data:image/png;base64,....")
                        mime = header[5:].split(';', 1)[0]
                        if not mime or '/' not in mime:
                            raise ValueError("Data URI must include a MIME type, e.g., data:image/png;base64,....")
                    return {
                        "type": "image_url",
                        "image_url": {
                            "url": i
                        }
                    }
                else:
                    # Assume it's already base64 encoded
                    # Require a valid media_type for raw base64
                    if not mt or not isinstance(mt, str) or '/' not in mt:
                        raise ValueError("Raw base64 image provided without a valid media_type. "
                                         "Pass media_type like 'image/png' or use a data URI 'data:image/png;base64,...'.")
                    return {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mt};base64,{i}"
                        }
                    }
            elif isinstance(i, bytes):
                # Convert bytes to base64
                if not mt or not isinstance(mt, str) or '/' not in mt:
                    raise ValueError("Bytes image requires a valid media_type (e.g., 'image/png').")
                base64_image = base64.b64encode(i).decode('utf-8')
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mt};base64,{base64_image}"
                    }
                }
            else:
                raise ValueError(f"Unsupported image type: {type(i)}")

        _content = None

        if content and image:
            # Start with text content
            _content = [{"type": "text", "text": content}]

            # Handle single image or list of images
            if isinstance(image, list):
                # Process each image in the list
                for img in image:
                    _content.append(process_image(img, media_type))
            else:
                # Process single image
                _content.append(process_image(image, media_type))

        elif content and not image:
            _content = content
        else:
            raise ValueError('Image cannot be alone')

        self.messages.append({
            "role": "user",
            "content": _content
        })

    def add_assistant_message(self, content: str, responses_output: list[dict] | None = None,
                              gemini_parts: list[dict] | None = None):
        self.messages.append({
            "role": "assistant",
            "content": content
        })

        if responses_output:
            self.messages[-1]['responses_output'] = responses_output
        if gemini_parts is not None:
            self.messages[-1]['gemini_parts'] = deepcopy(gemini_parts)

    def add_system_message(self, content: str):
        self.messages.append({
            "role": "system",
            "content": content
        })

    # Define format templates as class attributes for better maintainability
    FORMAT_TEMPLATES = {
        'generic': {
            'message_format': "{role}: {content}",
            'separator': "\n",
            'suffix': '\nassistant: ',
            'role_mapping': {}
        },
        'titan': {
            'message_format': "{role}: {content}",
            'separator': "\n",
            'suffix': '\nAssistant: ',
            'role_mapping': {'user': 'User'}
        },
        'claude': {
            'message_format': "{role}: {content}",
            'separator': "\n\n",
            'suffix': '\n\nAssistant: ',
            'role_mapping': {'user': 'Human', 'assistant': 'Assistant'}
        },
        'llama2': {
            'message_format': "{content}" if "{role}" == "assistant" else "[INST]{content}[/INST]",
            'separator': "\n",
            'suffix': '\n',
            'role_mapping': {},
            'special_format': True
        }
    }

    def generic_chat(self, format: str = 'generic', messages: list[dict] | None = None):
        """
        Format the chat messages according to the specified format.

        Args:
            format: The format to use ('generic', 'titan', 'claude', 'llama2')
            messages: The messages to format. By default, every stored
                message; pass ``get_messages()`` to format what a request
                sends (the history window applied, or its rejection raised).

        Returns:
            The formatted chat string

        Raises:
            ValueError: If an unsupported format is specified
        """
        messages = self.messages if messages is None else messages

        # Get the format template or raise an error for unsupported formats
        if format not in self.FORMAT_TEMPLATES:
            supported_formats = ", ".join(self.FORMAT_TEMPLATES.keys())
            raise ValueError(f"Unsupported format: {format}. Supported formats: {supported_formats}")

        template = self.FORMAT_TEMPLATES[format]

        # Handle special formats like llama2 that need custom processing
        if template.get('special_format'):
            if format == 'llama2':
                return "\n".join([
                    f"{message['content']}"
                    if message['role'] in {'assistant'} else
                    f"[INST]{message['content']}[/INST]"
                    for message in messages
                ]) + template['suffix']
            # Add other special formats here as needed

        # Standard format processing
        formatted_messages = []
        for message in messages:
            # Apply role mapping if defined
            role = message['role']
            for original, replacement in template['role_mapping'].items():
                role = role.replace(original, replacement)

            # Format the message
            formatted_message = template['message_format'].format(
                role=role,
                content=message['content']
            )
            formatted_messages.append(formatted_message)

        # Join messages with the separator and add the suffix
        return template['separator'].join(formatted_messages) + template['suffix']

    def __str__(self):
        # Every stored message: rendering a chat never applies the request
        # window, so it cannot fail when the chat does not fit a request.
        return "\n".join(f"{message.get('role')}: {message.get('content')}" for message in self.messages)

    def _estimate_image_tokens(self, image_url: str) -> int:
        """
        Estimate token count for an image based on base64 payload size.

        For data URIs: extracts base64 payload and estimates tokens.
        For HTTP URLs: uses a fixed low estimate (provider fetches separately).

        Base64 token estimation: ~4 characters per token (tiktoken approximation).
        """
        if image_url.startswith('data:'):
            try:
                _, payload = image_url.split(',', 1)
                return len(payload) // 4
            except ValueError:
                return 85
        return 85

    def _count_content_tokens(self, content) -> int:
        """
        Count tokens for message content, handling both string and multimodal (list) formats.

        Args:
            content: Either a string or a list of content parts (multimodal)

        Returns:
            Estimated token count
        """
        if isinstance(content, str):
            return len(from_openai(content))
        elif isinstance(content, list):
            tokens = 0
            for part in content:
                if isinstance(part, dict):
                    if part.get('type') == 'text':
                        tokens += len(from_openai(part.get('text', '')))
                    elif part.get('type') == 'image_url':
                        url = part.get('image_url', {}).get('url', '')
                        tokens += self._estimate_image_tokens(url)
                    else:
                        # Native tool-result blocks and opaque provider replay.
                        tokens += len(from_openai(json.dumps(part, default=str)))
                elif isinstance(part, str):
                    tokens += len(from_openai(part))
            return tokens
        return 0

    def num_tokens_from_messages(self, messages: list[dict] = None) -> int:
        """
        Calculate the total number of tokens in messages.

        Handles both string content and multimodal content (lists with text/image parts).
        Image tokens are estimated based on base64 payload size.

        Args:
            messages: Optional list of messages. If None, uses self.messages

        Returns:
            int: Total number of tokens
        """

        num_tokens = 0
        for message in self.messages if messages is None else messages:
            num_tokens += self.TOKENS_PER_MESSAGE
            for key, value in message.items():
                if key == 'content':
                    num_tokens += self._count_content_tokens(value)
                elif isinstance(value, str):
                    num_tokens += len(from_openai(value))
                elif value is not None:
                    num_tokens += len(from_openai(json.dumps(value, default=str)))
                if key == "name":
                    num_tokens += self.TOKENS_PER_NAME

        return num_tokens + self.ASSISTANT_PRIME_TOKENS

    @staticmethod
    def _starts_turn(message: dict) -> bool:
        """Whether *message* opens a turn: a user message that is not a tool result.

        Anthropic ``tool_result`` blocks and Gemini ``functionResponse`` parts
        travel in ``user`` messages, but they answer the assistant message
        before them and belong to its turn.
        """
        if message.get('role') != 'user':
            return False
        content = message.get('content')
        return not (isinstance(content, list) and any(
            isinstance(part, dict) and (part.get('type') == 'tool_result' or 'functionResponse' in part)
            for part in content))

    @staticmethod
    def _context_over_limit(message: str, error_code: str = "COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT"
                            ) -> RequestValidationError:
        return RequestValidationError(ChatException(message=message, error_code=error_code))

    def get_messages(self) -> list[dict]:
        """
        Get the messages to send, within ``max_input_tokens`` and
        ``max_messages`` when they are set.

        ``max_input_tokens`` bounds the estimated tokens of the whole request.
        ``max_messages`` bounds how many messages other than system messages
        it carries. Over either limit, whole older turns are left out, oldest
        first, and the turns that remain are contiguous. A turn is a user
        message and every message after it up to the next user message, so
        a tool call and its results always stay together. System messages
        and the current turn (the last user message and everything after
        it) are always sent: when they alone exceed a limit, the request is
        rejected with ``RequestValidationError`` whose ``error_code`` is
        ``COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT`` or
        ``COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT``. No message is ever
        shortened. With ``require_complete_context()`` nothing is left out:
        any overflow is rejected with the same codes.

        Returns:
            The messages to send, in their original order
        """
        if not self.messages:
            raise ChatException(
                message="No messages available to process",
                error_code='NO_MESSAGES'
            )

        if self.max_input_tokens is not None and self.max_input_tokens <= 0:
            raise ChatException(
                message="Invalid token limit specified",
                error_code='INVALID_TOKEN_LIMIT'
            )

        if self.max_messages is not None and self.max_messages <= 0:
            raise ChatException(
                message="Invalid message limit specified",
                error_code='INVALID_MESSAGE_LIMIT'
            )

        if self.max_input_tokens is None and self.max_messages is None:
            return self.messages

        messages = self.messages
        # Messages the message limit counts: every message but system ones.
        counted = [0 if message.get('role') == 'system' else 1 for message in messages]
        over_tokens = (self.max_input_tokens is not None
                       and self.num_tokens_from_messages() > self.max_input_tokens)
        over_count = self.max_messages is not None and sum(counted) > self.max_messages
        if not over_tokens and not over_count:
            return messages

        if self._require_complete_context:
            if over_tokens:
                raise self._context_over_limit("Complete request context exceeds token limit")
            raise self._context_over_limit("Complete request context exceeds message limit",
                                           "COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT")

        # Same count as num_tokens_from_messages, one message at a time.
        costs = ([self.num_tokens_from_messages([message]) - self.ASSISTANT_PRIME_TOKENS
                  for message in messages] if self.max_input_tokens is not None
                 else [0] * len(messages))
        starts = [index for index, message in enumerate(messages) if self._starts_turn(message)]
        current = starts[-1] if starts else 0

        keep = {index for index, message in enumerate(messages)
                if index >= current or message.get('role') == 'system'}
        used = sum(costs[index] for index in keep) + self.ASSISTANT_PRIME_TOKENS
        used_count = sum(counted[index] for index in keep)
        if self.max_input_tokens is not None and used > self.max_input_tokens:
            raise self._context_over_limit("System messages and the current turn exceed the token limit")
        if self.max_messages is not None and used_count > self.max_messages:
            raise self._context_over_limit("The current turn has more messages than the message limit",
                                           "COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT")

        # Older turns, newest first. Messages before the first user message
        # count as one turn. Stop at the first turn that does not fit, so the
        # window never skips a turn to keep an older one.
        edges = sorted({0, *(start for start in starts if start < current)}) + [current]
        for begin, end in reversed(list(zip(edges, edges[1:]))):
            turn = [index for index in range(begin, end) if index not in keep]
            cost = sum(costs[index] for index in turn)
            count = sum(counted[index] for index in turn)
            if ((self.max_input_tokens is not None and used + cost > self.max_input_tokens)
                    or (self.max_messages is not None and used_count + count > self.max_messages)):
                break
            keep.update(turn)
            used += cost
            used_count += count

        logger.info('Messages exceed the history window (max_input_tokens=%s, max_messages=%s); '
                    'older turns left out, sending %d of %d messages',
                    self.max_input_tokens, self.max_messages, len(keep), len(messages))
        return [messages[index] for index in sorted(keep)]

    def add_tool_result(
        self,
        tool_call_id: str,
        content: str,
        is_error: bool = False,
    ) -> None:
        """Append a tool result message to the conversation history.

        Args:
            tool_call_id: The provider-specific tool call identifier.
            content: The tool output content.
            is_error: Flag indicating whether this is an error result.
        """
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
            "is_error": is_error,
        })

    def add_tool_call_message(
        self,
        tool_calls: list[dict[str, Any]],
        content: str | None = None,
        responses_output: list[dict] | None = None,
        gemini_parts: list[dict] | None = None,
    ) -> None:
        """Append an assistant message with tool_calls to the conversation history.

        Args:
            tool_calls: The list of tool calls from the LLM response.
            content: Optional text content from the assistant response.
        """
        self.messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })

        if responses_output:
            self.messages[-1]['responses_output'] = responses_output
        if gemini_parts is not None:
            self.messages[-1]['gemini_parts'] = deepcopy(gemini_parts)

    def add_tool_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> None:
        """Append multiple messages to the conversation history.

        Used by adapters to inject provider-formatted tool results.

        Args:
            messages: A list of message dicts to append.
        """
        self.messages.extend(messages)

    def __add__(self, chat: 'ModelChatResponse') -> 'ModelChat':
        """
        Add a new chat message to the conversation.

        Args:
            chat: ModelChatResponse object containing the new message

        Returns:
            self: Updated ModelChat instance
        """
        self.messages.append({
            "role": chat.role,
            "content": chat.content
        })
        return self
