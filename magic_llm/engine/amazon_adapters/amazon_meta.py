import json
import time

from magic_llm.engine._usage_factory import build_usage_model
from magic_llm.engine.amazon_adapters.base_provider import AmazonBaseProvider
from magic_llm.model import ModelChat, ModelChatResponse
from magic_llm.model.ModelChatStream import ChatCompletionModel
from magic_llm.util.response_mapping import (
    AMAZON_FINISH_REASON_MAP,
    finish_reason_pair,
    build_response,
    build_stream_chunk,
)


class ProviderAmazonMeta(AmazonBaseProvider):
    """
    Provider for Meta Llama models via Amazon Bedrock.
    """

    def transform_request(self, chat: ModelChat, **kwargs) -> str:
        """
        Transform ModelChat to Meta Llama request format.

        Args:
            chat: The chat model containing messages
            **kwargs: Additional parameters for the request

        Returns:
            A JSON string containing the request body

        Raises:
            ChatException: If request contains images

        Note: Meta Llama models do not support image inputs.
        """
        self._validate_vision_support(chat)
        body = json.dumps({
            "prompt": chat.generic_chat(format='llama2', messages=chat.get_messages()),
            "max_gen_len": kwargs.get('max_gen_len', 1024),
            "temperature": kwargs.get('temperature', 0.2),
            "top_p": kwargs.get('top_p', 1),
        })

        return body

    def transform_response(self, response: dict) -> ModelChatResponse:
        """
        Transform Meta Llama response to ModelChatResponse.

        Args:
            response: The response from the model

        Returns:
            A ModelChatResponse object
        """
        # Create usage model
        usage = build_usage_model(
            prompt_tokens=response['prompt_token_count'],
            completion_tokens=response['generation_token_count'],
            # Llama reports no total: build_usage_model derives it and marks it.
            # Llama has no usage object: its two count fields, by their wire names.
            provider_usage={'prompt_token_count': response['prompt_token_count'],
                            'generation_token_count': response['generation_token_count']},
        )

        # Determine finish reason
        # ``stop`` or ``length``
        # (https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-meta.html).
        finish_reason, native_finish_reason = finish_reason_pair(
            response.get('stop_reason') or None, AMAZON_FINISH_REASON_MAP)

        # Build standardized response
        return build_response(
            id=f"llama_{int(time.time() * 1000)}",
            model='meta.llama',
            content=response['generation'],
            finish_reason=finish_reason,
            usage=usage,
            native_finish_reason=native_finish_reason,
        )

    def transform_stream_chunk(self, event: dict) -> ChatCompletionModel:
        """
        Transform streaming event from Meta Llama to ChatCompletionModel.

        Args:
            event: The event from the streaming response

        Returns:
            A ChatCompletionModel containing the formatted event
        """
        finish_reason, native_finish_reason = finish_reason_pair(
            event.get('stop_reason') or None, AMAZON_FINISH_REASON_MAP)

        return build_stream_chunk(
            id='1',
            model=self.model,
            content=event['generation'],
            finish_reason=finish_reason,
            native_finish_reason=native_finish_reason,
        )
