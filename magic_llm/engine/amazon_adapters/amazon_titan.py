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


class ProviderAmazonTitan(AmazonBaseProvider):
    """
    Provider for Amazon Bedrock Titan models.
    """

    def transform_request(self, chat: ModelChat, **kwargs) -> str:
        """
        Transform ModelChat to Titan request format.

        Args:
            chat: The chat model containing messages
            **kwargs: Additional parameters for the request

        Returns:
            A JSON string containing the request body

        Raises:
            ChatException: If request contains images

        Note: Titan models do not support image inputs.
        """
        self._validate_vision_support(chat)
        body = json.dumps({
            "inputText": chat.generic_chat(format='titan', messages=chat.get_messages()),
            "textGenerationConfig": {
                "maxTokenCount": kwargs.get('maxTokenCount', 4096),
                "temperature": kwargs.get('temperature', 0),
                "topP": kwargs.get('topP', 1),
                "stopSequences": kwargs.get('stopSequences', ['User:']),
            }
        })

        return body

    def transform_response(self, response: dict) -> ModelChatResponse:
        """
        Transform Titan response to ModelChatResponse.

        Args:
            response: The response from the model

        Returns:
            A ModelChatResponse object
        """
        # Create usage model
        usage = build_usage_model(
            prompt_tokens=response['inputTextTokenCount'],
            completion_tokens=response['results'][0]['tokenCount'],
            # Titan reports no total: build_usage_model derives it and marks it.
            # Titan has no usage object: its two count fields, by their wire names.
            provider_usage={'inputTextTokenCount': response['inputTextTokenCount'],
                            'tokenCount': response['results'][0]['tokenCount']},
        )

        # Map completion reason to finish reason
        completion_reason = response['results'][0].get('completionReason', 'FINISH')
        finish_reason, native_finish_reason = finish_reason_pair(completion_reason, AMAZON_FINISH_REASON_MAP)

        # Build standardized response
        return build_response(
            id=f"titan_{int(time.time() * 1000)}",
            model='amazon.titan',
            content=response['results'][0]['outputText'],
            finish_reason=finish_reason,
            usage=usage,
            native_finish_reason=native_finish_reason,
        )

    def transform_stream_chunk(self, event: dict) -> ChatCompletionModel:
        """
        Transform streaming event from Titan models to ChatCompletionModel.

        Args:
            event: The event from the streaming response

        Returns:
            A ChatCompletionModel containing the formatted event
        """
        finish_reason, native_finish_reason = finish_reason_pair(
            event.get('completionReason') or None, AMAZON_FINISH_REASON_MAP)

        return build_stream_chunk(
            id='1',
            model=self.model,
            content=event['outputText'],
            finish_reason=finish_reason,
            index=event.get('index', 0),
            native_finish_reason=native_finish_reason,
        )
