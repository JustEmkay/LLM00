from __future__ import annotations


import json
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from providers.base import LLMProvider
from providers.types import LLMResponse, ToolCallRequest, LLMUsage

class OpenRouterProvider(LLMProvider):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        site_url: Optional[str] = None,
        site_name: Optional[str] = None
        ) -> None:

            headers = {}
            if site_url:
                headers["HTTP-Referer"] = site_url
            if site_name:
                headers["X-Title"] = site_name

            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers=headers if headers else None,
            )
            
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = "openai/gpt-4o-mini", # OpenRouter requires the provider/model prefix
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:

        # The parameter structure is identical to OpenAI's
        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        
        if tools:
            kwargs["tools"] = tools

        response: ChatCompletion = await self._client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        content = choice.message.content

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCallRequest(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )

        usage = None
        if response.usage:
            usage = LLMUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
        )