from __future__ import annotations

from abc import ABC, abstractmethod
from optparse import Option
from typing import Dict, Any, Optional, List

from providers.types import LLMResponse


class LLMProvider(ABC):
    """
    Abstract LLM provider interface.
    """

    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """
        Send chat request to provider.
        """
        raise NotImplementedError