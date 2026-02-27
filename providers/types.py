from __future__ import annotations

from ast import List, arguments
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass(slots=True)
class ToolCallRequest:
    """
    Request to call a tool.
    """

    id: str
    name: str
    arguments: Dict[str, Any]

@dataclass(slots=True)
class LLMUsage:
    """
    Token usage statistics.
    """
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

@dataclass(slots=True)
class LLMResponse:
    """
    Normalized response from any provider.
    """
    content: Optional[str]
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: Optional[LLMUsage] = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0