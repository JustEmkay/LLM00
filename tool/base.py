from __future__ import annotations

from abc import abstractmethod, ABC
from typing import Dict, Any


class ToolExecutionError(Exception):
    """Raised when tool Execution fails."""

class ToolValidationError(Exception):
    """Raised when tool parameters are invalid."""

class Tool(ABC):
    """Abstract base class for all tools"""

    name: str
    description: str
    Parameter: Dict[str, Any]

    @abstractmethod
    async def excute(self, **kwargs: Any) -> Any:
        """
        Execute the tool with validated parameters.
        Must return string output.
        """
        raise NotImplementedError

    def validate_parms(self, parms: Dict[str, Any]) -> None:
        """
        Basic validation hook.
        Override if needed.
        """

        required = self.Parameter.get("required", [])
        for field in required:
            if field not in parms:
                raise ToolValidationError(
                    f"Missing required parameter: {field}"
                )

    def to_schema(self) -> Dict[str, Any]:
        """
        convert to OpenAI compatible function schema.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parmeters": self.Parameter,
            },
        }