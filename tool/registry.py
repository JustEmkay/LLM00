from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, List, Dict, Optional

from tool.base import Tool, ToolExecutionError, ToolValidationError

logger = logging.getLogger(__name__)

class ToolRegistry:
    """
    central registry of tools.
    """

    def __init__(self, default_timeout: float = 10.0) -> None:
        self._tools: Dict[str, Tool] = {}
        self._default_timeout: float = default_timeout

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolExecutionError(f"Tool not found: {name}")
        return self._tools[name]

    def get_definition(self) -> List[Dict[str, Any]]:
        """
        return all tool schemas for LLM.
        """

        return [tool.to_schema() for tool in self._tools.values()]

    async def excute(
        self,
        name: str,
        parms: Dict[str, Any],
        timeout: Optional[float] = None,
        ) -> str:
        """
        Validate and execute tool safely with timeout.
        """

        tool = self.get(name)
        timeout = timeout or self._default_timeout

        try:
            tool.validate_parms(parms=parms)
            start = time.perf_counter()
            result = await asyncio.wait_for(
                tool.excute(**parms),
                timeout=timeout
                )

            duration = time.perf_counter() - start

            logger.info(
                "Tool excuted: %s (%.2fs)",
                name,
                duration,
            )
                
            return result
        
        except asyncio.TimeoutError:
            logger.warning("Tool timeout: %s", name)
            raise ToolExecutionError(
                f"Tool '{name}' timed out after {timeout}s"
            )

        except ToolValidationError:
            raise
        
        except Exception as e:
            logger.exception("Tool execution failed:%s", name)
            raise ToolExecutionError(f"Tool execution failed: {name} : {e}") from e
