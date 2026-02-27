from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict

from tool.base import Tool, ToolExecutionError


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read the contents of a file from the workspace."

    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file",
            }
        },
        "required": ["path"],
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()

    async def execute(self, **kwargs: Any) -> str:
        path = kwargs["path"]

        full_path = (self.workspace / path).resolve()

        if not str(full_path).startswith(str(self.workspace)):
            raise ToolExecutionError("Access outside workspace denied")

        if not full_path.exists():
            raise ToolExecutionError("File does not exist")

        if not full_path.is_file():
            raise ToolExecutionError("Path is not a file")

        try:
            # Use threadpool for blocking IO
            content = await asyncio.to_thread(full_path.read_text)
            return content
        except Exception as e:
            raise ToolExecutionError(f"Failed to read file: {e}") from e
