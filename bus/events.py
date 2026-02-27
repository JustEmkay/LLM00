from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Dict, Any, Optional


@dataclass(slots=True)
class InboundMessage:
    """
    Standardized message coming from any chat platform.
    """
    channel: str
    sender_id: str
    chat_id: str
    content: str | None = None
    media: Optional[bytes] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class OutboundMessage:
    """
    Standardized message sent back to a platform.
    """
    channel: str
    chat_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

@dataclass(slots=True)
class SystemMessage:
    """
    Internal system event
    """
    event_type: str
    payload: Dict[str, Any]
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Envelope:
    """
    Envelope for message passing    between components.
    """
    id: str
    payload: Any
    future: asyncio.Future[Any] = field(default_factory=asyncio.Future)