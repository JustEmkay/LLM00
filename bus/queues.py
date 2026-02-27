from __future__ import annotations

from ast import Dict
import asyncio
import logging

from bus.events import InboundMessage, OutboundMessage, SystemMessage

logger = logging.getLogger(__name__)

class QueueFullError(Exception):
    """Raised when queue is full and cannot accept new messages."""

class MessageBus:
    """
    Async message bus that decouples channels and agent core.
    """

    def __init__(self,
     max_inbound: int = 1000,
     max_outbound: int = 1000,
    ) -> None:

        self._warning_threshold = 0.8

        self._max_inbound = max_inbound
        self._max_outbound = max_outbound

        self._inbound: asyncio.Queue[InboundMessage|SystemMessage] = asyncio.Queue(
            maxsize=max_inbound
        )
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue(
            maxsize=max_outbound
        )
        self._shutdown = asyncio.Event()
        

    # ---------------------------
    # Utility
    # ---------------------------

    def _check_capacity(self,
        queue: asyncio.Queue,
        max_size: int,
        name: str
    )-> None:
        """
        Logs a warning if queue is near capacity.
        """
        current = queue.qsize()
        ratio = current / max_size

        if ratio >= self._warning_threshold:
            logger.warning(
                "MessageBus is %s queue at %.0f%% capacity (%d/%d)",
                name,
                ratio *100,
                current,
                max_size
            )


    # ---------------------------
    # Inbound API
    # ---------------------------

    async def public_inbound(
        self, message: InboundMessage|SystemMessage
    ) -> None:
        """
        Public inbound message from channel -> agent.
        Blocks if queue is full (backpressure).
        """
        await self._inbound.put(message)
        self._check_capacity(self._inbound, self._max_inbound, "inbound")

    async def consume_inbound(
        self
    ) -> InboundMessage|SystemMessage:

        """
        Agent consumes inbound messages.
        """
        return await self._inbound.get()

    def try_publish_inbound(
        self, message: InboundMessage | SystemMessage
    ) -> None:
        """
        Non-blocking publish.
        Raises QueueFull if full.
        """
        try:
            self._inbound.put_nowait(message)
            self._check_capacity(self._inbound, self._max_inbound, "inbound")

        except asyncio.QueueFull as exc:
            raise QueueFullError(f"Inbound queue is full") from exc


    # ---------------------------
    # Outbound API
    # ---------------------------

    async def public_outbound(
        self, message: OutboundMessage
    ) -> None:
        """
        Agent publishes response -> channel.
        """
        await self._outbound.put(message)
        self._check_capacity(self._outbound, self._max_outbound, "outbound")

    async def consume_outbound(
        self
    ) -> OutboundMessage:
        """
        Outbound dispatcher consumes responses.
        """
        return await self._outbound.get()

    def stats(self) -> Dict[str, int]:
        """
        Return current queue sizes.
        """
        return {
            "inbound_size": self._inbound.qsize(),
            "outbound_size": self._outbound.qsize(),
        }

    # ---------------------------
    # Lifecycle
    # ---------------------------

    async def shutdown(
        self
    ) -> None:

        """
        Signal graceful shutdown.
        """
        self._shutdown.set()

    async def wait_for_shutdown(self) -> None:
        await self._shutdown.wait()

