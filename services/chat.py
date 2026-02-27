import asyncio
import uuid
from bus.events import Envelope


async def submit_chat(bus, request):
    envelope = Envelope(
        id=str(uuid.uuid4()),
        payload=request
    )

    bus.try_publish_inbound(envelope)

    return await asyncio.wait_for(envelope.future, timeout=10)
