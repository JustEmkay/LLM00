import asyncio

from bus.events import InboundMessage, OutboundMessage
from bus.queues import MessageBus

async def fake_agent(bus: MessageBus):
    while True:
        msg = await bus.consume_inbound()
        print(f"Recevied: {msg.content}")

        response = OutboundMessage(
            channel= msg.channel,
            chat_id= msg.chat_id,
            content= f"Echo: {msg.content}"
        )
        
        await bus.public_outbound(response)


async def fake_dispatcher(bus: MessageBus):
    while True:
        msg = await bus.consume_outbound()
        print(f"[Dispatcher] sending: {msg.content}")

async def main():
    bus = MessageBus(max_inbound=5)

    asyncio.create_task(fake_agent(bus))
    asyncio.create_task(fake_dispatcher(bus))

    for i in range(4):
        bus.try_publish_inbound(
            InboundMessage(channel="cli", sender_id="user_1", chat_id="chat_1", content=f"msg {i}")
        )

    print(bus.stats())  # should show inbound_size=4

    # 5th push
    bus.try_publish_inbound(
    InboundMessage(channel="cli", sender_id="user_1", chat_id="chat_1", content="5th")
    )

    await bus.public_inbound(
        InboundMessage(
            channel= "cli",
            sender_id= "user_1",
            chat_id= "chat_1",
            content= "Hello, how are you?"
        )
    )

    await asyncio.sleep(1)

if __name__ == "__main__":
    asyncio.run(main())
