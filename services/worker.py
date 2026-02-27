import asyncio
import logging
from providers.llm.openrouter_provider import OpenRouterProvider
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

print(f"OPENROUTER_API_KEY: {os.getenv('OPENROUTER_API_KEY')}")
llm = OpenRouterProvider(api_key=os.getenv("OPENROUTER_API_KEY"))


async def worker(name, bus):
    try:
        while True:
            envelope = await bus.consume_inbound()
            try:
                messages = [{"role": "user", "content": envelope.payload.message}]
                result = await asyncio.wait_for(
                    llm.chat(messages),
                    timeout=5,
                )
                envelope.future.set_result(result.content)

            except Exception as e:
                logger.error(f"Error processing message: {e}")
                envelope.future.set_exception(e)
    except asyncio.CancelledError:
        logger.info(f"{name} shutting down")
        raise

async def start_workers(bus, count=4):
    tasks = [
        asyncio.create_task(worker(f"worker-{i}", bus))
        for i in range(count)
    ]
    return tasks
