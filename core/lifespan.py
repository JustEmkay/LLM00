from contextlib import asynccontextmanager
from fastapi import FastAPI
from bus.queues import MessageBus
from services.worker import start_workers

bus = MessageBus(max_inbound=1000, max_outbound=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_tasks = await start_workers(bus, count=4)

    yield

    for task in worker_tasks:
        task.cancel()
