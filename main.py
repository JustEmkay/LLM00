from fastapi import FastAPI
from core.lifespan import lifespan
from api.routes.chat import router as chat_router

app = FastAPI(lifespan=lifespan)

app.include_router(chat_router, prefix="/chat")
