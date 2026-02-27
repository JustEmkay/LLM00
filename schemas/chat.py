from pydantic import BaseModel
from typing import Optional


class ChatResponse(BaseModel):
    message: str
    audio: Optional[str] = None
    
class Payload(BaseModel):
    user_id: str
    session_id: str
    message: Optional[str] = None