from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional
import os
import tempfile

from core.lifespan import bus
from services.chat import submit_chat
from bus.queues import QueueFullError
from schemas.chat import Payload

from providers.stt.faster_whisper import FasterWhisperTranscriptionProvider
from providers.ocr.gemini_ocr import GeminiOCRProvider
from PIL import Image
import io
import re
from services.open_cv import extract_from_regions

router = APIRouter()

ocr_provider = GeminiOCRProvider(model_name="gemini-2.5-flash")   # or gemini-2.5-pro
stt = FasterWhisperTranscriptionProvider()

voter_id_config = {
    "serial_number": {
        "rel_coords": (0.03, 0.02, 0.40, 0.18),      # top-left serial / order no
        "lang": "eng",
        "psm": 7,
        "whitelist": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/-",
        "scale": 2.8,
        "post_process": lambda x: re.sub(r'[^0-9A-Z/-]', '', x.upper().strip())
    },
    "epic_number": {
        "rel_coords": (0.52, 0.02, 0.97, 0.18),      # top-right voter ID
        "lang": "eng",
        "psm": 7,
        "whitelist": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/",
        "scale": 2.5,
        "post_process": lambda x: re.sub(r'O', '0', x.upper().strip()).replace(' ', '')
    },
    "name_eng": {
        "rel_coords": (0.04, 0.20, 0.75, 0.32),
        "lang": "eng",
        "psm": 6,
        "scale": 2.2,
        "post_process": lambda x: " ".join(line.strip() for line in x.splitlines() if line.strip())
    },
    "name_malayalam": {
        "rel_coords": (0.04, 0.32, 0.75, 0.44),
        "lang": "mal",
        "psm": 6,
        "scale": 2.3,
        "post_process": lambda x: "\n".join(line.strip() for line in x.splitlines() if line.strip())
    },
    "fathers_name": {
        "rel_coords": (0.04, 0.46, 0.75, 0.56),
        "lang": "mal+eng",
        "psm": 6,
        "scale": 2.1
    },
    "address": {
        "rel_coords": (0.04, 0.58, 0.75, 0.82),
        "lang": "mal+eng",
        "psm": 6,
        "scale": 2.0,
        "post_process": lambda x: "\n".join(
            re.sub(r'[:;•]', '', line).strip()
            for line in x.splitlines() if line.strip()
        )
    },
    "dob_part": {
        "rel_coords": (0.04, 0.84, 0.45, 0.92),
        "lang": "eng",
        "psm": 7,
        "whitelist": "0123456789/- :",
        "scale": 2.2
    }
}

@router.post("/")
async def chat(
    user_id: str = Form(...),
    session_id: str = Form(...),
    message: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None, description="Upload audio file"),
):
    if not message and not audio:
        raise HTTPException(
            status_code=400, detail="Either message or audio is required"
        )

    if audio:
        suffix = os.path.splitext(audio.filename or "audio")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await audio.read())
            path = tmp.name
        try:
            text = await stt.transcribe(path)

            return {"text": text}
        finally:
            os.unlink(path)

    try:
        result = await submit_chat(
            bus,
            Payload(
                user_id= user_id,
                session_id= session_id,
                message= message
                )
        )
        return {"reply": result}
    except QueueFullError:
        raise HTTPException(429, "System overloaded")



@router.post("/ocr")
async def extract_text(
    image: UploadFile = File(...),
):
    if not image.content_type.startswith(("image/", "application/pdf")):
        raise HTTPException(400, "Only images and PDFs supported")

    image_bytes = await image.read()

    result = await ocr_provider.ocr(
        image_source=image_bytes,
        mime_type=image.content_type,
    )

    if result.get("error"):
        raise HTTPException(422, result["error"])

    return result

@router.post("/extract-text/")
async def extract_text_from_image(
    file: UploadFile = File(...),
    # You can add query params if you want to choose config/model
    # strategy: str = Query("tesseract", enum=["tesseract", "gemini"])
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files are allowed")

    contents = await file.read()

    if len(contents) > 12 * 1024 * 1024:
        raise HTTPException(413, "File too large (max ~12 MB)")

    try:
        pil_image = Image.open(io.BytesIO(contents))
        pil_image.verify()
        pil_image = Image.open(io.BytesIO(contents))  # re-open
    except Exception:
        raise HTTPException(400, "Cannot open image – corrupted or unsupported format")

    try:
        # Option A: your region-based Tesseract OCR
        result = extract_from_regions(
            image=pil_image,
            config=voter_id_config,          # ← your config dict
            # confidence_thresholds=(88, 70),
        )

        # Convert dataclass → dict for JSON
        response = {
            "filename": file.filename,
            "overall_status": result.overall_status,
            "fields": {
                name: {
                    "value": field.value,
                    "confidence": field.confidence,
                    "status": field.status,
                    "raw": field.raw_value if field.raw_value != field.value else None
                }
                for name, field in result.fields.items()
            }
        }

        # Option B: Gemini (uncomment if you prefer)
        # gemini_result = await gemini_provider.ocr(contents)
        # response["gemini_text"] = gemini_result["text"]

        return response

    except Exception as e:
        raise HTTPException(500, f"Processing failed: {str(e)}")