"""OCR provider using Google Gemini via the modern google-genai SDK (2026 pattern)."""

import asyncio
import os
from pathlib import Path
from typing import Union, Dict, Optional, Any
from logging import getLogger

from google import genai
from google.genai import types

logger = getLogger(__name__)


class GeminiOCRProvider:
    """
    High-accuracy OCR using Gemini (gemini-2.5-flash / 2.5-pro etc.)
    Fully compatible with the current google-genai SDK.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",      # or "gemini-2.5-pro"
        api_key: Optional[str] = None,
        temperature: float = 0.0,                   # 0.0 = best for OCR
    ):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.temperature = temperature
        self._client = None

        if not self.api_key:
            logger.warning("GEMINI_API_KEY not set → Gemini OCR will fail.")

    def _get_client(self):
        """Lazy client initialization."""
        if self._client is None:
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini OCR")

            self._client = genai.Client(api_key=self.api_key)
            logger.info("✅ Google GenAI Client initialized")
        return self._client

    async def ocr(
        self,
        image_source: Union[str, Path, bytes],
        mime_type: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract text from image using Gemini.

        Returns:
            {
                "text": str,
                "model": str,
                "mime_type": str,
                "error": str (optional)
            }
        """
        path = None
        try:
            client = self._get_client()

            # ── Load image bytes ─────────────────────────────────────
            if isinstance(image_source, (str, Path)):
                path = Path(image_source)
                if not path.exists():
                    return {"text": "", "error": f"File not found: {image_source}"}
                with open(path, "rb") as f:
                    image_bytes = f.read()
                mime_type = mime_type or self._guess_mime_type(path)
            elif isinstance(image_source, bytes):
                image_bytes = image_source
                mime_type = mime_type or "image/jpeg"
            else:
                return {"text": "", "error": "Invalid image_source type"}

            # ── OCR prompt ───────────────────────────────────────────
            ocr_prompt = prompt or (
                "You are an expert OCR engine. "
                "Extract ALL visible text from the image EXACTLY as it appears. "
                "Preserve line breaks, columns, tables, and original formatting. "
                "Do NOT summarize, explain, translate, or add any extra words. "
                "Output only the raw extracted text."
            )

            # ── Content parts ────────────────────────────────────────
            contents = [
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                ocr_prompt,
            ]

            # ── Generation config + safety (relaxed for OCR) ─────────
            config = types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=8192,
                safety_settings=[
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                ],
            )

            # ── Run in thread pool (sync SDK call) ───────────────────
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=self.model_name,
                contents=contents,
                config=config,          # ← this is the correct parameter name
            )

            extracted_text = response.text.strip() if hasattr(response, "text") and response.text else ""

            logger.info(
                f"Gemini OCR → {len(extracted_text)} chars | "
                f"Model: {self.model_name} | "
                f"File: {path.name if path else 'bytes'}"
            )

            return {
                "text": extracted_text,
                "model": self.model_name,
                "mime_type": mime_type,
            }

        except Exception as e:
            logger.error(f"Gemini OCR failed: {e}", exc_info=True)
            return {"text": "", "error": str(e)}

    def _guess_mime_type(self, path: Path) -> str:
        suffix = path.suffix.lower()
        mapping = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".pdf": "application/pdf",
            ".webp": "image/webp",
            ".heic": "image/heic",
            ".tiff": "image/tiff",
        }
        return mapping.get(suffix, "image/jpeg")