"""Voice transcription provider using faster-whisper (local offline Whisper)."""
import asyncio
from pathlib import Path
from logging import getLogger
from faster_whisper import WhisperModel


logger = getLogger(__name__)

class FasterWhisperTranscriptionProvider:
    """
    Voice transcription provider using faster-whisper.
   
    High-performance local Whisper implementation using CTranslate2.
    Works completely offline, supports CPU/GPU, and is much faster than the original Whisper.
    """
   
    def __init__(
        self,
        model_size: str = "Systran/faster-whisper-medium",
        device: str = "auto",
        compute_type: str = "auto",
        vad_filter: bool = True,
    ):
        """
        Args:
            model_size: Whisper model size (e.g. "large-v3", "distil-large-v3", "medium", "small", etc.)
            device: "auto", "cpu", or "cuda"
            compute_type: "auto", "float16", "int8", "int8_float16", etc.
            vad_filter: Enable voice activity detection to skip silence (highly recommended)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self._model: WhisperModel | None = None  # lazy load

    def _get_model(self) -> WhisperModel:
        """Lazy-load the model on first use (prevents blocking __init__)."""
        if self._model is None:
            logger.info(f"Loading faster-whisper model '{self.model_size}' on {self.device} ({self.compute_type})...")
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info(f"faster-whisper model '{self.model_size}' loaded successfully")
        return self._model

    async def transcribe(self, file_path: str | Path) -> str:
        """
        Transcribe an audio file using faster-whisper.
       
        Args:
            file_path: Path to the audio file (supports wav, mp3, m4a, flac, etc.)
           
        Returns:
            Transcribed text.
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"Audio file not found: {file_path}")
            return ""

        try:
            model = self._get_model()
            
            # Run the heavy sync transcription in a thread so the async event loop stays responsive
            segments, info = await asyncio.to_thread(
                model.transcribe,
                str(path),
                beam_size=5,
                best_of=5,
                language=None,          # auto-detect language
                vad_filter=self.vad_filter,
                vad_parameters=dict(min_silence_duration_ms=500),
            )
            
            # Combine all segments into clean text
            text = " ".join(segment.text.strip() for segment in segments).strip()
            
            logger.info(
                f"Transcribed {path.name} → {len(text)} chars | "
                f"Language: {info.language} ({info.language_probability:.2f}) | "
                f"Duration: {info.duration:.1f}s"
            )
            return text
           
        except Exception as e:
            logger.error(f"Faster-whisper transcription error: {e}")
            return ""