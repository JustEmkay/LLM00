"""Voice synthesis provider using Piper TTS (local offline TTS)."""
import asyncio
import wave
from pathlib import Path
from logging import getLogger
from piper import PiperVoice, SynthesisConfig

logger = getLogger(__name__)

class PiperTTSProvider:
    """
    Voice synthesis provider using Piper TTS.
    
    High-performance local text-to-speech engine.
    Works completely offline, supports CPU/GPU, and generates high-quality audio.
    """
    
    def __init__(
        self,
        model_path: str | Path,
        use_cuda: bool = False,
        volume: float = 1.0,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
    ):
        """
        Args:
            model_path: Path to the Piper ONNX model file (e.g., "ml_IN-arjun-medium.onnx")
            use_cuda: Enable GPU acceleration (requires onnxruntime-gpu package)
            volume: Audio volume (1.0 is default, 0.5 is half as loud)
            length_scale: Speaking speed (1.0 is default, 2.0 is twice as slow)
            noise_scale: Audio variation/noise scale
            noise_w_scale: Phoneme length variation (speaking variation)
        """
        self.model_path = Path(model_path)
        self.use_cuda = use_cuda
        self.volume = volume
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.noise_w_scale = noise_w_scale
        
        self._model: PiperVoice | None = None  # lazy load

    def _get_model(self) -> PiperVoice:
        """Lazy-load the model on first use (prevents blocking __init__)."""
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Piper model not found at {self.model_path}")
            
            logger.info(f"Loading Piper TTS model '{self.model_path.name}' (CUDA={self.use_cuda})...")
            self._model = PiperVoice.load(str(self.model_path), use_cuda=self.use_cuda)
            logger.info(f"Piper TTS model '{self.model_path.name}' loaded successfully")
            
        return self._model

    async def synthesize(self, text: str, output_path: str | Path) -> Path | None:
        """
        Synthesize text to a WAV audio file using Piper.
        
        Args:
            text: The text to be spoken.
            output_path: Destination path for the generated .wav file.
            
        Returns:
            Path to the generated file if successful, None otherwise.
        """
        if not text.strip():
            logger.warning("Empty text provided for synthesis; skipping.")
            return None
            
        out_path = Path(output_path)
        
        try:
            model = self._get_model()
            
            syn_config = SynthesisConfig(
                volume=self.volume,
                length_scale=self.length_scale,
                noise_scale=self.noise_scale,
                noise_w_scale=self.noise_w_scale,
                normalize_audio=False,
            )

            # Define the blocking WAV generation logic
            def _generate_wav():
                # Ensure the parent directory exists
                out_path.parent.mkdir(parents=True, exist_ok=True)
                
                with wave.open(str(out_path), "wb") as wav_file:
                    model.synthesize_wav(text, wav_file, syn_config=syn_config)
            
            # Run the heavy sync synthesis in a thread so the async event loop stays responsive
            await asyncio.to_thread(_generate_wav)
            
            logger.info(
                f"Synthesized text to '{out_path.name}' → {len(text)} chars | "
                f"Length scale: {self.length_scale}"
            )
            return out_path
            
        except Exception as e:
            logger.error(f"Piper TTS synthesis error: {e}")
            return None