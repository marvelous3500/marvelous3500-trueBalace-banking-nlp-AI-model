import whisper
import numpy as np
from typing import Dict, Any
import logging
import time

logger = logging.getLogger(__name__)

class SpeechRecognizer:
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper recognizer
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        try:
            logger.info(f"Loading Whisper model ({model_size})...")
            self.model = whisper.load_model(model_size)
            logger.info("Whisper initialized successfully")
            self.initialized = True
        except Exception as e:
            logger.error(f"Whisper initialization failed: {str(e)}", exc_info=True)
            self.initialized = False

    def transcribe_audio(self, audio_path: str) -> Dict[str, Any]:
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file (MP3, WAV, etc.)
            
        Returns:
            Dictionary containing:
            - success: Boolean
            - text: Transcribed text
            - language: Detected language
            - processing_time: Seconds taken
            - error: Optional error message
        """
        if not self.initialized:
            return {
                "success": False,
                "error": "Whisper not initialized",
                "text": ""
            }
        
        start_time = time.time()
        try:
            logger.debug(f"Transcribing audio: {audio_path}")
            result = self.model.transcribe(audio_path)
            processing_time = time.time() - start_time
            
            logger.info(
                f"Transcription successful | "
                f"Language: {result['language']} | "
                f"Duration: {processing_time:.2f}s"
            )
            
            return {
                "success": True,
                "text": result["text"],
                "language": result["language"],
                "processing_time": processing_time
            }
            
        except Exception as e:
            logger.error(f"Transcription failed: {str(e)}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "text": ""
            }

    def transcribe_bytes(self, audio_data: bytes) -> Dict[str, Any]:
        """
        Transcribe raw audio bytes (requires temporary file)
        """
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(audio_data)
            return self.transcribe_audio(tmp.name)