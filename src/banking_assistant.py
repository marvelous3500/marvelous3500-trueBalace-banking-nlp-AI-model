import sounddevice as sd
import numpy as np
import whisper
from TTS.api import TTS
import requests
from pynput import keyboard
from enum import Enum, auto
import re
import torch
import logging
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AssistantState(Enum):
    IDLE = auto()
    LISTENING_WAKE = auto()
    LISTENING_COMMAND = auto()
    CONFIRMATION = auto()

class BankingVoiceAssistant:
    def __init__(self):
        # Configure audio settings first
        self.sample_rate = 16000
        self.channels = 1
        self.audio_device = self._get_audio_device()
        
        # Initialize models with error handling
        try:
            logger.info("Loading Whisper STT model...")
            self.stt_model = whisper.load_model("base")
            
            logger.info("Loading TTS model...")
            # Using a more compatible TTS model for M1
            #self.tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC")
            self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/tacotron2-DDC", gpu=False)
            # if torch.backends.mps.is_available():
            #     logger.info("Using MPS acceleration")
            #     self.tts.to("mps")
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise

        # Conversation management
        self.state = AssistantState.IDLE
        self.current_command = ""
        self.listener = None
        self.wake_phrase = "mivida"
        
        # Security settings
        self.max_command_length = 100
        self.command_history = []
        
        # Audio buffers
        self.audio_buffer = None

    def _get_audio_device(self):
        """Get suitable audio device for macOS"""
        devices = sd.query_devices()
        default_input = sd.default.device[0]
        logger.info(f"Available audio devices: {devices}")
        
        # Prefer built-in microphone on Mac
        for i, dev in enumerate(devices):
            if 'built-in' in dev['name'].lower() and dev['max_input_channels'] > 0:
                logger.info(f"Selected audio device: {dev['name']}")
                return i
        return default_input

    def start(self):
        """Main entry point to start the assistant"""
        logger.info("Initializing Banking Voice Assistant...")
        logger.info(f"Wake phrase: '{self.wake_phrase}'")
        logger.info("Press SPACE key to start listening")
        
        try:
            self.listener = keyboard.Listener(on_press=self._on_keypress)
            self.listener.start()
            self.listener.join()
        except Exception as e:
            logger.error(f"Listener error: {e}")
        finally:
            self._cleanup()

    def _on_keypress(self, key):
        """Handle keyboard input"""
        try:
            if key == keyboard.Key.space and self.state == AssistantState.IDLE:
                self._change_state(AssistantState.LISTENING_WAKE)
                self._process_conversation_flow()
        except Exception as e:
            logger.error(f"Keypress error: {e}")
            self._reset_state()

    def _process_conversation_flow(self):
        """Manage the conversation state machine"""
        try:
            logger.info(f"Processing state: {self.state.name}")
            
            if self.state == AssistantState.LISTENING_WAKE:
                self._handle_wake_phrase()
            elif self.state == AssistantState.LISTENING_COMMAND:
                self._handle_banking_command()
            elif self.state == AssistantState.CONFIRMATION:
                self._handle_confirmation()
        except Exception as e:
            logger.error(f"Conversation flow error: {e}")
            self._speak("Sorry, I encountered an error. Let's start over.")
            self._reset_state()

    def _handle_wake_phrase(self):
        """Detect and respond to wake phrase"""
        self._speak("Listening for wake phrase...")
        audio = self._record_audio(3)
        transcript = self._transcribe(audio).lower()
        logger.info(f"Wake phrase detection heard: {transcript}")
        
        if self.wake_phrase in transcript:
            self._speak("Hello! How can I help you today?")
            self._change_state(AssistantState.LISTENING_COMMAND)
            self._process_conversation_flow()
        else:
            self._speak("I didn't hear the wake phrase. Please try again.")
            self._reset_state()

    def _handle_banking_command(self):
        """Process banking-related commands"""
        self._speak("Please state your banking request.")
        audio = self._record_audio(5)
        self.current_command = self._sanitize_input(self._transcribe(audio))
        logger.info(f"Command received: {self.current_command}")
        
        if not self._validate_command(self.current_command):
            self._reset_state()
            return
            
        self._speak(f"I heard: {self.current_command}. Is this correct?")
        self._change_state(AssistantState.CONFIRMATION)
        self._process_conversation_flow()

    def _handle_confirmation(self):
        """Confirm command before processing"""
        audio = self._record_audio(3)
        confirmation = self._transcribe(audio).lower()
        logger.info(f"Confirmation heard: {confirmation}")
        
        if any(kw in confirmation for kw in ["yes", "correct", "yeah", "yep"]):
            response = self._process_banking_request(self.current_command)
            self._speak(response)
        elif any(kw in confirmation for kw in ["no", "wrong", "incorrect", "nope"]):
            self._speak("Let's try again. Please repeat your request.")
            self._change_state(AssistantState.LISTENING_COMMAND)
            return  # Don't reset state yet
        else:
            self._speak("I didn't understand. Please say 'yes' or 'no'.")
            return  # Stay in confirmation state
            
        self._reset_state()

    def _record_audio(self, duration=5):
        """Capture audio from microphone with error handling"""
        try:
            logger.info(f"Recording for {duration} seconds...")
            self.audio_buffer = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype='float32',
                device=self.audio_device
            )
            sd.wait()
            return self.audio_buffer.flatten()
        except Exception as e:
            logger.error(f"Recording failed: {e}")
            raise

    def _transcribe(self, audio):
        """Convert speech to text with error handling"""
        try:
            if audio is None or len(audio) == 0:
                raise ValueError("Empty audio buffer")
                
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio).to(self.stt_model.device)
            options = whisper.DecodingOptions(fp16=False)  # Disable FP16 on M1
            result = whisper.decode(self.stt_model, mel, options)
            return result.text.strip()
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return ""

    def _speak(self, text):
        """Convert text to speech with error handling"""
        try:
            if not text:
                return
                
            logger.info(f"Assistant: {text}")
            
            # Generate speech without saving to file
            audio = self.tts.tts(text, speaker=self.tts.speakers[0])
            
            if isinstance(audio, list):
                audio = np.array(audio)
                
            # Normalize audio to prevent clipping
            audio = audio / np.max(np.abs(audio))
            
            logger.info(f"Playing audio (length: {len(audio)})")
            sd.play(audio, samplerate=22050)
            sd.wait()
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")

    def _sanitize_input(self, text):
        """Remove sensitive information from input"""
        if not text:
            return ""
            
        # Remove potential account numbers
        sanitized = re.sub(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}\b', '[REDACTED]', text)
        # Remove special characters except basic punctuation
        return re.sub(r'[^a-zA-Z0-9\s.,?!]', '', sanitized)

    def _validate_command(self, command):
        """Ensure command meets security requirements"""
        if not command:
            self._speak("I didn't hear anything. Please try again.")
            return False
            
        if len(command) > self.max_command_length:
            self._speak("Command too long. Please simplify your request.")
            return False
            
        if command in self.command_history:
            self._speak("Repeat command detected. Please verify.")
            return False
            
        return True

    def _process_banking_request(self, command):
        """Communicate with banking NLP endpoint"""
        try:
            # Simulate banking response for demo purposes
            responses = {
                "balance": "Your current balance is $2,345.67",
                "transfer": "I can help with transfers. Please specify amount and recipient",
                "payment": "Bill payment service is available",
                "default": f"I'll process your request: '{command[:50]}...'"
            }
            
            # Simple keyword matching for demo
            response = responses["default"]
            for kw in responses:
                if kw in command.lower():
                    response = responses[kw]
                    break
                    
            return response
        except Exception as e:
            logger.error(f"Banking request failed: {e}")
            return "Apologies, I'm having trouble processing your request"

    def _change_state(self, new_state):
        """Update conversation state"""
        self.state = new_state
        logger.info(f"State changed to: {new_state.name}")

    def _reset_state(self):
        """Reset to initial state"""
        self._change_state(AssistantState.IDLE)
        self.current_command = ""
        logger.info("Ready for new interaction. Press SPACE to begin.")

    def _cleanup(self):
        """Release resources"""
        try:
            if self.listener:
                self.listener.stop()
            sd.stop()
        except Exception as e:
            logger.error(f"Cleanup error: {e}")

if __name__ == "__main__":
    try:
        assistant = BankingVoiceAssistant()
        assistant.start()
    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        print("The assistant encountered a fatal error. Please check the logs.")