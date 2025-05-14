# src/pipeline.py
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Union, Optional
from .intent_classifier import IntentClassifier
from .fraud_detector import FraudDetector
from .speech_recognizer import SpeechRecognizer
from .utils import logger
import time
from .entity_extractor import EntityExtractor

class BankingPipeline:
    def __init__(
        self, 
        max_workers: int = 2,
        speech_config: Optional[Dict[str, Any]] = None
    ):
        self.intent_classifier = IntentClassifier()
        self.fraud_detector = FraudDetector()
        self.max_workers = max_workers
        self.entity_extractor = EntityExtractor()
        
        # Initialize speech recognizer if config provided
        self.speech_recognizer = None
        if speech_config and speech_config.get('model_path'):
            self.speech_recognizer = SpeechRecognizer(
                model_path=speech_config['model_path'],
                scorer_path=speech_config.get('scorer_path')
            )
            logger.info("Speech recognizer initialized")
        else:
            logger.info("Speech recognizer not configured")

    def process(self, input_data: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Process text or audio through the pipeline."""
        start_time = time.time()
        result = {
            "text": "",
            "entities": "",
            "intent": {"label": "error", "confidence": 0.0},
            "is_fraud": False,
            "fraud_confidence": 0.0,
            "success": False,
            "metadata": {
                "processing_time": 0,
                "components_failed": [],
                "input_type": "text",
                "audio_processed": False
            }
        }
        
        try:
            # Handle different input types
            text = ""
            if isinstance(input_data, dict) and 'audio_data' in input_data:
                # Raw audio data processing
                if not self.speech_recognizer:
                    raise ValueError("Speech recognition not configured")
                
                result['metadata']['input_type'] = "audio"
                transcription = self.speech_recognizer.transcribe_audio(input_data['audio_data'])
                
                if not transcription['success']:
                    result['error'] = transcription.get('error', 'Transcription failed')
                    result['metadata']['components_failed'].append("speech_to_text")
                    return result
                
                text = transcription['text']
                result['text'] = text
                result['metadata']['audio_processed'] = True
                result['metadata']['audio_sample_rate'] = transcription.get('audio_sample_rate')
            
            elif isinstance(input_data, dict) and 'text' in input_data:
                # Text in dict form
                text = input_data['text']
                result['text'] = text
            elif isinstance(input_data, str):
                # Direct text
                text = input_data
                result['text'] = text
            else:
                raise ValueError("Invalid input format")
            
            # Process text through NLP components if we have text
            if text:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    future_to_service = {
                        executor.submit(self.intent_classifier.predict, text): "intent",
                        executor.submit(self.fraud_detector.predict_with_confidence, text): "fraud"
                    }
                    
                    for future in as_completed(future_to_service):
                        service_name = future_to_service[future]
                        try:
                            service_result = future.result()
                            if service_name == "intent":
                                if service_result.get("success", False):
                                    result["intent"] = {
                                        "label": str(service_result["intent"]),
                                        "confidence": float(service_result["confidence"])
                                    }
                                else:
                                    result["metadata"]["components_failed"].append("intent")
                            elif service_name == "fraud":
                                if service_result.get("success", False):
                                    result["is_fraud"] = bool(service_result["is_fraud"])
                                    result["fraud_confidence"] = float(service_result["confidence"])
                                else:
                                    result["metadata"]["components_failed"].append("fraud")
                        except Exception as e:
                            logger.error(f"{service_name} processing failed: {e}")
                            result["metadata"]["components_failed"].append(service_name)
            
            # Determine overall success
            required_components = ["intent", "fraud"]
            if result['metadata']['input_type'] == "audio":
                required_components.insert(0, "speech_to_text")
                
            result["success"] = all(
                comp not in result["metadata"]["components_failed"]
                for comp in required_components
            )
            
        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            result["error"] = str(e)
            result["metadata"]["error_type"] = type(e).__name__
        finally:
            result["metadata"]["processing_time"] = time.time() - start_time

        entities = self.entity_extractor.extract(text)
        result["entities"] = entities
        return result

    def batch_process(self, inputs: List[Union[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Process multiple inputs in parallel."""
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return list(executor.map(self.process, inputs))