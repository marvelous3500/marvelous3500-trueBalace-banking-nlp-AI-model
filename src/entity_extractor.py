from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
import torch
from typing import List, Dict, Any
from pathlib import Path
from .utils import config, logger

class EntityExtractor:
    def __init__(self):
        """Initialize with either fine-tuned or pre-trained BERT NER model"""
        model_config = config["ner_model"]
        self.confidence_threshold = model_config.get("confidence_threshold", 0.8)
        
        try:
            model_path = Path("models/bert_ner_finetuned")
            
            if model_path.exists():
                self.model = AutoModelForTokenClassification.from_pretrained(model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                logger.info("Loaded fine-tuned BERT NER model")
            else:
                self.model = model_config["bert_model"]
                self.tokenizer = model_config["bert_model"]
                logger.info("Loaded pre-trained BERT NER model")
            
            self.ner_pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy="average",
                device=0 if torch.cuda.is_available() else -1
            )
            
        except Exception as e:
            logger.critical(f"EntityExtractor initialization failed: {str(e)}")
            raise

    def extract(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities with confidence scores and boundary positions
        Args:
            text: Input text to process
        Returns:
            List of entities in standardized format:
            [{
                "text": "ACC123456", 
                "label": "ACCOUNT_NUMBER",
                "confidence": 0.97
            }, ...]
        """
        if not text or not isinstance(text, str):
            logger.warning(f"Invalid input text: {type(text)}")
            return []

        try:
            entities = self.ner_pipeline(text)
            return self._post_process(entities)
        except Exception as e:
            logger.error(f"Entity extraction failed: {str(e)}")
            return []

    def _post_process(self, entities: List[Dict]) -> List[Dict[str, Any]]:
        """Clean and filter entities"""
        results = []
        for ent in entities:
            # Remove B-/I- prefixes from labels
            label = ent["entity_group"].replace("B-", "").replace("I-", "")
            
            if (ent["score"] >= self.confidence_threshold and 
                label in config["ner_model"]["entity_labels"]):
                results.append({
                    "text": ent["word"],
                    "label": label,
                    "confidence": float(ent["score"])
                })
        return results

    def batch_extract(self, texts: List[str]) -> List[List[Dict[str, Any]]]:
        """Process multiple texts efficiently"""
        try:
            return [self.extract(text) for text in texts]
        except Exception as e:
            logger.error(f"Batch extraction failed: {str(e)}")
            return [[] for _ in texts]