import logging
from .intent_classifier import IntentClassifier
from .fraud_detector import FraudDetector
from .train_bert_ner import BERT_NER_Trainer
from .utils import logger, config

def train_all_models():
    """Orchestrate training of all NLP components"""
    logger.info("Starting full model training pipeline")
    
    try:

        # 1. Train Intent Classifier
        logger.info("Training Intent Classifier...")
        IntentClassifier().train()
        
        # 2. Train Fraud Detector
        # logger.info("Training Fraud Detector...")
        fraud_detector = FraudDetector()
        fraud_detector.train()  # Now properly calling the train method
        
        # # 3. Train BERT NER Model
        # logger.info("Training BERT NER Model...")
        BERT_NER_Trainer().train()
        
        logger.info("All models trained successfully!")
        
    except Exception as e:
        logger.critical(f"Training pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    train_all_models()