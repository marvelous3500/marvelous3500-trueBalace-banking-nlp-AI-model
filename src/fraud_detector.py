from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from pathlib import Path
import logging
from .utils import config

logger = logging.getLogger(__name__)

class FraudDetector:
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize Fraud Detection system with configurable model path.
        
        Args:
            model_path: Optional custom path to saved model file
        """
        self.model_path = model_path or config["fraud_model"]["save_path"]
        self.model = None
        self._initialize()

    def _initialize(self):
        """Initialize model with proper error handling"""
        try:
            logger.info("Initializing FraudDetector...")
            
            # Create fresh model instance
            self.model = IsolationForest(
                contamination=config["fraud_model"].get("contamination", 0.01),
                random_state=42,
                n_jobs=-1
            )
            logger.info(f"Created IsolationForest with contamination={config['fraud_model'].get('contamination', 0.01)}")
            
            # Try loading existing model
            self._load_model()
            
            logger.info("FraudDetector initialized successfully")
        except Exception as e:
            logger.error(f"Initialization failed: {str(e)}")
            raise

    def train(self) -> None:
        """Public method to train and save the fraud detection model"""
        self._train_model()

    def _load_model(self):
        """Attempt to load pretrained model with fallback to training"""
        try:
            if Path(self.model_path).exists():
                self.model = joblib.load(self.model_path)
                logger.info(f"Loaded pretrained model from {self.model_path}")
            else:
                logger.warning(f"No saved model found at {self.model_path}")
                self._train_model()
        except Exception as e:
            logger.error(f"Model loading failed: {str(e)}")
            self._train_model()

    # def _train_model(self):
    #     """Train new model using configured training data"""
    #     try:
    #         logger.info("Training new fraud detection model")
            
    #         # Load training data
    #         train_data = pd.read_csv(config["fraud_model"]["training_data"])
            
    #         # Extract features
    #         features = np.vstack([self.extract_features(text) for text in train_data["text"]])
            
    #         # Train model
    #         self.model.fit(features)
            
    #         # Save model
    #         Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
    #         joblib.dump(self.model, self.model_path)
    #         logger.info(f"Model trained and saved to {self.model_path}")
            
    #     except Exception as e:
    #         logger.error(f"Model training failed: {str(e)}")
    #         raise


    def _train_model(self):
        """Train new model using configured training data"""
        try:
            logger.info("Training new fraud detection model")
            
            # Load training data
            train_data = pd.read_csv(config["fraud_model"]["training_data"])
            
            # Extract features
            features = np.vstack([self.extract_features(text) for text in train_data["text"]])
            
            # Initialize model with correct parameters
            self.model = IsolationForest(
                n_estimators=100,
                max_samples='auto',
                contamination='auto',
                random_state=42
            )
            
            # Train model
            self.model.fit(features)
            
            # Save model
            Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, self.model_path)
            logger.info(f"Model trained and saved to {self.model_path}")
            
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise

    def extract_features(self, text: str) -> np.ndarray:
        """
        Extract comprehensive fraud detection features from text.
        
        Args:
            text: Input transaction text
            
        Returns:
            np.ndarray: Feature vector with 8 dimensions
        """
        try:
            text_lower = text.lower()
            words = text.split()
            
            # Get configurable keywords
            urgency_kws = config["fraud_model"].get("urgency_keywords", 
                          ["urgent", "immediately", "asap", "right away"])
            transfer_kws = config["fraud_model"].get("transfer_keywords",
                           ["transfer", "send", "wire", "move money"])
            
            return np.array([[
                # Basic text features
                len(text),                          # 1. Total characters
                len(words),                         # 2. Word count
                sum(c.isdigit() for c in text),     # 3. Digit count
                len(set(text)) / max(1, len(text)), # 4. Character diversity
                
                # Fraud indicators
                sum(text_lower.count(kw) for kw in urgency_kws),  # 5. Urgency score
                int(any(kw in text_lower for kw in transfer_kws)), # 6. Transfer flag
                text.count('!'),                                   # 7. Exclamation marks
                len([w for w in words if w.startswith('$')])       # 8. Amount references
            ]])
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {str(e)}")
            raise

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict fraud with confidence score.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing:
            - is_fraud (bool): Fraud prediction
            - confidence (float): Confidence score [0-1]
            - features (list): Extracted feature values
            - success (bool): Prediction status
            - error (str): Optional error message
        """
        try:
            features = self.extract_features(text)
            is_fraud = self.model.predict(features)[0] == -1
            confidence = self._get_confidence(features)
            
            return {
                "is_fraud": bool(is_fraud),
                "confidence": float(confidence),
                "features": features.tolist()[0],
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return {
                "is_fraud": False,
                "confidence": 0.0,
                "success": False,
                "error": str(e)
            }

    def _get_confidence(self, features: np.ndarray) -> float:
        """
        Convert anomaly score to normalized confidence [0-1]
        
        Args:
            features: Input feature vector
            
        Returns:
            float: Confidence score between 0-1
        """
        try:
            score = self.model.decision_function(features)[0]
            return 1 / (1 + np.exp(-score))  # Sigmoid normalization
        except:
            return 0.5  # Neutral confidence on error

    def predict_with_confidence(self, text: str) -> Dict[str, Any]:
        try:
            features = self.extract_features(text)
            is_fraud = self.model.predict(features)[0] == -1
            decision_score = self.model.decision_function(features)[0]
            confidence = 1 / (1 + np.exp(-decision_score))
            
            return {
                "is_fraud": bool(is_fraud),
                "confidence": float(confidence),
                "features": features.tolist()[0],  # Optional: include features
                "success": True
            }
        except Exception as e:
            logger.error(f"Confidence prediction failed: {str(e)}")
            return {
                "is_fraud": False,
                "confidence": 0.0,
                "success": False,
                "error": str(e)
            }