import torch
import pandas as pd
import joblib
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.preprocessing import LabelEncoder
from functools import lru_cache
from sklearn.model_selection import train_test_split
from .utils import config, logger
from typing import Dict, Any

class IntentClassifier:
    def __init__(self):
        try:
            logger.info("Initializing IntentClassifier...")
            self.tokenizer = BertTokenizer.from_pretrained(config["intent_model"]["pretrained_name"])
            self.label_encoder = LabelEncoder()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = None
            logger.info(f"Using device: {self.device}")
            logger.info("IntentClassifier initialized successfully")
        except Exception as e:
            logger.error(f"IntentClassifier initialization failed: {e}")
            raise

    def _load_data(self):
        try:
            logger.info("Loading training data...")
            df = pd.read_csv(config["data"]["train_path"])
            texts = df["text"].tolist()
            categories = df["category"].tolist()
            
            logger.info("Fitting label encoder...")
            self.label_encoder.fit(categories)
            
            logger.info(f"Loaded {len(texts)} training samples with {len(self.label_encoder.classes_)} intent classes")
            return texts, categories
        except Exception as e:
            logger.error(f"Data loading failed: {e}")
            raise

    def train(self):
        try:
            logger.info("Starting intent classification training...")
            texts, categories = self._load_data()
            
            # Encode labels
            encoded_labels = self.label_encoder.transform(categories)
            
            logger.info("Splitting dataset...")
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                texts,
                encoded_labels,
                test_size=config["data"]["test_size"],
                random_state=42
            )
            logger.info(f"Train samples: {len(train_texts)}, Validation samples: {len(val_texts)}")

            logger.info("Tokenizing training data...")
            train_encodings = self.tokenizer(train_texts, truncation=True, padding=True, max_length=128)
            val_encodings = self.tokenizer(val_texts, truncation=True, padding=True, max_length=128)
            logger.info("Tokenization completed")

            class IntentDataset(torch.utils.data.Dataset):
                def __init__(self, encodings, labels):
                    self.encodings = encodings
                    self.labels = labels

                def __getitem__(self, idx):
                    item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
                    item["labels"] = torch.tensor(self.labels[idx])
                    return item

                def __len__(self):
                    return len(self.labels)

            logger.info("Initializing BERT model...")
            self.model = BertForSequenceClassification.from_pretrained(
                config["intent_model"]["pretrained_name"],
                num_labels=len(self.label_encoder.classes_),
                ignore_mismatched_sizes=True  # Dangerous for production!
            ).to(self.device)
            logger.info(f"Model initialized with {len(self.label_encoder.classes_)} output classes")

            training_args = TrainingArguments(
                output_dir="./results",
                per_device_train_batch_size=8,
                num_train_epochs=3,
                eval_steps=500,           
                save_steps=500,               
                logging_dir="./logs",
                logging_steps=10,
                save_total_limit=2,
                seed=42,
                disable_tqdm=False 
            )

            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=IntentDataset(train_encodings, train_labels),
                eval_dataset=IntentDataset(val_encodings, val_labels),
            )

            logger.info("Starting model training...")
            trainer.train()
            
            logger.info("Saving trained model and label encoder...")
            self.model.save_pretrained(config["intent_model"]["save_path"])
            self.tokenizer.save_pretrained(config["intent_model"]["save_path"])
            
            # Save label encoder
            joblib.dump(self.label_encoder, f"{config['intent_model']['save_path']}/label_encoder.joblib")
            self._validate_label_encoder()
            
            logger.info(f"Model saved to {config['intent_model']['save_path']}")
            logger.info("Intent model training completed successfully")
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

    def _validate_label_encoder(self):
        """Ensure label encoder is valid before prediction"""
        if not hasattr(self.label_encoder, 'classes_'):
            raise ValueError("Label encoder missing 'classes_' attribute")
            
        if len(self.label_encoder.classes_) == 0:
            raise ValueError("Label encoder has no classes (unfitted)")

    def _error_response(self, message: str, exception: Exception = None) -> Dict[str, Any]:
        """Generate standardized error response"""
        return {
            "intent": "error",
            "confidence": 0.0,
            "success": False,
            "error": message,
            "exception": str(exception) if exception else message
        }

    def _validate_label_encoder(self):
        if self.label_encoder is None:
            raise ValueError("Label encoder not initialized")

        if not hasattr(self.label_encoder, 'classes_'):
            raise ValueError("Label encoder missing 'classes_' attribute")

        if len(self.label_encoder.classes_) == 0:
            raise ValueError("Label encoder has no classes (unfitted)")

    @lru_cache(maxsize=config["intent_model"]["cache_size"])
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict intent from input text using trained BERT model and label encoder.
        
        Args:
            text (str): Input banking command to classify
            
        Returns:
            dict: Intent prediction result with confidence and success status
        """
        try:
            logger.debug(f"Predicting intent for text: {text[:50]}...")
            
            # Validate components before use
            if not self.model or not self.label_encoder:
                logger.info("Loading saved model and label encoder...")
                
                # Load label encoder first to ensure compatibility
                self.label_encoder = joblib.load(
                    f"{config['intent_model']['save_path']}/label_encoder.joblib"
                )
                self._validate_label_encoder()
                
                # Load model with correct number of labels
                num_labels = len(self.label_encoder.classes_)
                self.model = BertForSequenceClassification.from_pretrained(
                    config["intent_model"]["save_path"],
                    num_labels=num_labels,
                    ignore_mismatched_sizes=True  # Dangerous for production!
                ).to(self.device)
                
                logger.info(f"Model loaded successfully with {num_labels} output classes")
            
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
                add_special_tokens=True
            ).to(self.device)

            # Run inference
            with torch.no_grad():
                logger.debug("Running model inference...")
                outputs = self.model(**inputs)

            # Get probabilities and predicted index
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_idx = torch.argmax(probs).item()
            confidence = probs[0][predicted_idx].item()

            # Map index to label
            try:
                intent = self.label_encoder.inverse_transform([predicted_idx])[0]
            except (ValueError, IndexError) as e:
                logger.warning(f"Invalid prediction index {predicted_idx}, defaulting to 'other'")
                intent = "other"
                confidence = 0.0

            logger.debug(f"Prediction result - Intent: {intent}, Confidence: {confidence:.4f}")
            
            return {
                "intent": intent,
                "confidence": confidence,
                "success": True
            }

        except FileNotFoundError as e:
            logger.error(f"Model file not found: {e}")
            return self._error_response("Model files missing", e)

        except torch.cuda.CudaError as e:
            logger.error(f"CUDA error during prediction: {e}")
            return self._error_response("CUDA error", e)

        except Exception as e:
            logger.error(f"Prediction failed for text '{text[:50]}...': {e}", exc_info=True)
            return self._error_response(str(e))
    # def predict(self, text: str) -> dict:
    #     try:
    #         logger.debug(f"Predicting intent for text: {text[:50]}...")
            
    #         if not self.model:
    #             logger.info("Loading saved model for prediction...")
    #             self.model = BertForSequenceClassification.from_pretrained(
    #                 config["intent_model"]["save_path"],
    #                 num_labels=len(self.label_encoder.classes_)
    #             ).to(self.device)
                                
    #             # Load label encoder
    #             self.label_encoder = joblib.load(f"{config['intent_model']['save_path']}/label_encoder.joblib")
    #             logger.info("Model and label encoder loaded successfully")

    #         inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
            
    #         with torch.no_grad():
    #             logger.debug("Running model inference...")
    #             outputs = self.model(**inputs)
            
    #         probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    #         predicted_idx = torch.argmax(probs).item()
    #         confidence = torch.max(probs).item()
            
    #         try:
    #             intent = self.label_encoder.inverse_transform([predicted_idx])[0]
    #         except ValueError as e:
    #             logger.warning(f"Unknown prediction index {predicted_idx}, defaulting to 'other'")
    #             intent = "other"
    #             confidence = 0.0
            
    #         logger.debug(f"Prediction result - Intent: {intent}, Confidence: {confidence:.4f}")
            
    #         return {
    #             "intent": intent,
    #             "confidence": confidence,
    #             "success": True
    #         }
            
    #     except Exception as e:
    #         logger.error(f"Prediction failed for text '{text[:50]}...': {e}")
    #         return {
    #             "intent": "error",
    #             "confidence": 0.0,
    #             "success": False,
    #             "error": str(e)
    #         }