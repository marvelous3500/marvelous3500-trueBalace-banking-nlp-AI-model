from pathlib import Path
import json
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset, load_metric
import torch
import logging
from .utils import config
from typing import Optional, Dict, Any, List
logger = logging.getLogger(__name__)

class BERT_NER_Trainer:
    def __init__(self):
        self.model_config = config["ner_model"]
        self.output_dir = Path("models/bert_ner_finetuned")
        self.device = 0 if torch.cuda.is_available() else -1
        self.label_list = self._generate_label_list()

    def _generate_label_list(self) -> List[str]:
        """Generate IOB format labels from config"""
        labels = ["O"]  # Outside tag
        for label in self.model_config["entity_labels"]:
            labels.extend([f"B-{label}", f"I-{label}"])
        return labels

    def load_data(self) -> Dataset:
        """Load and format training data from JSON"""
        try:
            with open(self.model_config["training_data"]) as f:
                raw_data = json.load(f)
            
            # First pass to collect all unique tags
            all_tags = set()
            for item in raw_data:
                for word in item["tags"]:
                    all_tags.add(word["tag"])
            
            # Verify all tags are in label_list
            missing_tags = all_tags - set(self.label_list)
            if missing_tags:
                logger.warning(f"Adding missing tags to label list: {missing_tags}")
                for tag in missing_tags:
                    if tag not in self.label_list:
                        self.label_list.append(tag)
            
            # Create mapping
            tag2id = {label: i for i, label in enumerate(self.label_list)}
            
            formatted = {"tokens": [], "ner_tags": []}
            for item in raw_data:
                tokens = [word["word"] for word in item["tags"]]
                tags = [tag2id[word["tag"]] for word in item["tags"]]
                formatted["tokens"].append(tokens)
                formatted["ner_tags"].append(tags)
                
            return Dataset.from_dict(formatted)
            
        except Exception as e:
            logger.error(f"Data loading failed: {str(e)}")
            raise
 
    def train(self) -> None:
        """Execute full training pipeline"""
        try:
            # 1. Prepare data
            dataset = self.load_data()
            tokenizer = AutoTokenizer.from_pretrained(self.model_config["bert_model"])
            
            # 2. Initialize model with proper label handling
            model = AutoModelForTokenClassification.from_pretrained(
                self.model_config["bert_model"],
                num_labels=len(self.label_list),
                id2label={i: label for i, label in enumerate(self.label_list)},
                label2id={label: i for i, label in enumerate(self.label_list)},
                ignore_mismatched_sizes=True  # Allows different label counts
            )
            
            # 3. Tokenize and align
            def tokenize_and_align(examples):
                tokenized_inputs = tokenizer(
                    examples["tokens"],
                    truncation=True,
                    is_split_into_words=True,
                    padding="max_length",
                    max_length=128
                )
                
                labels = []
                for i, label_seq in enumerate(examples["ner_tags"]):
                    word_ids = tokenized_inputs.word_ids(batch_index=i)
                    previous_word_idx = None
                    label_ids = []
                    for word_idx in word_ids:
                        if word_idx is None:
                            label_ids.append(-100)
                        elif word_idx != previous_word_idx:
                            label_ids.append(label_seq[word_idx])
                        else:
                            label_ids.append(-100)
                        previous_word_idx = word_idx
                    labels.append(label_ids)
                
                tokenized_inputs["labels"] = labels
                return tokenized_inputs
            
            tokenized_dataset = dataset.map(
                tokenize_and_align,
                batched=True,
                remove_columns=dataset.column_names
            )

            # 4. Configure training
            training_args = TrainingArguments(
                output_dir=str(self.output_dir),
                evaluation_strategy="no",
                learning_rate=2e-5,
                per_device_train_batch_size=8,  # Reduced if memory issues
                num_train_epochs=3,
                weight_decay=0.01,
                save_strategy="epoch",
                logging_dir=str(self.output_dir / "logs"),
                logging_steps=50
            )

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset,
                tokenizer=tokenizer,
                data_collator=DataCollatorForTokenClassification(tokenizer)
            )

            logger.info("Starting BERT NER training...")
            trainer.train()
            trainer.save_model(str(self.output_dir))
            logger.info(f"Model saved to {self.output_dir}")

        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise
                