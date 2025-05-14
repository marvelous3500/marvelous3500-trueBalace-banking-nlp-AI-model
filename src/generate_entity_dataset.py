import json
import random
from faker import Faker
from copy import deepcopy
from datetime import datetime, timedelta
from typing import List, Dict, Any

fake = Faker()

# Configuration
NUM_EXAMPLES = 100  # Start with fewer examples for testing
OUTPUT_FILE = "data/banking_ner_generated.json"

def generate_iban() -> str:
    """Generate valid IBANs"""
    return fake.iban()

def generate_amount() -> str:
    """Generate random amounts with currency"""
    currencies = ["₦", "$", "€", "£"]  # Now includes Nigerian Naira
    return f"{random.choice(currencies)}{fake.random_int(min=10, max=1000000):,}"

def generate_date() -> str:
    """Generate transaction dates in DD/MM/YYYY format"""
    date = datetime.now() - timedelta(days=random.randint(0, 365))
    return date.strftime("%d/%m/%Y")

def generate_base_examples() -> List[Dict[str, Any]]:
    """Core set of example patterns with ALL required placeholders"""
    return [
        {
            "text": "Transfer {amount} to account {account_num}",
            "tags": [
                {"word": "Transfer", "tag": "B-TRANSACTION_TYPE"},
                {"word": "{amount}", "tag": "B-AMOUNT"},
                {"word": "to account", "tag": "O"},
                {"word": "{account_num}", "tag": "B-ACCOUNT_NUMBER"}
            ]
        },
        {
            "text": "Pay {amount} to {beneficiary} via {channel}",
            "tags": [
                {"word": "Pay", "tag": "B-TRANSACTION_TYPE"},
                {"word": "{amount}", "tag": "B-AMOUNT"},
                {"word": "to", "tag": "O"},
                {"word": "{beneficiary}", "tag": "B-BENEFICIARY"},
                {"word": "via", "tag": "O"},
                {"word": "{channel}", "tag": "B-CHANNEL"}
            ]
        }
    ]

def generate_variations(base_examples: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Generate n variations for each base example"""
    examples = []
    channels = ["mobile app", "internet banking", "ATM", "branch"]
    
    for template in base_examples:
        for _ in range(n):
            replacements = {
                "amount": generate_amount(),
                "account_num": str(fake.random_int(min=1000000000, max=9999999999)),
                "beneficiary": fake.name(),
                "channel": random.choice(channels),
                "date": generate_date()
            }
            
            # Create deep copy to avoid modifying the template
            example = deepcopy(template)
            
            # Replace in text
            try:
                example["text"] = example["text"].format(**replacements)
            except KeyError as e:
                print(f"Missing replacement for placeholder: {e}")
                continue
                
            # Replace in tags
            for tag in example["tags"]:
                if tag["word"].startswith("{") and tag["word"].endswith("}"):
                    placeholder = tag["word"][1:-1]
                    if placeholder in replacements:
                        tag["word"] = str(replacements[placeholder])
                    else:
                        print(f"Warning: No replacement for {tag['word']}")
                        tag["word"] = "MISSING_DATA"
            
            examples.append(example)
    
    return examples

if __name__ == "__main__":
    base_examples = generate_base_examples()
    all_examples = generate_variations(base_examples, NUM_EXAMPLES)
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(all_examples, f, indent=2)
    
    print(f"Successfully generated {len(all_examples)} examples in {OUTPUT_FILE}")