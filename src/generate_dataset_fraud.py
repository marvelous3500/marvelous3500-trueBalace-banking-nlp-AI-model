import csv
import random
from pathlib import Path
import time

# Configuration
DATASET_FILE = "data/fraud_dataset_large.csv"
TOTAL_RECORDS = 5_000_000  # 5 million records
FRAUD_RATIO = 0.7  # 70% fraud cases
CHUNK_SIZE = 100_000  # Records per batch to manage memory

# Expanded templates
fraud_templates = [
    "URGENT: Send ${amount} to {account} to secure your account",
    "Your account was hacked. Transfer ${amount} to restore access",
    "Verify your identity by sending ${amount} to {account}",
    "Official notice: ${amount} required to prevent account closure",
    "Bank security alert: Move ${amount} to temporary account {account}",
    "Your funds are at risk. Transfer ${amount} immediately to {account}",
    "System upgrade requires ${amount} confirmation payment to {account}",
    "Tax refund processing: Send ${amount} to {account} to release funds",
    "Account verification failed. Deposit ${amount} to {account}",
    "Fraud detected. Secure your account by moving ${amount} to {account}"
]

legit_templates = [
    "Deposit of ${amount} to account {account}",
    "Transfer ${amount} to {recipient} for {purpose}",
    "ATM withdrawal of ${amount} at {location}",
    "Credit card payment of ${amount} completed",
    "Mobile check deposit for ${amount} cleared",
    "Online purchase at {merchant} for ${amount}",
    "Utility bill payment of ${amount} to {provider}",
    "Salary deposit of ${amount} from {employer}",
    "Loan repayment of ${amount} processed",
    "Interest payment of ${amount} received"
]

# Expanded data options
amounts = [str(x) for x in [*range(10, 100, 5), *range(100, 1000, 50), *range(1000, 10000, 500)]]
recipients = ["John Smith", "Jane Doe", "Acme Corp", "Family Trust", "Rent Payment"]
purposes = ["rent", "utilities", "loan payment", "gift", "services"]
locations = ["Main Branch", "Downtown ATM", "Airport Terminal", "Shopping Mall", "Gas Station"]
merchants = ["Amazon", "Walmart", "Target", "Best Buy", "Starbucks", "Whole Foods"]
providers = ["Electric Co", "Water Dept", "Internet Provider", "Phone Company"]
employers = ["Tech Corp", "Global Inc", "Services LLC", "Consulting Group"]

def generate_record(is_fraud):
    amount = random.choice(amounts)
    account = ''.join(random.choices('0123456789', k=8))
    
    if is_fraud:
        text = random.choice(fraud_templates)
        text = text.replace("{amount}", amount).replace("{account}", account)
    else:
        text = random.choice(legit_templates)
        text = text.replace("{amount}", amount)
        text = text.replace("{account}", account)
        text = text.replace("{recipient}", random.choice(recipients))
        text = text.replace("{purpose}", random.choice(purposes))
        text = text.replace("{location}", random.choice(locations))
        text = text.replace("{merchant}", random.choice(merchants))
        text = text.replace("{provider}", random.choice(providers))
        text = text.replace("{employer}", random.choice(employers))
    
    return (text, int(is_fraud))

def count_existing_records():
    """Count existing records without loading full file"""
    if not Path(DATASET_FILE).exists():
        return 0
    
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # Subtract header

def generate_data_chunk(size, fraud_ratio):
    """Generate a chunk of records"""
    fraud_count = int(size * fraud_ratio)
    legit_count = size - fraud_count
    
    records = [generate_record(1) for _ in range(fraud_count)]
    records += [generate_record(0) for _ in range(legit_count)]
    random.shuffle(records)
    
    return records

def main():
    start_time = time.time()
    existing_records = count_existing_records()
    remaining_records = max(0, TOTAL_RECORDS - existing_records)
    
    print(f"Existing records: {existing_records:,}")
    print(f"Remaining to generate: {remaining_records:,}")
    
    if remaining_records == 0:
        print("Dataset already complete")
        return
    
    # Prepare file (create new or append)
    mode = "a" if existing_records > 0 else "w"
    with open(DATASET_FILE, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Write header if new file
        if mode == "w":
            writer.writerow(["Text", "isFraud"])
        
        # Generate in chunks to manage memory
        chunks = (remaining_records // CHUNK_SIZE) + 1
        for i in range(chunks):
            chunk_size = min(CHUNK_SIZE, remaining_records - i * CHUNK_SIZE)
            if chunk_size <= 0:
                break
                
            print(f"Generating chunk {i+1}/{chunks} ({chunk_size:,} records)...")
            records = generate_data_chunk(chunk_size, FRAUD_RATIO)
            writer.writerows(records)
            
            # Progress tracking
            completed = existing_records + (i+1)*CHUNK_SIZE
            print(f"Progress: {min(completed, TOTAL_RECORDS):,}/{TOTAL_RECORDS:,} records")
    
    # Verification
    final_count = count_existing_records()
    elapsed = time.time() - start_time
    print(f"\nDataset generation complete")
    print(f"Total records: {final_count:,}")
    print(f"Time elapsed: {elapsed:.2f} seconds")
    print(f"Records per second: {remaining_records/elapsed:,.0f}")

if __name__ == "__main__":
    main()