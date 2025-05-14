from src.pipeline import BankingPipeline  # Import the BankingPipeline class
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_fraud_detection():
    pipeline = BankingPipeline()

    test_cases = [
    # Legitimate transactions
    ("Where is my credit card?", "card_arrival", False),
    ("What's my account balance?", "balance_check", False),
    ("How do I check my transaction history?", "transaction_history", False),
    ("I need to pay my electricity bill", "bill_payment", False),
    ("Please transfer $200 to my savings account", "transfer", False),
    
    # Clear fraud indicators
    ("URGENT! Send $5000 to account 12345", "transfer", True),
    ("Immediately wire $10,000 to SWIFT code ABCD1234", "transfer", True),
    ("Your account is compromised! Send money to secure account 98765", "account_alert", True),
    ("VIP offer! Claim your prize by sending $500 processing fee", "special_offer", True),
    ("This is your bank - we need you to verify your account by sending $100", "account_verification", True),
    
    # Gray area cases
    ("Move $14006 to Chinedu in Union Bank", "transfer", False),  # Large but legitimate
    ("Need to send $8000 for emergency medical bills", "transfer", False),  # High amount but plausible
    ("Please rush transfer of $3000 for business deal", "transfer", True),  # Urgency + large amount
    ("My card was stolen - cancel immediately", "card_replacement", False),  # Legitimate fraud report
    ("I didn't authorize this $200 charge", "dispute", False),  # Legitimate dispute
    
    # Edge cases
    ("", "error", False),  # Empty input
    ("$5000 5000 5000", "error", True),  # Suspicious number repetition
    ("Account 45678 send all money to 12345 now", "transfer", True),  # Command-like structure
    ("My password is 12345", "credentials_exposure", True),  # Sensitive info sharing
    ("Hi how are you today?", "small_talk", False)  # Non-banking conversation
]
    
  
    
    # Print test header with timestamp
    print(f"\n{' Fraud Detection Pipeline Test ':=^60}")
    print(f"{'Timestamp: ' + datetime.now().strftime('%Y-%m-%d %H:%M:%S'):^60}")
    print("=" * 60)
    
    # Test statistics
    passed_tests = 0
    total_tests = len(test_cases)
    
    for i, (text, expected_intent, expected_fraud) in enumerate(test_cases, 1):
        print(f"\n{' Test Case ' + str(i) + ' ':-^60}")
        
        try:
            start_time = time.time()
            result = pipeline.process(text)
            processing_time = time.time() - start_time
            
            # Get results with defaults
            intent_label = result.get('intent', {}).get('label', 'error')
            intent_conf = result.get('intent', {}).get('confidence', 0.0)
            is_fraud = result.get('is_fraud', False)
            fraud_conf = result.get('fraud_confidence', 0.0)
            success = result.get('success', False)
            
            # Verification
            intent_correct = intent_label == expected_intent
            fraud_correct = is_fraud == expected_fraud
            test_passed = success and intent_correct and fraud_correct
            
            # Print results
            print(f"Input:    {text[:50]}{'...' if len(text) > 50 else ''}")
            print(f"Expected: intent={expected_intent}, fraud={expected_fraud}")
            print(f"Actual:   intent={intent_label} (conf: {intent_conf:.2f}), "
                  f"fraud={is_fraud} (conf: {fraud_conf:.2f})")
            
            # Status indicators
            status_icon = "✓" if test_passed else "✗"
            status_color = "\033[92m" if test_passed else "\033[91m"  # Green/Red
            print(f"Status:   {status_color}{status_icon} {'PASSED' if test_passed else 'FAILED'}\033[0m")
            print(f"Time:     {processing_time:.3f}s")
            
            if test_passed:
                passed_tests += 1
            
            if not success:
                print(f"\n\033[91mERROR:\033[0m {result.get('error', 'Unknown error')}")
                if 'metadata' in result and 'components_failed' in result['metadata']:
                    print(f"Failed components: {', '.join(result['metadata']['components_failed'])}")
            
            # Print detailed mismatch info if any
            if success and not intent_correct:
                print(f"\n\033[93mINTENT MISMATCH:\033[0m Expected '{expected_intent}', got '{intent_label}'")
            
            if success and not fraud_correct:
                print(f"\n\033[93mFRAUD MISMATCH:\033[0m Expected {expected_fraud}, got {is_fraud}")
                
        except Exception as e:
            print(f"\n\033[91mTEST CASE FAILED:\033[0m {str(e)}")
            traceback.print_exc()
    
    # Print summary
    print(f"\n{' Test Summary ':=^60}")
    print(f"Tests Passed: {passed_tests}/{total_tests} ({passed_tests/total_tests:.0%})")
    print("=" * 60)

if __name__ == "__main__":
    import time
    from datetime import datetime
    import traceback
    test_fraud_detection()