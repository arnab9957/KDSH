import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

# Load env vars
load_dotenv()

# Check key
api_key = os.getenv("GEMINI_API_KEY")
print(f"GEMINI_API_KEY present: {bool(api_key)}")

if not api_key:
    print("!!! MISSING GEMINI_API_KEY - Skipping actual API calls")
    exit(1)

genai.configure(api_key=api_key)

print("\n--- Listing Available Models ---")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"Error listing models: {e}")

try:
    print("\n--- Testing Extraction ---")
    from src.extraction.extractor import extract_segment_facts
    # Test with a known model if list_models reveals one, but for now keeping defaults to see errors
    segment = {"text": "Alice walked into the room, looking tired but determined.", "segment_id": 1}
    facts = extract_segment_facts(segment, ["Alice"])
    print("Facts extracted:", json.dumps(facts, indent=2))
    
    # ... (rest of the script is less relevant if extraction fails, but let's keep checks minimal for now)

except Exception as e:
    print(f"\nFAILURE: {e}")
    import traceback
    traceback.print_exc()
