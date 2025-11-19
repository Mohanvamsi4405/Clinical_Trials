import os
import json
import base64
import sys
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = "retrieval_output"
OUTPUT_FILE = "step1_summary.json"

# --- AUTHENTICATION (Using your Template) ---
username = os.getenv('API_USER') 
password = os.getenv('API_PASS')

if not username or not password:
    print("❌ Error: API_USER or API_PASS not found in .env file.", file=sys.stderr)
    # We don't exit here to prevent crashing the whole server, but step 1 will fail.
    encoded_credentials = ""
else:
    credentials = f"{username}:{password}"
    encoded_credentials = base64.b64encode(credentials.encode('utf-8')).decode('utf-8')

headers = {
    "Authorization": f"Basic {encoded_credentials}",
    "Content-Type": "application/json"
}

# Initialize Client with "placeholder_key" as requested
client = OpenAI(
    base_url="https://ada-discovery.wellytics.health/api2/",
    default_headers=headers,
    api_key="placeholder_key" 
)

OUTPUT_SCHEMA = {
    "properties": {
        "conditions": {"type": "array", "items": { "type": "string" }, "minItems": 5, "maxItems": 32},
        "summary": {"type": "string"}
    },
    "required": ["summary", "conditions"],
    "type": "object"
}

def process_and_save_patient_data(patient_text: str):
    print("🧠 Step 1: Generating Summary & Keywords...")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Summarize patient and extract keywords. Output JSON."},
                {"role": "user", "content": f"Patient:\n{patient_text}\n\nSchema:\n{json.dumps(OUTPUT_SCHEMA)}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.2
        )
        data = json.loads(response.choices[0].message.content)
        
        # Save Logic
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, OUTPUT_FILE), "w") as f:
            json.dump(data, f, indent=4)
            
        return data
    except Exception as e:
        print(f"❌ Step 1 Error: {e}")
        return {"summary": patient_text[:500], "conditions": []}