import json
import asyncio
import os
import base64
import sys
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# --- AUTHENTICATION ---
username = os.getenv('API_USER') 
password = os.getenv('API_PASS')

headers = {"Content-Type": "application/json"}
if username and password:
    credentials = f"{username}:{password}"
    encoded_credentials = base64.b64encode(credentials.encode('utf-8')).decode('utf-8')
    headers["Authorization"] = f"Basic {encoded_credentials}"

# Initialize Async Client
aclient = AsyncOpenAI(
    base_url="https://ada-discovery.wellytics.health/api2/",
    default_headers=headers,
    api_key="placeholder_key"
)

def format_list(items):
    if not items: return "None listed."
    clean_items = []
    for x in items:
        if isinstance(x, str): clean_items.append(x)
        elif isinstance(x, list): clean_items.append(" ".join(map(str, x)))
    return "\n".join([f"{i+1}. {x}" for i, x in enumerate(clean_items)])

# --- STEP 1: CRITERIA MATCHING ---
async def analyze_criteria(patient, criteria_list, c_type, demo):
    if not criteria_list or criteria_list == ["No inclusion criteria found."]: 
        return {}
    
    # We use double curly braces {{ }} to escape them in the f-string for JSON output format
    prompt = f"""
    Evaluate Patient vs Trial {c_type}.
    Constraints: Sex {demo['sex']}, Min Age {demo['min_age']}, Healthy {demo['healthy']}
    
    Criteria List:
    {format_list(criteria_list)}
    
    Patient Note:
    {patient}
    
    Task: Label items using ONLY these exact labels:
    - "{'included' if c_type == 'inclusion' else 'excluded'}"
    - "{'not included' if c_type == 'inclusion' else 'not excluded'}"
    - "not enough information"

    Output JSON: {{ "1": ["reason", [], "label"], ... }}
    """
    
    try:
        res = await aclient.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": "JSON Output Only."}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(res.choices[0].message.content)
    except Exception as e:
        print(f"❌ Matcher Error ({c_type}): {e}")
        return {}

# --- STEP 2: AGGREGATION SCORING (R and E Scores) ---
async def generate_aggregation_score(patient, trial_info, matching_results):
    """
    Asks the LLM to assign Relevance (R) and Eligibility (E) scores based on the detailed matching.
    """
    # Prepare a summary of the matching findings
    inc_summary = json.dumps(matching_results.get('inclusion_analysis', {}))
    exc_summary = json.dumps(matching_results.get('exclusion_analysis', {}))

    prompt = f"""
    You are an expert clinical researcher. 
    Patient: {patient[:500]}...
    Trial: {trial_info.get('title')}
    
    Matching Results:
    Inclusion: {inc_summary}
    Exclusion: {exc_summary}
    
    Task: Assign two scores.
    1. relevance_score_R (0-100): How relevant is the trial topic to the patient?
    2. eligibility_score_E (-100 to 100): How eligible is the patient based on criteria? 
       (CRITICAL: If any exclusion is met or inclusion missed, this MUST be negative).
    
    Output JSON: {{ "relevance_score_R": float, "eligibility_score_E": float, "reasoning": string }}
    """

    try:
        res = await aclient.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": "JSON Output Only."}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(res.choices[0].message.content)
    except Exception:
        return {"relevance_score_R": 0, "eligibility_score_E": 0, "reasoning": "Error"}

# --- ORCHESTRATOR ---
async def perform_deep_match(patient_text, trial):
    demo = {
        "sex": trial.get("sex", "ALL"), 
        "min_age": trial.get("min_age", "N/A"), 
        "healthy": trial.get("healthy", False)
    }
    
    # 1. Run Criteria Matching
    inc_task = analyze_criteria(patient_text, trial.get("InclusionCriteria", []), "inclusion", demo)
    exc_task = analyze_criteria(patient_text, trial.get("ExclusionCriteria", []), "exclusion", demo)
    
    results = await asyncio.gather(inc_task, exc_task)
    
    match_data = {
        "trial_id": trial["id"],
        "title": trial["title"],
        "inclusion_analysis": results[0],
        "exclusion_analysis": results[1],
        "trial_info": trial
    }

    # 2. Run Aggregation (Needs the results of step 1)
    agg_result = await generate_aggregation_score(patient_text, trial, match_data)
    match_data["llm_aggregation"] = agg_result # Store for Ranker
    
    return match_data