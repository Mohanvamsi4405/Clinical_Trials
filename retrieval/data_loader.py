import os
import json
import re
from typing import List, Dict, Any
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()

def clean_list(value):
    """Forces value into a list of strings."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        # Check if it looks like a stringified list "['a', 'b']"
        if value.strip().startswith("[") and value.strip().endswith("]"):
            try:
                # Fix single quotes to double quotes for JSON
                fixed = value.replace("'", '"')
                return json.loads(fixed)
            except:
                pass
        return [value]
    return []

def extract_criteria_from_text(full_text):
    """Splits a large text block into Inclusion and Exclusion lists."""
    if not full_text: return ["No inclusion criteria found."], ["No exclusion criteria found."]
    
    text_lower = full_text.lower()
    # Use specific headers found in your data
    inc_idx = text_lower.find("inclusion criteria")
    exc_idx = text_lower.find("exclusion criteria")
    
    inc_text, exc_text = "", ""
    
    # Slicing logic based on headers
    if inc_idx != -1:
        if exc_idx != -1 and exc_idx > inc_idx:
            inc_text = full_text[inc_idx:exc_idx]
            exc_text = full_text[exc_idx:]
        else:
            inc_text = full_text[inc_idx:]
    elif exc_idx != -1:
        exc_text = full_text[exc_idx:]
    else:
        # Fallback: Assume entire text is inclusion if no headers found
        inc_text = full_text
        
    # Split by newlines and filter junk (short lines, headers)
    # We strip the header line itself ("Inclusion Criteria:") so it doesn't become a bullet point
    inc_list = [line.strip() for line in inc_text.split('\n') 
                if len(line.strip()) > 5 and "inclusion criteria" not in line.lower()]
    exc_list = [line.strip() for line in exc_text.split('\n') 
                if len(line.strip()) > 5 and "exclusion criteria" not in line.lower()]
    
    # Ensure we don't return empty lists if text was found but splitting failed
    if not inc_list and inc_text: inc_list = [inc_text[:1000] + "..."]
    if not exc_list and exc_text: exc_list = [exc_text[:1000] + "..."]

    if not inc_list: inc_list = ["No inclusion criteria found."]
    if not exc_list: exc_list = ["No exclusion criteria found."]

    return inc_list, exc_list

def batch_fetch_trial_details(trial_ids: List[str]) -> Dict[str, Any]:
    if not trial_ids: return {}

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))
    
    try:
        response = index.fetch(ids=trial_ids)
    except Exception as e:
        print(f"❌ Fetch Error: {e}")
        return {}

    cleaned_data = {}
    
    for vector_id, vector_data in response.vectors.items():
        meta = vector_data.metadata or {}
        
        # --- 1. Title & Demographics ---
        title = meta.get("briefTitle") or meta.get("brief_title") or meta.get("title") or meta.get("officialTitle") or "Unknown"
        sex = meta.get("sex") or meta.get("gender") or "ALL"
        min_age = meta.get("minimumAge") or meta.get("min_age") or "N/A"
        healthy = meta.get("healthyVolunteers") or meta.get("healthy_volunteers") or False
        summary = meta.get("briefSummary") or meta.get("brief_summary") or meta.get("summary") or ""

        # --- 2. Criteria Extraction (Targeting your data format) ---
        inc_criteria = []
        exc_criteria = []
        
        # Your data stores eligibility in 'eligibilityModule' as a JSON string
        elig_mod = meta.get("eligibilityModule")
        raw_criteria_text = ""

        if elig_mod:
            # Case A: It's a JSON string '{"eligibilityCriteria": "Inclusion..."}'
            if isinstance(elig_mod, str):
                try:
                    elig_dict = json.loads(elig_mod)
                    raw_criteria_text = elig_dict.get("eligibilityCriteria", "")
                except:
                    # Case B: It's just raw text
                    raw_criteria_text = elig_mod 
            # Case C: It's already a dict
            elif isinstance(elig_mod, dict):
                raw_criteria_text = elig_mod.get("eligibilityCriteria", "")

        # If we found text in eligibilityModule, split it
        if raw_criteria_text:
            inc_criteria, exc_criteria = extract_criteria_from_text(raw_criteria_text)
        else:
            # Case D: Fallback to standard list keys if 'eligibilityModule' is missing
            inc_criteria = clean_list(meta.get("InclusionCriteria", []))
            exc_criteria = clean_list(meta.get("ExclusionCriteria", []))

        # Final safety check
        if not inc_criteria: inc_criteria = ["No inclusion criteria found."]
        if not exc_criteria: exc_criteria = ["No exclusion criteria found."]

        cleaned_data[vector_id] = {
            "id": vector_id,
            "title": title,
            "summary": summary,
            "sex": sex,
            "min_age": min_age,
            "healthy": healthy,
            "InclusionCriteria": inc_criteria,
            "ExclusionCriteria": exc_criteria
        }
        
    return cleaned_data