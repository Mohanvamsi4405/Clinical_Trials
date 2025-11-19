import json

# --- LOGIC FROM YOUR SNIPPET ---
eps = 1e-9

def get_matching_score(matching):
    """Calculates the programmatic score based on criteria labels."""
    # count only the valid ones
    included = 0
    not_inc = 0
    na_inc = 0
    no_info_inc = 0

    excluded = 0
    not_exc = 0
    na_exc = 0
    no_info_exc = 0
    
    # 1. Count Inclusions
    # The matcher returns dicts like { "1": ["reason", [], "label"] }
    for criteria, info in matching.get("inclusion_analysis", {}).items():
        if not isinstance(info, list) or len(info) < 3:
            continue
        
        label = str(info[2]).lower() # Ensure string comparison

        if label == "included":
            included += 1   
        elif label == "not included":
            not_inc += 1
        elif label == "not applicable":
            na_inc += 1
        elif label == "not enough information":
            no_info_inc += 1
    
    # 2. Count Exclusions
    for criteria, info in matching.get("exclusion_analysis", {}).items():
        if not isinstance(info, list) or len(info) < 3:
            continue

        label = str(info[2]).lower()

        if label == "excluded":
            excluded += 1   
        elif label == "not excluded":
            not_exc += 1
        elif label == "not applicable":
            na_exc += 1
        elif label == "not enough information":
            no_info_exc += 1

    # 3. Calculate Score
    score = 0
    # Base score: ratio of Included to (Total Inclusions)
    score += included / (included + not_inc + no_info_inc + eps)
    
    # Hard Penalties
    if not_inc > 0:
        score -= 1
    
    if excluded > 0:
        score -= 1
    
    return score 

def get_agg_score(assessment):
    """Calculates score from LLM Aggregation (R and E)."""
    try:
        rel_score = float(assessment.get("relevance_score_R", 0))
        eli_score = float(assessment.get("eligibility_score_E", 0))
    except:
        rel_score = 0
        eli_score = 0
    
    score = (rel_score + eli_score) / 100
    return score 

# --- MAIN EXPORTED FUNCTION ---
def calculate_aggregate_score(match_data):
    """
    Orchestrates the scoring using the two helper functions above.
    """
    # 1. Get Matching Score (Programmatic)
    match_score = get_matching_score(match_data)
    
    # 2. Get Aggregation Score (LLM)
    # This comes from the "llm_aggregation" key we added in matcher.py
    llm_agg_data = match_data.get("llm_aggregation", {})
    agg_score = get_agg_score(llm_agg_data)
    
    # 3. Final Sum
    final_score = match_score + agg_score
    
    # Determine Status Label for UI
    if match_score <= -1:
        status = "Excluded / Ineligible"
    elif final_score > 0.5:
        status = "Eligible"
    else:
        status = "Uncertain"

    return {
        "trial_id": match_data["trial_id"],
        "title": match_data["title"],
        "summary": match_data["trial_info"].get("summary", ""),
        "aggregate_score": final_score,
        "eligibility_status": status,
        "breakdown": {
            "matching_score_component": match_score,
            "aggregation_score_component": agg_score
        },
        "llm_feedback": llm_agg_data, # Contains R/E scores and reasoning
        "details": match_data
    }