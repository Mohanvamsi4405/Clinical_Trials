import uvicorn
import asyncio
import json
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

# --- IMPORTS ---
# Ensure these modules exist in your 'retrieval' folder
from retrieval.pinecone_search import HybridRetriever
from retrieval.sum_key_generator import process_and_save_patient_data
from retrieval.data_loader import batch_fetch_trial_details
from retrieval.matcher import perform_deep_match
from retrieval.ranker import calculate_aggregate_score 

# --- CONFIG ---
OUTPUT_DIR = "retrieval_output"
MODELS = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Server Starting...")
    try:
        # Initialize the expensive model only once on startup
        MODELS["retriever"] = HybridRetriever()
        print("✅ Retriever Ready")
    except Exception as e:
        print(f"❌ Retriever Init Error: {e}")
    yield
    MODELS.clear()
    print("🛑 Server Shutting Down")

app = FastAPI(title="TrialGPT Backend", lifespan=lifespan)

# ============================================================
# 🏠 HOME / HEALTH CHECK ROUTE (New)
# ============================================================
@app.get("/")
async def root():
    
    return "Hello Doctor! TrialGPT Backend is running."
    

class RequestPayload(BaseModel):
    text: str
    top_k: int = 10

# ============================================================
# 🚀 MAIN PROCESS ENDPOINT
# ============================================================
@app.post("/api/process")
async def process_pipeline(payload: RequestPayload):
    retriever = MODELS.get("retriever")
    if not retriever:  
        raise HTTPException(status_code=500, detail="Retriever not ready")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved_files = []

    # ============================================================
    # 1️⃣ SUMMARIZATION
    # ============================================================
    print("1️⃣  Summarization...")
    try:
        gen_data = process_and_save_patient_data(payload.text)
        summary = gen_data.get("summary", "")
        keywords = gen_data.get("conditions", [])
        if not summary: raise ValueError("Empty summary.")
        saved_files.append("step1_summary.json")
    except Exception as e:
        print(f"❌ Step 1 Error: {e}")
        raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")

    # ============================================================
    # 2️⃣ RETRIEVAL
    # ============================================================
    print(f"2️⃣  Retrieval (Target: {payload.top_k})...")
    try:
        search_hits = retriever.search(summary, keywords, k=payload.top_k)
        
        retrieval_score_map = {h["id"]: h.get("initial_retrieval_score") or h.get("score", 0) for h in search_hits}
        candidate_ids = [h["id"] for h in search_hits]
        
        if not candidate_ids:
            return {"status": "success", "message": "No trials found.", "results": []}

        with open(os.path.join(OUTPUT_DIR, "step2_retrieval_scores.json"), "w") as f:
            json.dump(search_hits, f, indent=4)
        saved_files.append("step2_retrieval_scores.json")

    except Exception as e:
        print(f"❌ Step 2 Error: {e}")
        raise HTTPException(status_code=500, detail="Search failed.")

    # ============================================================
    # 3️⃣ METADATA
    # ============================================================
    print(f"3️⃣  Fetching Metadata for {len(candidate_ids)} trials...")
    try:
        trials_map = batch_fetch_trial_details(candidate_ids)
        trials_to_process = list(trials_map.values())
    except Exception as e:
        print(f"❌ Step 3 Error: {e}")
        raise HTTPException(status_code=500, detail="Metadata fetch failed.")

    # ============================================================
    # 4️⃣ MATCHING
    # ============================================================
    print(f"4️⃣  Deep Matching on {len(trials_to_process)} trials...")
    try:
        match_tasks = [perform_deep_match(payload.text, t) for t in trials_to_process]
        match_results = await asyncio.gather(*match_tasks)
    except Exception as e:
        print(f"❌ Step 4 Error: {e}")
        raise HTTPException(status_code=500, detail="Deep matching failed.")

    # ============================================================
    # 5️⃣ RANKING
    # ============================================================
    print("5️⃣  Ranking...")
    full_ranked_list = []
    
    for match in match_results:
        score_data = calculate_aggregate_score(match)
        # Merge initial score
        score_data["initial_retrieval_score"] = retrieval_score_map.get(score_data["trial_id"], 0)
        full_ranked_list.append(score_data)
    
    # Sort Descending by Aggregate Score
    full_ranked_list.sort(key=lambda x: x["aggregate_score"], reverse=True)

    # Save details
    step3_path = os.path.join(OUTPUT_DIR, "step3_final_results.json")
    with open(step3_path, "w") as f:
        json.dump(full_ranked_list, f, indent=4)
    saved_files.append("step3_final_results.json")

    # ============================================================
    # 6️⃣ CLEAN RESPONSE (With Detailed Criteria Breakdown)
    # ============================================================
    clean_results = []
    for rank, item in enumerate(full_ranked_list, 1):
        # Extract raw details from the ranker object
        raw_details = item.get("details", {})
        
        clean_results.append({
            # "rank": rank,
            "trial_id": item["trial_id"],
            "title": item["title"],
            "summary": item.get("summary", "N/A"),
            "Final_Eligibility_Status": item["eligibility_status"],
            "Clinical_Trial_Matching_Score": item["aggregate_score"],
            "Hybrid_Search_Score": item["initial_retrieval_score"],
            "Clinical_Trial_Matching_Summary": item.get("llm_feedback", {}).get("reasoning", ""),
            
            # --- DETAILED BREAKDOWN ---
            # This contains { "1": ["Reason", [], "Label"], ... }
            "inclusion_criteria_details": raw_details.get("inclusion_analysis", {}),
            "exclusion_criteria_details": raw_details.get("exclusion_analysis", {}),
            
            "url": f"https://clinicaltrials.gov/study/{item['trial_id']}"
        })

    print(f"✅ Returning {len(clean_results)} processed trials.")

    return {
        "status": "success",
        "patient_summary": summary,
        # "output_files": saved_files,
        "results": clean_results
    }

if __name__ == "__main__":
    # host="0.0.0.0" is required for deployment (Render/AWS/Docker)
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
