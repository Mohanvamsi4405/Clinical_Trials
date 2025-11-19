import os
import json
import torch
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = "retrieval_output"
OUTPUT_FILE = "step2_retrieval_scores.json"

class HybridRetriever:
    def __init__(self, bm25_params_path="bm25_params.json"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚙️  Initializing Retriever on {self.device}...")

        # Pinecone Init
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = self.pc.Index(os.getenv("PINECONE_INDEX_NAME"))

        # Models
        self.tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(self.device)
        
        self.bm25 = BM25Encoder.default()
        if os.path.exists(bm25_params_path):
            self.bm25.load(bm25_params_path)
        else:
            print("⚠️ Warning: Using default BM25 (Run build_bm25.py for better results)")

    def encode_dense(self, text):
        with torch.no_grad():
            encoded = self.tokenizer([text], truncation=True, padding=True, return_tensors='pt', max_length=256).to(self.device)
            return self.model(**encoded).last_hidden_state[:, 0, :].cpu().tolist()[0]

    def search(self, summary, conditions, k=50, alpha=0.3):
        print("🔍 Step 2: Performing Hybrid Search...")
        query_text = f"{summary} {' '.join(conditions)}"
        
        # Vectors
        dense_vec = self.encode_dense(query_text)
        sparse_vec = self.bm25.encode_queries(query_text)
        
        # Scale
        scaled_dense = [v * alpha for v in dense_vec]
        scaled_sparse = {
            'indices': sparse_vec['indices'],
            'values': [v * (1 - alpha) for v in sparse_vec['values']]
        }

        # Search
        results = self.index.query(
            vector=scaled_dense,
            sparse_vector=scaled_sparse,
            top_k=k,
            include_metadata=True
        )

        # Format & Save
        formatted_results = []
        for match in results['matches']:
            meta = match.get('metadata', {})
            
            # Robust Title Extraction (Priority: brief_title -> title -> official_title)
            title = (meta.get('brief_title') or 
                     meta.get('title') or 
                     meta.get('official_title') or 
                     "Unknown Title")

            formatted_results.append({
                "id": match['id'],
                "initial_retrieval_score": match['score'],
                "title": title,
                # Return full metadata instead of just summary
                "metadata": meta 
            })
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, OUTPUT_FILE), "w") as f:
            json.dump(formatted_results, f, indent=4)
            
        return formatted_results