"""
service.py — Dockerized cross-encoder reranker microservice.
Wraps sentence-transformers CrossEncoder for BAAI/bge-reranker-base.
"""

from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder
import torch
import os

app = FastAPI(title="Reranker Microservice", version="1.0.0")

MODEL_NAME = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

# Load model onto GPU if available, else CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading reranker model '{MODEL_NAME}' on {device}...")
model = CrossEncoder(MODEL_NAME, device=device)
print("Reranker model loaded successfully.")


class Candidate(BaseModel):
    child_id: str
    text: str


class RerankRequest(BaseModel):
    query: str
    candidates: List[Candidate]
    top_k: int = 5


class RerankResult(BaseModel):
    child_id: str
    score: float
    text: str


class RerankResponse(BaseModel):
    ranked: List[RerankResult]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME, "device": device}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    if not req.candidates:
        return RerankResponse(ranked=[])

    pairs = [[req.query, cand.text] for cand in req.candidates]
    try:
        scores = model.predict(pairs)
        # Handle scalar output for single pair
        if hasattr(scores, "tolist"):
            score_list = scores.tolist()
        elif isinstance(scores, (list, tuple)):
            score_list = list(scores)
        else:
            score_list = [float(scores)]

        results = [
            RerankResult(child_id=cand.child_id, score=float(score), text=cand.text)
            for cand, score in zip(req.candidates, score_list)
        ]

        # Sort descending by score
        results.sort(key=lambda x: x.score, reverse=True)
        return RerankResponse(ranked=results[: req.top_k])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranking error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
