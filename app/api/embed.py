"""
app/api/embed.py

Thin FastAPI endpoint — exposes CLIP query embedding for the Go API gateway.
This is the ONLY thing Go calls Python for. Qdrant is queried by Go directly.

POST /internal/embed
  { "query": "person writing on whiteboard" }
  → { "embedding": [0.023, -0.18, ...] }   # 768 floats, L2-normalised
"""

import sys
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import logging

# Setup path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.video_embedding import embed_query, _ModelRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Worker Embed API")


class EmbedRequest(BaseModel):
    query: str = Field(..., min_length=1)


class EmbedResponse(BaseModel):
    embedding: list[float]


@app.on_event("startup")
def warmup():
    """Pre-load CLIP so the first real request isn't slow."""
    logger.info("⏳ Warming up CLIP model...")
    try:
        _ModelRegistry.get()
        logger.info("✅ CLIP model ready")
    except Exception as e:
        logger.error(f"❌ Model warm-up failed: {e}")


@app.post("/internal/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    """Embed a text query using CLIP and return L2-normalized embedding."""
    try:
        logger.info(f"📝 Embedding query: {req.query[:50]}...")
        vec = embed_query(req.query)
        logger.info(f"✅ Embedding complete: dim={len(vec)}")
        return EmbedResponse(embedding=vec.tolist())
    except Exception as e:
        logger.error(f"❌ Embedding error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
