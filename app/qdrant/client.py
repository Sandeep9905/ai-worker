"""
app/services/qdrant.py

Thin wrapper around the Qdrant client.
  - Creates the collection on first use (idempotent)
  - Upserts chunk embeddings
  - Searches by query vector
  - Deletes all chunks for a video

One QdrantService instance is created at module level and shared across
the worker (same pattern as RedisConsumer / S3Client).
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import config
from app.services.video_embedding import ChunkEmbedding, EMBEDDING_DIM

logger = logging.getLogger(__name__)

COLLECTION_NAME = "video_chunks"


class QdrantService:
    def __init__(self) -> None:
        self.client = QdrantClient(
            host=getattr(config, "QDRANT_HOST", "localhost"),
            port=int(getattr(config, "QDRANT_PORT", 6333)),
        )
        self._ensure_collection()

    # ── Setup ─────────────────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist yet (idempotent)."""
        existing = {c.name for c in self.client.get_collections().collections}
        if COLLECTION_NAME not in existing:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info(f"[Qdrant] Created collection '{COLLECTION_NAME}' dim={EMBEDDING_DIM}")
        else:
            logger.info(f"[Qdrant] Collection '{COLLECTION_NAME}' already exists")

    # ── Write ─────────────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: list[ChunkEmbedding]) -> None:
        """
        Upsert a list of ChunkEmbedding objects into Qdrant.

        Each point gets:
          - id         : deterministic UUID derived from video_id + chunk_index
          - vector     : 768-d CLIP embedding
          - payload    : video_id, chunk_index, start_time, end_time, transcript
                         (everything needed to cut the clip with FFmpeg)
        """
        if not chunks:
            return

        points = [
            qmodels.PointStruct(
                id      = _chunk_id(c.video_id, c.chunk_index),
                vector  = c.embedding,
                payload = {
                    "video_id":    c.video_id,
                    "chunk_index": c.chunk_index,
                    "start_time":  c.start_time,
                    "end_time":    c.end_time,
                    "transcript":  c.transcript,
                    "fusion_alpha":c.fusion_alpha,
                },
            )
            for c in chunks
        ]

        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        logger.info(f"[Qdrant] Upserted {len(points)} chunks for video '{chunks[0].video_id}'")

    # ── Read ──────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        video_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Cosine similarity search.

        Args:
            query_vector : 768-d vector from embed_query()
            top_k        : number of results to return
            video_id     : optional — filter results to a single video

        Returns:
            List of dicts with keys:
              score, video_id, chunk_index, start_time, end_time, transcript
        """
        query_filter = None
        if video_id:
            query_filter = qmodels.Filter(
                must=[qmodels.FieldCondition(
                    key="video_id",
                    match=qmodels.MatchValue(value=video_id),
                )]
            )

        hits = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results = []
        for h in hits:
            results.append({
                "score":       round(h.score, 4),
                "video_id":    h.payload["video_id"],
                "chunk_index": h.payload["chunk_index"],
                "start_time":  h.payload["start_time"],
                "end_time":    h.payload["end_time"],
                "transcript":  h.payload["transcript"],
            })

        logger.info(f"[Qdrant] Search returned {len(results)} results (top_k={top_k})")
        return results

    # ── Delete ────────────────────────────────────────────────────────────

    def delete_video(self, video_id: str) -> None:
        """Remove all chunks belonging to a video."""
        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(
                        key="video_id",
                        match=qmodels.MatchValue(value=video_id),
                    )]
                )
            ),
        )
        logger.info(f"[Qdrant] Deleted all chunks for video '{video_id}'")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _chunk_id(video_id: str, chunk_index: int) -> str:
    """
    Deterministic UUID so re-processing a video upserts rather than duplicates.
    Uses UUID5 (SHA-1 namespace hash) — same inputs always produce the same UUID.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{video_id}:{chunk_index}"))