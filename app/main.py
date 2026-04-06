import os
import json
import uuid
import shutil
import logging
import sys
import threading
import tempfile
import time  # Add this import


sys.path.insert(0, str(os.path.dirname(os.path.dirname(__file__))))
from load_env import load_env
load_env()

from app.consumers.redis_consumer import RedisConsumer
from app.s3.client import S3Client
from app.config import config
from app.models.event import FramesReadyEvent, AIProcessEvent
from app.services.selector import select_best_frame
from app.services.enhancer import enhance_image
from app.services.bg_removal import remove_background
from app.services.professional_captions import (update_handle_video_effects)
from app.services.video_embedding import (
    embed_video,
    embed_query,
    ChunkEmbedding,
    EMBEDDING_DIM,
    _ModelRegistry,
    ALPHA, BETA, GAMMA, DELTA
)
from app.services.video_effects import (
    process_video_with_effects,
    get_available_caption_styles,
    get_available_video_styles,
)
from app.qdrant.client import QdrantService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

redis_consumer = RedisConsumer()
s3             = S3Client()
qdrant         = QdrantService()


# ── Thumbnail handler ─────────────────────────────────────────────────────────

def handle_frames_ready(data: str) -> None:
    event_data = json.loads(data)
    event      = FramesReadyEvent(event_data)

    if event.event_type != "frames_ready":
        logger.warning(f"⚠️  Ignoring event type: {event.event_type}")
        return

    logger.info(f"🧠 Processing frames for: {event.video_key}")
    temp_dir     = f"/tmp/{uuid.uuid4()}"
    local_frames = []

    try:
        os.makedirs(temp_dir, exist_ok=True)

        # 1. Download frames
        logger.info(f"📥 Downloading {len(event.frames)} frames…")
        for key in event.frames:
            try:
                local_path = os.path.join(temp_dir, os.path.basename(key))
                s3.download(key, local_path)
                local_frames.append(local_path)
            except Exception as e:
                logger.error(f"❌ Failed to download {key}: {e}")

        if not local_frames:
            logger.error("❌ No frames downloaded successfully")
            return
        logger.info(f"✅ Downloaded {len(local_frames)} frames")

        # 2. Select best frame
        logger.info("🎯 Selecting best frame…")
        best_frame = select_best_frame(local_frames)
        if not best_frame:
            logger.error("❌ No valid frame found")
            return
        logger.info(f"✅ Best frame: {os.path.basename(best_frame)}")

        # 3. Background removal
        logger.info("🎨 Removing background…")
        processed, mask_path = remove_background(best_frame, save_mask=True)
        logger.info(f"✅ BG removed: {os.path.basename(processed)}")

        # 4. Enhance
        logger.info("✨ Enhancing image…")
        output_path = os.path.join(temp_dir, "thumbnail.jpg")
        enhance_image(processed, output_path)
        logger.info("✅ Image enhanced")

        # 5. Upload thumbnail
        logger.info("📤 Uploading thumbnail…")
        video_id  = os.path.basename(event.video_key).split(".")[0]
        thumb_key = f"thumbnails/{video_id}_final.jpg"
        s3.upload(thumb_key, output_path)

        # 6. Publish event
        redis_consumer.publish("video:thumbnail_ready", {
            "event_type": "thumbnail_ready",
            "video_key":  event.video_key,
            "thumbnail":  thumb_key,
        })
        logger.info(f"✅ Thumbnail published: {thumb_key}")

    except Exception as e:
        logger.error(f"❌ Error processing frames: {e}", exc_info=True)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info("🧹 Temp dir cleaned up")


# ── AI embedding handler ──────────────────────────────────────────────────────

def handle_ai_event(data: str) -> None:
    """
    Flow
    ----
    1. Download video from S3
    2. embed_video()  →  list[ChunkEmbedding]  (CLIP + Whisper fusion)
    3. qdrant.upsert_chunks()  →  stored with start/end/transcript payload
    4. Redis: store lightweight status record (no vectors)
    5. Publish  video:embedding_ready  event
    """
    event_data = json.loads(data)
    event      = AIProcessEvent(event_data)

    if event.event_type != "ai.process":
        logger.warning(f"⚠️  Ignoring event type: {event.event_type}")
        return

    logger.info(f"🧠 AI embedding requested for: {event.s3_key}")

    with tempfile.TemporaryDirectory(prefix="ai_embed_") as tmp:
        video_path = os.path.join(tmp, os.path.basename(event.s3_key))
        try:
            # 1. Download
            logger.info("📥 Downloading video from S3…")
            s3.download(event.s3_key, video_path)

            # 2. Embed — one ChunkEmbedding per 30-second window
            chunks: list[ChunkEmbedding] = embed_video(
                video_path    = video_path,
                video_id      = event.video_id,
                chunk_seconds = 30,
                visual_alpha  = 0.5,
            )

            if not chunks:
                logger.error("❌ No chunks produced — video may be too short or corrupt")
                return

            # 3. Upsert into Qdrant
            #    Each point payload has start_time / end_time / transcript
            #    so a single search() call returns everything FFmpeg needs —
            #    no secondary DB lookup required.
            logger.info(f"📦 Upserting {len(chunks)} chunks into Qdrant…")
            qdrant.upsert_chunks(chunks)

            # 4. Store lightweight status record in Redis
            #    Redis is no longer used for vector storage.
            #    This record lets the API gateway do a fast O(1) status check
            #    (is this video ready?) without touching Qdrant.
            redis_consumer.client.set(
                f"video_meta:{event.video_id}",
                json.dumps({
                    "video_id":    event.video_id,
                    "s3_key":      event.s3_key,
                    "chunk_count": len(chunks),
                    "status":      "ready",
                }),
                ex=60 * 60 * 24 * 7,   # TTL: 7 days
            )

            # 5. Publish ready event
            redis_consumer.publish("video:embedding_ready", {
                "event_type":    "embedding_ready",
                "video_id":      event.video_id,
                "s3_key":        event.s3_key,
                "chunk_count":   len(chunks),
                "embedding_dim": EMBEDDING_DIM,
            })

            logger.info(
                f"✅ Embedding complete — video={event.video_id}  "
                f"chunks={len(chunks)}  dim={EMBEDDING_DIM}"
            )

        except Exception as e:
            logger.error(f"❌ Error embedding {event.video_id}: {e}", exc_info=True)


# ── Video effects handler (animated captions + animated styles) ──────────────

def handle_ai_event(data: str) -> None:
    """
    Flow
    ────
    1. Download video from S3
    2. embed_video() — four-stream CLIP+CLAP+Whisper+YOLO fusion
       → list[ChunkEmbedding], each with rich metadata payload
    3. Upsert into Qdrant (vector + full payload)
    4. Store status record in Redis (lightweight, no vectors)
    5. Publish video:embedding_ready event
    """
    event_data = json.loads(data)
    event      = AIProcessEvent(event_data)
 
    if event.event_type != "ai.process":
        logger.warning(f"⚠️  Ignoring event type: {event.event_type}")
        return
 
    logger.info(f"🧠 Embedding requested: {event.s3_key}")
 
    with tempfile.TemporaryDirectory(prefix="ai_embed_") as tmp:
        video_path = os.path.join(tmp, os.path.basename(event.s3_key))
        try:
            # 1. Download
            logger.info("📥 Downloading video…")
            s3.download(event.s3_key, video_path)
 
            # 2. Four-stream embedding
            #    Tune fusion weights per content type:
            #      lectures → raise gamma (speech) + delta (objects)
            #      music    → raise beta  (audio)
            #      sports   → raise alpha (visual)
            chunks: list[ChunkEmbedding] = embed_video(
                video_path    = video_path,
                video_id      = event.video_id,
                chunk_seconds = 30,
                alpha         = ALPHA,   # visual weight
                beta          = BETA,    # audio weight
                gamma         = GAMMA,   # speech weight
                delta         = DELTA,   # objects weight
            )
 
            if not chunks:
                logger.error("❌ No chunks produced")
                return
 
            # 3. Upsert into Qdrant
            #    Payload includes: start_time, end_time, transcript,
            #    detected_objects, scene_types, dominant_color,
            #    audio_class, speaker_count — all searchable/filterable
            logger.info(f"📦 Upserting {len(chunks)} chunks into Qdrant…")
            qdrant.upsert_chunks(chunks)
 
            # Log a summary of what was found across chunks
            all_objects = set()
            has_speech  = False
            for c in chunks:
                if c.detected_objects:
                    all_objects.update(c.detected_objects.split(", "))
                if c.transcript:
                    has_speech = True
 
            logger.info(f"   Objects found: {', '.join(sorted(all_objects)) or 'none'}")
            logger.info(f"   Speech present: {has_speech}")
            logger.info(f"   Audio classes: {set(c.audio_class for c in chunks)}")
 
            # 4. Redis status record (O(1) readiness check for API gateway)
            redis_consumer.client.set(
                f"video_meta:{event.video_id}",
                json.dumps({
                    "video_id":        event.video_id,
                    "s3_key":          event.s3_key,
                    "chunk_count":     len(chunks),
                    "status":          "ready",
                    "has_speech":      has_speech,
                    "objects_found":   list(sorted(all_objects)),
                    "embedding_dim":   EMBEDDING_DIM,
                    "fusion_weights":  chunks[0].fusion_weights,
                }),
                ex=60 * 60 * 24 * 7,
            )
 
            # 5. Publish ready event
            redis_consumer.publish("video:embedding_ready", {
                "event_type":    "embedding_ready",
                "video_id":      event.video_id,
                "s3_key":        event.s3_key,
                "chunk_count":   len(chunks),
                "embedding_dim": EMBEDDING_DIM,
            })
 
            logger.info(
                f"✅ Done — video={event.video_id}  chunks={len(chunks)}  dim={EMBEDDING_DIM}"
            )
 
        except Exception as e:
            logger.error(f"❌ Error embedding {event.video_id}: {e}", exc_info=True)

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("🚀 AI Worker starting…")
    logger.info(f"   S3 bucket   : {s3.bucket}")
    logger.info(f"   AWS region  : {s3.client.meta.region_name}")
    logger.info(f"   Redis       : {config.REDIS_HOST}:{config.REDIS_PORT}")
    logger.info(f"   Qdrant      : {getattr(config, 'QDRANT_HOST', 'localhost')}:{getattr(config, 'QDRANT_PORT', 6333)}")

    if not config.AWS_ACCESS_KEY_ID or not config.AWS_SECRET_ACCESS_KEY:
        logger.error("❌ AWS credentials not set")
    else:
        logger.info(f"   AWS key     : {config.AWS_ACCESS_KEY_ID[:10]}…")

    # Warm up CLIP + Whisper before accepting events so the first
    # real video doesn't pay the cold-start penalty (~10-30s on CPU)
    logger.info("⏳ Warming up CLIP + Whisper…")
    try:
        _ModelRegistry.get()
        logger.info("✅ Models ready")
    except Exception as e:
        logger.error(f"❌ Model warm-up failed: {e}", exc_info=True)

    try:
        logger.info("👂 Listening on video:frames_ready, ai:events, and video:effects…")

        threading.Thread(
            target=redis_consumer.subscribe,
            args=("video:frames_ready", handle_frames_ready),
            daemon=True,
            name="frames-ready-consumer",
        ).start()

        threading.Thread(
            target=redis_consumer.subscribe,
            args=("ai:events", handle_ai_event),
            daemon=True,
            name="ai-event-consumer",
        ).start()

        threading.Thread(
            target=redis_consumer.subscribe,
            args=("video:effects", update_handle_video_effects),
            daemon=True,
            name="video-effects-consumer",
        ).start()

        threading.Event().wait()

    except KeyboardInterrupt:
        logger.info("⏹️  AI Worker stopped")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)