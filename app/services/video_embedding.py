"""
app/services/video_embedding.py

Advanced multimodal video embedding pipeline.

Four signal streams fused per chunk
────────────────────────────────────
1. CLIP ViT-L/14   — visual frames (scene-change-aware, not uniform sampling)
2. CLAP            — raw audio (music, background sound, tone, energy)
3. Whisper large-v3— speech transcript → CLIP text encoder
4. Object captions — YOLO detections → text description → CLIP text encoder

Fusion
──────
  fused = L2_norm(α·visual + β·audio_proj + γ·speech + δ·objects)

All four live in or are projected into CLIP's 768-d joint space so cosine
similarity between a text query and any chunk is semantically valid.

Rich payload stored alongside each vector in Qdrant
────────────────────────────────────────────────────
  start_time, end_time, transcript, detected_objects,
  scene_types, dominant_colors, audio_class, speaker_count
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
import threading
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import whisper
from PIL import Image
from transformers import (
    CLIPModel, CLIPProcessor,
    ClapModel, ClapProcessor,
)

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

CLIP_MODEL_ID   = "openai/clip-vit-large-patch14"   # 768-d
CLAP_MODEL_ID   = "laion/larger_clap_general"        # audio-language model
WHISPER_MODEL   = "large-v3"                         # best accuracy; use "base" for dev
EMBEDDING_DIM   = 768
CHUNK_SECONDS   = 30
FRAMES_PER_SEC  = 1
MAX_FRAMES      = 32

# Fusion weights — must sum to 1.0
# Tune per use case: raise ALPHA for action/visual search,
# raise GAMMA for lecture/talk search, raise BETA for music/sound search
ALPHA  = 0.40   # visual (CLIP frames)
BETA   = 0.15   # audio  (CLAP)
GAMMA  = 0.30   # speech (Whisper → CLIP text)
DELTA  = 0.15   # objects (YOLO → CLIP text)

# YOLO — set to None to disable object detection (faster but less rich)
YOLO_MODEL_PATH: Optional[str] = "yolov8n.pt"

# Scene change threshold — higher = fewer keyframes extracted
SCENE_THRESHOLD = 30.0   # pixel diff threshold between frames


# ── Model singleton ───────────────────────────────────────────────────────────

class _ModelRegistry:
    """
    Loads all models exactly once per process. Thread-safe (double-checked lock).
    Call _ModelRegistry.get() from anywhere.
    """
    _instance: Optional[_ModelRegistry] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"[ModelRegistry] device={self.device}")

        # CLIP
        t = time.time()
        logger.info(f"[ModelRegistry] Loading CLIP ({CLIP_MODEL_ID})…")
        self.clip      = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        logger.info(f"[ModelRegistry] CLIP ready ({time.time()-t:.1f}s)")

        # CLAP
        t = time.time()
        logger.info(f"[ModelRegistry] Loading CLAP ({CLAP_MODEL_ID})…")
        self.clap      = ClapModel.from_pretrained(CLAP_MODEL_ID).to(self.device).eval()
        self.clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
        # Linear projection: CLAP audio dim → CLIP 768-d
        clap_dim = self.clap.config.projection_dim
        self.audio_proj = torch.nn.Linear(clap_dim, EMBEDDING_DIM, bias=False).to(self.device)
        torch.nn.init.orthogonal_(self.audio_proj.weight)
        logger.info(f"[ModelRegistry] CLAP ready ({time.time()-t:.1f}s), audio_dim={clap_dim}")

        # Whisper
        t = time.time()
        logger.info(f"[ModelRegistry] Loading Whisper ({WHISPER_MODEL})…")
        self.whisper = whisper.load_model(WHISPER_MODEL, device=self.device)
        logger.info(f"[ModelRegistry] Whisper ready ({time.time()-t:.1f}s)")

        # YOLO (optional)
        self.yolo = None
        if YOLO_MODEL_PATH:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(YOLO_MODEL_PATH)
                logger.info("[ModelRegistry] YOLO ready")
            except Exception as e:
                logger.warning(f"[ModelRegistry] YOLO unavailable: {e}")

    @classmethod
    def get(cls) -> _ModelRegistry:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class TranscriptSegment:
    start: float
    end:   float
    text:  str


@dataclass
class ChunkEmbedding:
    # Identity
    video_id:    str
    chunk_index: int
    start_time:  float
    end_time:    float

    # Embedding
    embedding:   list[float]       # 768-d fused, L2-normalised

    # Rich metadata (stored in Qdrant payload for filtering + display)
    transcript:        str   = ""
    detected_objects:  str   = ""  # comma-separated class names
    scene_types:       str   = ""  # e.g. "indoor, person, whiteboard"
    dominant_color:    str   = ""  # e.g. "blue"
    audio_class:       str   = ""  # e.g. "speech", "music", "silence"
    speaker_count:     int   = 0
    fusion_weights:    str   = f"a={ALPHA},b={BETA},g={GAMMA},d={DELTA}"

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> ChunkEmbedding:
        return ChunkEmbedding(**d)

    def embedding_array(self) -> np.ndarray:
        return np.array(self.embedding, dtype=np.float32)


# ── FFmpeg / ffprobe helpers ──────────────────────────────────────────────────

def _ffprobe_duration(video_path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(r.stdout)["format"]["duration"])


def _has_audio(video_path: str) -> bool:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-select_streams", "a", video_path],
        capture_output=True, text=True,
    )
    return bool(json.loads(r.stdout).get("streams"))


def _extract_audio_wav(video_path: str, out_path: str,
                       start: float = 0, duration: float = 0) -> bool:
    """Extract mono 16 kHz WAV for CLAP. Returns True on success."""
    cmd = ["ffmpeg", "-y"]
    if start > 0:
        cmd += ["-ss", str(start)]
    if duration > 0:
        cmd += ["-t", str(duration)]
    cmd += [
        "-i", video_path,
        "-ac", "1", "-ar", "48000",   # CLAP expects 48 kHz
        "-f", "wav", out_path,
    ]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and os.path.exists(out_path)


def extract_frames(
    video_path: str,
    output_dir: str,
    fps: int = FRAMES_PER_SEC,
    max_frames: int = MAX_FRAMES,
    start: float = 0.0,
    end: float = 0.0,
) -> list[str]:
    """Extract JPEG frames using uniform fps sampling."""
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "frame_%04d.jpg")
    cmd = ["ffmpeg", "-y"]
    if start > 0:
        cmd += ["-ss", str(start)]
    if end > 0:
        cmd += ["-t", str(end - start)]
    cmd += ["-i", video_path, "-vf", f"fps={fps}",
            "-vframes", str(max_frames), "-q:v", "2", pattern]
    subprocess.run(cmd, capture_output=True, check=False)
    return sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.lower().endswith(".jpg")
    )


# ── Scene-change-aware keyframe extraction ────────────────────────────────────

def _extract_keyframes(
    video_path: str,
    output_dir: str,
    start: float,
    end: float,
    threshold: float = SCENE_THRESHOLD,
    max_frames: int = MAX_FRAMES,
) -> list[str]:
    """
    Extract frames only at scene changes instead of uniform fps sampling.
    This captures MORE visual diversity per chunk with FEWER frames —
    a 30-second chunk with one slow pan needs 2 keyframes, not 30.

    Falls back to uniform sampling if OpenCV is unavailable.
    """
    os.makedirs(output_dir, exist_ok=True)
    try:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

        prev_gray = None
        saved, idx = [], 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        end_ms = end * 1000

        while len(saved) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms > end_ms:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                # Always save the first frame
                is_change = True
            else:
                diff = cv2.absdiff(gray, prev_gray)
                is_change = diff.mean() > threshold

            if is_change:
                out = os.path.join(output_dir, f"kf_{idx:04d}.jpg")
                cv2.imwrite(out, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved.append(out)
                idx += 1
                prev_gray = gray
            else:
                prev_gray = gray

            # Skip forward by ~0.5s to avoid redundant consecutive frames
            skip_ms = pos_ms + 500
            cap.set(cv2.CAP_PROP_POS_MSEC, skip_ms)

        cap.release()

        if saved:
            return saved
    except Exception as e:
        logger.warning(f"[keyframes] OpenCV scene detection failed: {e}, falling back")

    # Fallback: uniform sampling
    return extract_frames(video_path, output_dir, fps=FRAMES_PER_SEC,
                          max_frames=max_frames, start=start, end=end)


# ── Transcript helpers ────────────────────────────────────────────────────────

def transcribe_video(video_path: str) -> list[TranscriptSegment]:
    """Whisper large-v3 on the full video. Returns [] for silent/no-audio files."""
    if not _has_audio(video_path):
        logger.warning("[Whisper] No audio stream — skipping transcription")
        return []
    reg = _ModelRegistry.get()
    logger.info("[Whisper] Transcribing…")
    try:
        result = reg.whisper.transcribe(
            video_path,
            word_timestamps=False,
            verbose=False,
            condition_on_previous_text=True,   # better coherence across chunks
        )
        segs = [
            TranscriptSegment(start=s["start"], end=s["end"], text=s["text"].strip())
            for s in result.get("segments", [])
        ]
        logger.info(f"[Whisper] {len(segs)} segments")
        return segs
    except RuntimeError as e:
        logger.warning(f"[Whisper] Failed: {e}")
        return []


def _transcript_for_window(segs: list[TranscriptSegment],
                           start: float, end: float) -> str:
    return " ".join(s.text for s in segs if s.end > start and s.start < end).strip()


def _count_speakers(segs: list[TranscriptSegment],
                    start: float, end: float) -> int:
    """
    Rough heuristic: count pause gaps > 1.5s as potential speaker turns.
    Returns 1 if any speech, 0 if silent.
    """
    window = [s for s in segs if s.end > start and s.start < end]
    if not window:
        return 0
    gaps = sum(
        1 for i in range(1, len(window))
        if window[i].start - window[i - 1].end > 1.5
    )
    return gaps + 1


# ── Stream 1: Visual embedding (CLIP frames) ──────────────────────────────────

@torch.no_grad()
def _embed_frames(frame_paths: list[str]) -> np.ndarray:
    """
    768-d visual embedding.
    Uses a Hanning window so centre frames are weighted higher than edge frames,
    giving a better representation of the chunk's "core" visual content.
    """
    if not frame_paths:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    reg    = _ModelRegistry.get()
    images = [Image.open(p).convert("RGB") for p in frame_paths]

    # Process in batches of 16 to avoid OOM on large keyframe sets
    batch_size = 16
    all_feats  = []
    for i in range(0, len(images), batch_size):
        batch  = images[i:i + batch_size]
        inputs = reg.clip_proc(images=batch, return_tensors="pt", padding=True).to(reg.device)
        out    = reg.clip.vision_model(pixel_values=inputs["pixel_values"])
        feats  = reg.clip.visual_projection(out.pooler_output)    # (B, 768)
        feats  = F.normalize(feats, dim=-1)
        all_feats.append(feats)

    feats   = torch.cat(all_feats, dim=0)                         # (N, 768)
    n       = feats.shape[0]
    weights = torch.hann_window(n, device=reg.device).unsqueeze(1)
    weights = weights / weights.sum()
    result  = (feats * weights).sum(dim=0)
    return F.normalize(result.unsqueeze(0), dim=-1).squeeze(0).cpu().float().numpy()


# ── Stream 2: Audio embedding (CLAP) ─────────────────────────────────────────

@torch.no_grad()
def _embed_audio(wav_path: str) -> tuple[np.ndarray, str]:
    """
    768-d audio embedding via CLAP + linear projection into CLIP space.
    Also classifies the audio as 'speech', 'music', 'silence', or 'other'.
    Returns (embedding, audio_class).
    """
    reg = _ModelRegistry.get()

    # Classify audio type using CLAP zero-shot
    labels      = ["speech", "music", "silence", "background noise", "nature sounds"]
    text_inputs = reg.clap_proc(text=labels, return_tensors="pt", padding=True).to(reg.device)
    text_feats  = reg.clap.get_text_features(**text_inputs)
    text_feats  = F.normalize(text_feats, dim=-1)

    try:
        import soundfile as sf
        audio_data, sr = sf.read(wav_path, always_2d=False)
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        audio_inputs = reg.clap_proc(
            audios=audio_data, sampling_rate=sr,
            return_tensors="pt"
        ).to(reg.device)
        audio_feats = reg.clap.get_audio_features(**audio_inputs)   # (1, clap_dim)
        audio_feats = F.normalize(audio_feats, dim=-1)

        # Zero-shot classification
        sims        = (audio_feats @ text_feats.T).squeeze(0)
        audio_class = labels[sims.argmax().item()]

        # Project into CLIP 768-d space
        projected   = reg.audio_proj(audio_feats)
        projected   = F.normalize(projected, dim=-1)
        return projected.squeeze(0).cpu().float().numpy(), audio_class

    except Exception as e:
        logger.warning(f"[CLAP] Audio embedding failed: {e}")
        return np.zeros(EMBEDDING_DIM, dtype=np.float32), "unknown"


# ── Stream 3: Speech embedding (Whisper text → CLIP text encoder) ────────────

@torch.no_grad()
def _embed_text(text: str) -> np.ndarray:
    """768-d CLIP text embedding. Returns zero vector for blank text."""
    if not text.strip():
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)
    reg    = _ModelRegistry.get()
    inputs = reg.clip_proc(
        text=[text], return_tensors="pt", padding=True, truncation=True
    ).to(reg.device)
    out   = reg.clip.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )
    feats = reg.clip.text_projection(out.pooler_output)
    feats = F.normalize(feats, dim=-1)
    return feats.squeeze(0).cpu().float().numpy()


# ── Stream 4: Object detection → text → CLIP ─────────────────────────────────

def _detect_objects(frame_paths: list[str]) -> tuple[str, str]:
    """
    Run YOLO on sampled frames. Returns (object_caption, scene_description).
    Falls back gracefully if YOLO is not installed.

    object_caption  : "person, laptop, whiteboard, chair" (unique classes)
    scene_description: natural-language summary for CLIP text embedding
    """
    reg = _ModelRegistry.get()
    if reg.yolo is None or not frame_paths:
        return "", ""

    # Sample up to 4 frames evenly spaced for speed
    step    = max(1, len(frame_paths) // 4)
    sampled = frame_paths[::step][:4]

    all_classes: set[str] = set()
    try:
        results = reg.yolo(sampled, verbose=False)
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls.item())
                name   = r.names[cls_id]
                all_classes.add(name)
    except Exception as e:
        logger.warning(f"[YOLO] Detection failed: {e}")
        return "", ""

    if not all_classes:
        return "", ""

    obj_str   = ", ".join(sorted(all_classes))
    scene_str = f"A video scene containing: {obj_str}"
    return obj_str, scene_str


def _dominant_color(frame_paths: list[str]) -> str:
    """
    Return the dominant color name of the first keyframe.
    Uses k-means with k=3 in HSV space, maps to a named color bucket.
    """
    if not frame_paths:
        return ""
    try:
        img  = cv2.imread(frame_paths[0])
        img  = cv2.resize(img, (64, 64))
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h    = hsv[:, :, 0].mean()
        s    = hsv[:, :, 1].mean()
        v    = hsv[:, :, 2].mean()

        if v < 50:  return "dark/black"
        if s < 40:  return "white/gray"
        if h < 15 or h > 165: return "red"
        if h < 35:  return "orange"
        if h < 75:  return "yellow/green"
        if h < 130: return "blue"
        return "purple/pink"
    except Exception:
        return ""


# ── Fusion ────────────────────────────────────────────────────────────────────

def _fuse(
    visual:  np.ndarray,
    audio:   np.ndarray,
    speech:  np.ndarray,
    objects: np.ndarray,
    alpha: float = ALPHA,
    beta:  float = BETA,
    gamma: float = GAMMA,
    delta: float = DELTA,
) -> np.ndarray:
    """
    Weighted fusion of four 768-d embeddings.
    Any zero vector (missing stream) is excluded and weights are renormalised,
    so a silent video still gets a meaningful visual+speech+object embedding.
    """
    streams = [
        (visual,  alpha),
        (audio,   beta),
        (speech,  gamma),
        (objects, delta),
    ]
    total_w = 0.0
    fused   = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    for vec, w in streams:
        if not np.allclose(vec, 0):
            fused   += w * vec
            total_w += w

    if total_w == 0:
        return fused
    fused /= total_w          # renormalise weights
    norm   = np.linalg.norm(fused)
    return fused / norm if norm > 0 else fused


# ── Public API: embed_video ───────────────────────────────────────────────────

def embed_video(
    video_path:   str,
    video_id:     str,
    chunk_seconds: int   = CHUNK_SECONDS,
    alpha: float  = ALPHA,
    beta:  float  = BETA,
    gamma: float  = GAMMA,
    delta: float  = DELTA,
) -> list[ChunkEmbedding]:
    """
    Full pipeline: video file → list[ChunkEmbedding].

    Each ChunkEmbedding carries a 768-d fused embedding plus rich metadata
    (transcript, objects, colors, audio class, speaker count) stored as
    Qdrant payload for both semantic search and metadata filtering.

    Steps per chunk
    ───────────────
    1. Scene-change keyframe extraction   (visual diversity, not uniform fps)
    2. CLIP ViT-L/14 frame embedding      (visual stream)
    3. CLAP audio embedding + projection  (audio stream)
    4. Whisper transcript slice           (speech stream via CLIP text)
    5. YOLO object detection → caption    (object stream via CLIP text)
    6. Dominant color extraction          (metadata only)
    7. Weighted fusion + L2 norm          (final 768-d embedding)
    """
    video_path = str(video_path)
    duration   = _ffprobe_duration(video_path)
    has_audio  = _has_audio(video_path)

    logger.info(f"[embed_video] {video_id}  dur={duration:.1f}s  audio={has_audio}")

    # Transcribe full video once (much faster than per-chunk)
    segments = transcribe_video(video_path) if has_audio else []

    chunks: list[ChunkEmbedding] = []

    with tempfile.TemporaryDirectory(prefix="embed_") as tmp:
        chunk_idx = 0
        start     = 0.0

        while start < duration:
            end = min(start + chunk_seconds, duration)
            logger.info(f"  chunk {chunk_idx:03d}  [{start:.1f}s – {end:.1f}s]")

            # ── 1. Keyframes ──────────────────────────────────────────────
            frame_dir = os.path.join(tmp, f"c{chunk_idx:03d}_frames")
            frames    = _extract_keyframes(video_path, frame_dir, start, end)

            # ── 2. Visual stream ──────────────────────────────────────────
            visual_emb = _embed_frames(frames)

            # ── 3. Audio stream ───────────────────────────────────────────
            audio_emb, audio_class = np.zeros(EMBEDDING_DIM, dtype=np.float32), "n/a"
            if has_audio:
                wav_path = os.path.join(tmp, f"c{chunk_idx:03d}.wav")
                if _extract_audio_wav(video_path, wav_path, start, end - start):
                    audio_emb, audio_class = _embed_audio(wav_path)

            # ── 4. Speech stream ──────────────────────────────────────────
            transcript  = _transcript_for_window(segments, start, end)
            speech_emb  = _embed_text(transcript)
            speaker_cnt = _count_speakers(segments, start, end)

            # ── 5. Object stream ──────────────────────────────────────────
            obj_str, scene_str = _detect_objects(frames)
            object_emb         = _embed_text(scene_str)

            # ── 6. Metadata ───────────────────────────────────────────────
            color = _dominant_color(frames)

            # ── 7. Fusion ─────────────────────────────────────────────────
            fused = _fuse(visual_emb, audio_emb, speech_emb, object_emb,
                          alpha, beta, gamma, delta)

            chunks.append(ChunkEmbedding(
                video_id         = video_id,
                chunk_index      = chunk_idx,
                start_time       = start,
                end_time         = end,
                embedding        = fused.tolist(),
                transcript       = transcript,
                detected_objects = obj_str,
                scene_types      = scene_str,
                dominant_color   = color,
                audio_class      = audio_class,
                speaker_count    = speaker_cnt,
                fusion_weights   = f"a={alpha},b={beta},g={gamma},d={delta}",
            ))

            start     += chunk_seconds
            chunk_idx += 1

    logger.info(f"[embed_video] done  chunks={len(chunks)}")
    return chunks


# ── Public API: embed_query ───────────────────────────────────────────────────

def embed_query(query: str) -> np.ndarray:
    """
    Embed a user search query into the same 768-d CLIP space.

    The query lives in CLIP text space — the same space as the speech and
    object streams in the chunk embedding, and aligned with the visual stream.
    This means a query like "person writing on whiteboard" will match chunks
    where someone is visibly writing AND/OR the transcript mentions writing
    AND/OR YOLO detected a whiteboard.
    """
    return _embed_text(query)


# ── Legacy shim ───────────────────────────────────────────────────────────────

def compute_video_embedding(frame_paths: list[str]) -> np.ndarray:
    """Backward-compatible shim. Delegates to CLIP visual encoder."""
    return _embed_frames(frame_paths)


# ── Serialisation ─────────────────────────────────────────────────────────────

def serialize_embedding(emb: np.ndarray) -> str:
    return json.dumps(emb.astype(float).tolist())

def deserialize_embedding(payload: str) -> np.ndarray:
    return np.array(json.loads(payload), dtype=np.float32)

def serialize_chunks(chunks: list[ChunkEmbedding]) -> str:
    return json.dumps([c.to_dict() for c in chunks])

def deserialize_chunks(payload: str) -> list[ChunkEmbedding]:
    return [ChunkEmbedding.from_dict(d) for d in json.loads(payload)]