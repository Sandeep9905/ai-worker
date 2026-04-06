# app/services/professional_captions.py

import os
import json
import subprocess
import tempfile
import logging
import time
import shutil
from app.s3.client import S3Client
from typing import List, Dict, Optional, Tuple
from app.models.event import FramesReadyEvent, AIProcessEvent
from app.consumers.redis_consumer import RedisConsumer
import whisper

logger = logging.getLogger(__name__)
s3 = S3Client()
redis_consumer = RedisConsumer()

# ── Docker path configuration ──────────────────────────────────────────────

def get_container_path(host_path: str) -> str:
    """
    Convert host path to Docker container path if needed.
    For Docker on Windows, paths like C:\\Users\\... need to be converted
    to /mnt/c/Users/... or similar based on your Docker volume mounts.
    """
    # If already using forward slashes and starts with /, assume it's a container path
    if host_path.startswith('/'):
        return host_path
    
    # Convert Windows path to Linux-style path
    # C:\\Users\\Sandeep.Roy\\AppData\\Local\\Temp\\... -> /tmp/...
    if ':\\' in host_path or host_path.startswith('\\\\'):
        # Extract just the filename from temp path
        # Since temp dir is likely mounted, use the basename in container's /tmp
        basename = os.path.basename(host_path)
        container_tmp = '/tmp'
        return os.path.join(container_tmp, basename)
    
    # For relative paths, use as-is
    return host_path


# ── Professional ASS templates ──────────────────────────────────────────────

PROFESSIONAL_STYLES = {
    "modern": {
        "font": "Montserrat,Inter,Segoe UI",
        "size": 48,
        "primary_color": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "bold": -1,
        "alignment": 2,
        "margin_v": 80,
        "outline": 2,
        "shadow": 1
    },
    "cinematic": {
        "font": "Poppins,Roboto",
        "size": 52,
        "primary_color": "&H00F5F5F5",
        "outline_color": "&H001A1A1A",
        "back_color": "&HA0000000",
        "bold": -1,
        "alignment": 2,
        "margin_v": 100,
        "outline": 3,
        "shadow": 2
    },
    "elegant": {
        "font": "Georgia,Times New Roman",
        "size": 44,
        "primary_color": "&H00FFD700",
        "outline_color": "&H00000000",
        "back_color": "&H60000000",
        "bold": 0,
        "alignment": 2,
        "margin_v": 90,
        "outline": 1,
        "shadow": 2
    },
    "subtle": {
        "font": "Arial,Helvetica",
        "size": 40,
        "primary_color": "&H00E0E0E0",
        "outline_color": "&H00222222",
        "back_color": "&H40000000",
        "bold": 0,
        "alignment": 2,
        "margin_v": 70,
        "outline": 1,
        "shadow": 1
    }
}


def create_professional_ass(
    segments: List[Dict],
    output_ass: str,
    style_name: str = "modern",
    video_width: int = 1920,
    video_height: int = 1080,
    max_chars_per_line: int = 42,
    animation: str = "fade_scale"
) -> str:
    """Create professional ASS captions with optimal styling."""
    
    style = PROFESSIONAL_STYLES.get(style_name, PROFESSIONAL_STYLES["modern"])
    
    # Calculate safe zone
    safe_margin_l = int(video_width * 0.05)
    safe_margin_r = int(video_width * 0.05)
    safe_margin_v = int(video_height * 0.08)
    
    ass_header = f"""[Script Info]
Title: Professional Captions
ScriptType: v4.00+
WrapStyle: 1
PlayResX: {video_width}
PlayResY: {video_height}
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{style['font']},{style['size']},{style['primary_color']},&H00000000&,{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},{safe_margin_l},{safe_margin_r},{style['margin_v']},1
Style: CaptionShadow,{style['font']},{style['size']},&H00000000&,&H00000000&,{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},{safe_margin_l+2},{safe_margin_r+2},{style['margin_v']+2},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    
    ass_events = []
    
    # Group words into lines based on character limit
    lines = _group_words_into_lines(segments, max_chars_per_line)
    
    for line in lines:
        start_time = line['start']
        end_time = line['end']
        text = line['text']
        
        start_ass = _format_ass_time(start_time)
        end_ass = _format_ass_time(end_time)
        
        # Apply animation effects
        animated_text = _apply_caption_animation(text, animation, style_name)
        
        # Add background box for better readability
        if style_name in ["modern", "cinematic"]:
            animated_text = f"{{\\blur1\\bord{style['outline']}}}{animated_text}"
        
        event = f"Dialogue: 0,{start_ass},{end_ass},Caption,,0,0,0,,{animated_text}"
        ass_events.append(event)
    
    with open(output_ass, 'w', encoding='utf-8') as f:
        f.write(ass_header)
        f.write('\n'.join(ass_events))
    
    logger.info(f"✅ Professional ASS created: {output_ass} ({len(ass_events)} lines)")
    return output_ass


def _group_words_into_lines(segments: List[Dict], max_chars: int = 42) -> List[Dict]:
    """Group words into lines with optimal timing."""
    lines = []
    current_line = []
    current_text = ""
    current_start = None
    current_end = None
    
    for seg in segments:
        for word in seg.get('words', []):
            word_text = word['word'].strip()
            if not word_text:
                continue
            
            test_text = current_text + (" " if current_text else "") + word_text
            
            if len(test_text) <= max_chars:
                current_line.append(word)
                current_text = test_text
                if current_start is None:
                    current_start = word['start']
                current_end = word['end']
            else:
                if current_line:
                    lines.append({
                        'text': current_text,
                        'start': current_start,
                        'end': current_end,
                        'words': current_line
                    })
                current_line = [word]
                current_text = word_text
                current_start = word['start']
                current_end = word['end']
    
    if current_line:
        lines.append({
            'text': current_text,
            'start': current_start,
            'end': current_end,
            'words': current_line
        })
    
    return lines


def _apply_caption_animation(text: str, animation: str, style: str) -> str:
    """Apply professional animation effects to caption text."""
    
    if animation == "fade_scale":
        return f"{{\\fad(200,200)\\t(0,300,\\fscy110\\fscx110)\\t(300,600,\\fscy100\\fscx100)}}{text}"
    elif animation == "typewriter":
        duration = len(text) * 30
        return f"{{\\fad(100,0)\\t(0,{duration},\\fsp2)}}{text}"
    elif animation == "slide":
        return f"{{\\fad(150,150)\\t(0,400,\\fry0)}}{text}"
    elif animation == "highlight":
        return f"{{\\fad(150,150)\\c&H00FFD700&\\t(0,400,\\c&H00FFFFFF&)}}{text}"
    else:
        return f"{{\\fad(150,150)}}{text}"


def _format_ass_time(seconds: float) -> str:
    """Convert seconds to ASS time format (H:MM:SS.cc)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    centiseconds = int((secs - int(secs)) * 100)
    return f"{hours}:{minutes:02d}:{int(secs):02d}.{centiseconds:02d}"


# ── Enhanced caption generation ────────────────────────────────────────────

def generate_professional_captions(
    video_path: str,
    output_dir: str,
    style: str = "modern",
    animation: str = "fade_scale",
    model_size: str = "base",
    language: str = "en",
    max_chars_per_line: int = 42
) -> Dict[str, str]:
    """Generate professional captions with optimal styling."""
    os.makedirs(output_dir, exist_ok=True)
    
    result = {}
    
    try:
        # Get video dimensions
        video_info = _get_video_info(video_path)
        result['video_info'] = video_info
        
        # Extract and transcribe
        audio_path = os.path.join(output_dir, "temp_audio.wav")
        _extract_audio(video_path, audio_path)
        
        # Transcribe with Whisper
        model = whisper.load_model(model_size)
        transcription = model.transcribe(
            audio_path, 
            word_timestamps=True,
            language=language,
            task="transcribe"
        )
        
        segments = transcription.get("segments", [])
        
        if not segments:
            logger.warning("No speech detected in video")
            return {}
        
        # Create professional ASS file
        ass_path = os.path.join(output_dir, f"captions_{style}.ass")
        create_professional_ass(
            segments=segments,
            output_ass=ass_path,
            style_name=style,
            video_width=video_info['width'],
            video_height=video_info['height'],
            max_chars_per_line=max_chars_per_line,
            animation=animation
        )
        result['ass_path'] = ass_path
        
        # Also create SRT backup
        srt_path = os.path.join(output_dir, "captions.srt")
        _create_srt(segments, srt_path)
        result['srt_path'] = srt_path
        
        logger.info(f"✅ Professional captions generated: {ass_path}")
        
    except Exception as e:
        logger.error(f"❌ Caption generation failed: {e}")
        raise
    finally:
        temp_audio = os.path.join(output_dir, "temp_audio.wav")
        if os.path.exists(temp_audio):
            os.remove(temp_audio)
    
    return result


def _get_video_info(video_path: str) -> Dict:
    """Get video dimensions and info using ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    
    video_stream = next(
        (s for s in data.get('streams', []) if s['codec_type'] == 'video'),
        None
    )
    
    if video_stream:
        # Safe frame rate parsing
        fps_str = video_stream.get('r_frame_rate', '30/1')
        try:
            if '/' in fps_str:
                num, den = fps_str.split('/')
                fps = float(num) / float(den) if float(den) != 0 else 30.0
            else:
                fps = float(fps_str)
        except (ValueError, ZeroDivisionError):
            fps = 30.0
            
        return {
            'width': int(video_stream.get('width', 1920)),
            'height': int(video_stream.get('height', 1080)),
            'duration': float(video_stream.get('duration', 0)),
            'fps': fps
        }
    return {'width': 1920, 'height': 1080, 'duration': 0, 'fps': 30}


def _extract_audio(video_path: str, audio_path: str) -> str:
    """Extract audio from video file."""
    cmd = ["ffmpeg", "-i", video_path, "-q:a", "0", "-map", "a", audio_path, "-y", "-loglevel", "error"]
    subprocess.run(cmd, check=True)
    return audio_path


def _create_srt(segments: List[Dict], output_path: str) -> str:
    """Create standard SRT subtitle file as backup."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, seg in enumerate(segments, 1):
            start = seg['start']
            end = seg['end']
            text = seg['text'].strip()
            
            f.write(f"{i}\n")
            f.write(f"{_format_srt_time(start)} --> {_format_srt_time(end)}\n")
            f.write(f"{text}\n\n")
    
    return output_path


def _format_srt_time(seconds: float) -> str:
    """Format time for SRT (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    millis = int((secs - int(secs)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{int(secs):02d},{millis:03d}"


def validate_ass_file(ass_path: str) -> bool:
    """Check if ASS file is valid and readable."""
    if not os.path.exists(ass_path):
        logger.error(f"ASS file not found: {ass_path}")
        return False
    
    try:
        with open(ass_path, 'r', encoding='utf-8') as f:
            content = f.read()
            if '[Script Info]' not in content or '[Events]' not in content:
                logger.error(f"Invalid ASS file format: {ass_path}")
                return False
        logger.debug(f"ASS file validated: {ass_path} ({os.path.getsize(ass_path)} bytes)")
        return True
    except Exception as e:
        logger.error(f"Failed to read ASS file: {e}")
        return False


# ── Burn captions into video (Fixed for Windows paths) ─────────────────────────

def burn_professional_captions(
    video_path: str,
    ass_path: str,
    output_path: str,
    add_drop_shadow: bool = False
) -> str:
    """
    Burn professional captions into video with high quality.
    Fixes Windows path issues by copying ASS to a simple temp location.
    """
    # Create a simple path for the ASS file (no spaces, no special chars, no colons)
    temp_dir = tempfile.gettempdir()
    simple_ass_filename = f"temp_subtitle_{os.getpid()}_{int(time.time())}.ass"
    simple_ass_path = os.path.join(temp_dir, simple_ass_filename).replace('\\', '/')
    
    try:
        # Validate ASS file before copying
        if not validate_ass_file(ass_path):
            raise ValueError(f"Invalid ASS file: {ass_path}")
        
        # Copy ASS file to simple location
        shutil.copy2(ass_path, simple_ass_path)
        logger.debug(f"Copied ASS to simple path: {simple_ass_path}")
        
        # Normalize all paths to use forward slashes
        video_path_fixed = video_path.replace('\\', '/')
        output_path_fixed = output_path.replace('\\', '/')
        
        # Build FFmpeg command with properly escaped filter
        # Use filter_complex instead of vf to avoid path parsing issues
        cmd = [
            "ffmpeg",
            "-i", video_path_fixed,
            "-filter_complex", f"ass={simple_ass_path}",
            "-c:a", "copy",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-y",
            output_path_fixed
        ]
        
        logger.info(f"Burning captions with FFmpeg...")
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")
        
        # Run FFmpeg
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        if result.stderr:
            # Filter out common harmless warnings
            stderr_lines = result.stderr.split('\n')
            for line in stderr_lines:
                if 'warning' not in line.lower() and 'error' not in line.lower():
                    logger.debug(f"FFmpeg: {line[:200]}")
        
        logger.info(f"✅ Professional captions burned: {output_path}")
        return output_path
        
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg error (code {e.returncode}): {e.stderr}")
        
        # Try alternative approach with single quotes
        try:
            logger.info("Retrying with alternative filter syntax...")
            cmd2 = [
                "ffmpeg",
                "-i", video_path_fixed,
                "-vf", f"ass='{simple_ass_path}'",
                "-c:a", "copy",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-y",
                output_path_fixed
            ]
            result2 = subprocess.run(cmd2, check=True, capture_output=True, text=True)
            logger.info(f"✅ Professional captions burned (alternative method): {output_path}")
            return output_path
        except subprocess.CalledProcessError as e2:
            raise RuntimeError(f"Failed to burn captions: {e2.stderr}")
            
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise
        
    finally:
        # Clean up temp ASS file
        if os.path.exists(simple_ass_path):
            os.remove(simple_ass_path)
            logger.debug(f"Cleaned up temp ASS: {simple_ass_path}")


# ── Updated video effects processor ─────────────────────────────────────────

def process_video_with_professional_captions(
    video_path: str,
    output_dir: str,
    caption_style: str = "modern",
    caption_animation: str = "fade_scale",
    burn_captions: bool = True,
    model_size: str = "base"
) -> Dict[str, str]:
    """
    Process video with professional captions.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # Generate professional captions
    captions = generate_professional_captions(
        video_path=video_path,
        output_dir=output_dir,
        style=caption_style,
        animation=caption_animation,
        model_size=model_size
    )
    
    if not captions:
        logger.warning("No captions generated")
        return results
    
    results['ass_file'] = captions['ass_path']
    results['srt_file'] = captions['srt_path']
    
    # Burn captions into video if requested
    if burn_captions and captions.get('ass_path'):
        output_video = os.path.join(output_dir, f"captioned_{caption_style}.mp4")
        try:
            burn_professional_captions(video_path, captions['ass_path'], output_video)
            results['captioned_video'] = output_video
        except Exception as e:
            logger.error(f"Failed to burn captions: {e}")
            # Don't raise, just log and continue
            results['captioned_video_error'] = str(e)
    
    return results


# ── Main handler for video effects ─────────────────────────────────────────

def update_handle_video_effects(data: str) -> None:
    """
    Updated handler that uses professional captions.
    Works with Docker containers and Windows paths.
    """
    event_data = json.loads(data)
    event = AIProcessEvent(event_data)
    
    if event.event_type != "video.effects":
        logger.warning(f"⚠️ Ignoring event type: {event.event_type}")
        return
    
    logger.info(f"🎬 Processing professional video effects for: {event.s3_key}")
    
    with tempfile.TemporaryDirectory(prefix="video_effects_") as tmp:
        # Ensure tmp path uses forward slashes for consistency
        tmp = tmp.replace('\\', '/')
        video_filename = os.path.basename(event.s3_key)
        video_path = os.path.join(tmp, video_filename).replace('\\', '/')
        output_dir = os.path.join(tmp, "processed").replace('\\', '/')
        
        try:
            # Download video from S3
            logger.info("📥 Downloading video from S3...")
            s3.download(event.s3_key, video_path)
            
            # Process with professional captions
            logger.info("🎭 Generating professional captions...")
            results = process_video_with_professional_captions(
                video_path=video_path,
                output_dir=output_dir,
                caption_style=getattr(event, "caption_style", "modern"),
                caption_animation=getattr(event, "caption_animation", "fade_scale"),
                burn_captions=True,
                model_size=getattr(event, "whisper_model", "base")
            )
            
            # Upload results
            uploaded_files = {}
            for key, file_path in results.items():
                if file_path and os.path.exists(file_path):
                    video_id = os.path.basename(event.s3_key).split(".")[0]
                    if "ass" in key:
                        ext = "ass"
                    elif "srt" in key:
                        ext = "srt"
                    else:
                        ext = "mp4"
                    s3_key = f"processed/{video_id}_{key}.{ext}"
                    s3.upload(s3_key, file_path)
                    uploaded_files[key] = s3_key
                    logger.info(f"📤 Uploaded {key}: {s3_key}")
            
            # Store metadata in Redis
            redis_consumer.client.set(
                f"video_effects:{event.video_id}",
                json.dumps({
                    "video_id": event.video_id,
                    "original_s3_key": event.s3_key,
                    "processed_files": uploaded_files,
                    "caption_style": getattr(event, "caption_style", "modern"),
                    "caption_animation": getattr(event, "caption_animation", "fade_scale"),
                    "status": "completed",
                    "timestamp": int(time.time() * 1000)
                }),
                ex=60 * 60 * 24 * 7,
            )
            
            # Publish completion event
            redis_consumer.publish("video:effects_ready", {
                "event_type": "effects_ready",
                "video_id": event.video_id,
                "original_s3_key": event.s3_key,
                "processed_files": uploaded_files,
            })
            
            logger.info(f"✅ Professional video effects completed for {event.video_id}")
            
        except Exception as e:
            logger.error(f"❌ Error processing effects: {e}", exc_info=True)
            # Store error in Redis
            redis_consumer.client.set(
                f"video_effects:{event.video_id}",
                json.dumps({
                    "video_id": event.video_id,
                    "original_s3_key": event.s3_key,
                    "status": "failed",
                    "error": str(e),
                    "timestamp": int(time.time() * 1000)
                }),
                ex=60 * 60 * 24 * 7,
            )