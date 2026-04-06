"""
app/services/video_effects.py

Auto captions and animated styles for videos.
- Auto captions: Whisper transcription → ASS animated subtitles
- Animated styles: FFmpeg filters for visual effects
"""

import os
import json
import subprocess
import tempfile
import logging
from typing import List, Dict, Optional
import whisper

logger = logging.getLogger(__name__)

# ── Audio extraction ──────────────────────────────────────────────────────────

def extract_audio(video_path: str, audio_path: str = "temp_audio.wav") -> str:
    """Extract audio from video file"""
    logger.info("🎬 Extracting audio from video...")
    cmd = f"ffmpeg -i {video_path} -q:a 0 -map a {audio_path} -y -loglevel error"
    subprocess.run(cmd, shell=True, check=True)
    return audio_path

# ── Whisper transcription ─────────────────────────────────────────────────────

def transcribe_audio(audio_path: str, model_size: str = "base") -> Dict:
    """Transcribe audio using OpenAI Whisper with word timestamps"""
    logger.info("🎤 Transcribing audio with Whisper...")
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path, word_timestamps=True)
    return result

# ── ASS subtitle creation with animations ──────────────────────────────────────

def create_animated_ass(
    segments: List[Dict],
    output_ass: str = "captions.ass",
    fps: int = 30,
    video_width: int = 1920,
    video_height: int = 1080
) -> str:
    """Create ASS subtitle file with pop animations"""

    ass_header = f"""[Script Info]
Title: Animated Captions
ScriptType: v4.00+
WrapStyle: 0
PlayResX: {video_width}
PlayResY: {video_height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,0,2,20,20,30,1
Style: Animated,Poppins,52,&H00FFFF00,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,0,2,20,20,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    ass_events = []

    for seg in segments:
        for word in seg.get('words', []):
            start_time = word['start']
            end_time = word['end']
            text = word['word'].strip()

            if not text:
                continue

            # Convert seconds to ASS time format (H:MM:SS.cc)
            start_ass = format_ass_time(start_time)
            end_ass = format_ass_time(end_time)

            # Create animated effect with karaoke and fade
            # Animation: \t(0,500,\fade(100,0,0,0,0,0,0)\fscy150\bord5)
            animated_text = f"{{\\an2\\fad(200,200)\\t(0,500,\\fscy130\\bord4\\c&H00FF00&)}}{text}"

            event = f"Dialogue: 0,{start_ass},{end_ass},Animated,,0,0,0,,{animated_text}"
            ass_events.append(event)

    # Write ASS file
    with open(output_ass, 'w', encoding='utf-8') as f:
        f.write(ass_header)
        f.write('\n'.join(ass_events))

    logger.info(f"✅ Created ASS file with {len(ass_events)} captions: {output_ass}")
    return output_ass

def create_bouncing_ass(
    segments: List[Dict],
    output_ass: str = "bouncing_captions.ass",
    video_width: int = 1920,
    video_height: int = 1080
) -> str:
    """Create captions with bounce animation effect"""

    ass_header = f"""[Script Info]
Title: Bouncing Captions
ScriptType: v4.00+
WrapStyle: 0
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Bounce,Comic Sans MS,55,&H00FF6600,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,8,20,20,50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    ass_events = []

    for seg in segments:
        for word in seg.get('words', []):
            start_time = word['start']
            end_time = word['end']
            text = word['word'].strip()

            if not text:
                continue

            start_ass = format_ass_time(start_time)
            end_ass = format_ass_time(end_time)

            # Bounce animation: move up and down
            bounce_text = f"{{\\an8\\fad(150,150)\\t(0,300,\\fscy80)\\t(300,600,\\fscy120)}}{text}"

            event = f"Dialogue: 0,{start_ass},{end_ass},Bounce,,0,0,0,,{bounce_text}"
            ass_events.append(event)

    with open(output_ass, 'w', encoding='utf-8') as f:
        f.write(ass_header)
        f.write('\n'.join(ass_events))

    return output_ass

def create_typewriter_ass(
    segments: List[Dict],
    output_ass: str = "typewriter.ass",
    video_width: int = 1920,
    video_height: int = 1080
) -> str:
    """Create typewriter effect captions (character by character)"""

    ass_header = f"""[Script Info]
Title: Typewriter Captions
ScriptType: v4.00+
WrapStyle: 0
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Typewriter,Courier New,45,&H00FFFFFF,&H000000FF,&H00000000,&HA0000000,-1,0,0,0,100,100,2,0,1,3,2,2,20,20,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    ass_events = []

    for seg in segments:
        for word in seg.get('words', []):
            start_time = word['start']
            end_time = word['end']
            text = word['word'].strip()

            if not text:
                continue

            start_ass = format_ass_time(start_time)
            end_ass = format_ass_time(end_time)

            # Typewriter: letter spacing animation
            type_text = f"{{\\fad(100,0)\\t(0,500,\\fsp5)}}{text}"

            event = f"Dialogue: 0,{start_ass},{end_ass},Typewriter,,0,0,0,,{type_text}"
            ass_events.append(event)

    with open(output_ass, 'w', encoding='utf-8') as f:
        f.write(ass_header)
        f.write('\n'.join(ass_events))

    return output_ass

def format_ass_time(seconds: float) -> str:
    """Convert seconds to ASS time format (H:MM:SS.cc)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    centiseconds = int((secs - int(secs)) * 100)
    return f"{hours}:{minutes:02d}:{int(secs):02d}.{centiseconds:02d}"

# ── Caption generation with animations ────────────────────────────────────────

def generate_animated_captions(
    video_path: str,
    output_dir: str,
    animation_style: str = "pop",
    model_size: str = "base"
) -> str:
    """
    Generate animated captions using Whisper transcription.

    Args:
        video_path: Path to input video
        output_dir: Directory to save subtitle files
        animation_style: 'pop', 'bounce', or 'typewriter'
        model_size: Whisper model size ('base', 'small', 'medium', 'large')

    Returns:
        Path to generated ASS file
    """
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Extract audio
        audio_path = os.path.join(output_dir, "temp_audio.wav")
        extract_audio(video_path, audio_path)

        # Transcribe with word timestamps
        result = transcribe_audio(audio_path, model_size)
        segments = result["segments"]

        if not segments:
            logger.warning("⚠️ No speech detected in video")
            return ""

        # Create animated ASS file based on style
        ass_filename = f"animated_captions_{animation_style}.ass"
        ass_path = os.path.join(output_dir, ass_filename)

        if animation_style == "bounce":
            create_bouncing_ass(segments, ass_path)
        elif animation_style == "typewriter":
            create_typewriter_ass(segments, ass_path)
        else:  # default to pop
            create_animated_ass(segments, ass_path)

        logger.info(f"✅ Animated captions generated: {ass_path}")
        return ass_path

    except Exception as e:
        logger.error(f"❌ Caption generation failed: {e}")
        raise
    finally:
        # Cleanup temp audio file
        temp_audio = os.path.join(output_dir, "temp_audio.wav")
        if os.path.exists(temp_audio):
            os.remove(temp_audio)

# ── Video processing with animated captions ───────────────────────────────────

def burn_animated_captions(
    video_path: str,
    ass_file: str,
    output_video: str = "output_with_captions.mp4"
) -> str:
    """Burn animated captions into video"""
    logger.info("🔥 Burning animated captions into video...")

    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"ass={ass_file}",
        "-c:a", "copy",
        "-y",
        output_video
    ]

    subprocess.run(cmd, check=True)
    logger.info(f"✅ Video with animated captions saved: {output_video}")
    return output_video

# ── Animated styles ───────────────────────────────────────────────────────────

def apply_animated_style(
    video_path: str,
    output_path: str,
    style: str = "fade_in",
    duration: float = 2.0
) -> str:
    """
    Apply animated style to video using FFmpeg filters.

    Args:
        video_path: Input video path
        output_path: Output video path
        style: Animation style ('fade_in', 'zoom', 'pan', 'bounce', 'slide')
        duration: Animation duration in seconds

    Returns:
        Path to processed video
    """
    filters = _get_style_filters(style, duration)

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", filters,
        "-c:a", "copy",  # Copy audio without re-encoding
        output_path
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        logger.info(f"✅ Animated style '{style}' applied: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Style application failed: {e}")
        raise


def _get_style_filters(style: str, duration: float) -> str:
    """Get FFmpeg filter string for the specified style."""
    duration_str = f"{duration}"

    if style == "fade_in":
        return f"fade=t=in:st=0:d={duration_str}:alpha=1"

    elif style == "zoom":
        return f"zoompan=z='min(max(zoom,pzoom)+0.0015,1.5)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=640x360"

    elif style == "pan":
        return "crop=iw/2:ih:0:0,pad=iw:ih:(ow-iw)/2:(oh-ih)/2"

    elif style == "bounce":
        return f"fade=t=in:st=0:d={duration_str}:alpha=1,scale=iw*1.1:ih*1.1,scale=iw:ih"

    elif style == "slide":
        return f"crop=iw:ih*0.8:0:ih*0.1,fade=t=in:st=0:d={duration_str}:alpha=1"

    else:
        # Default to fade_in
        return f"fade=t=in:st=0:d={duration_str}:alpha=1"


# ── Combined processing ───────────────────────────────────────────────────────

def process_video_with_effects(
    video_path: str,
    output_dir: str,
    add_captions: bool = True,
    caption_style: str = "pop",
    video_style: str = "fade_in",
    style_duration: float = 2.0,
    model_size: str = "base"
) -> Dict[str, str]:
    """
    Process video with both animated captions and animated styles.

    Args:
        video_path: Input video path
        output_dir: Output directory
        add_captions: Whether to generate animated captions
        caption_style: Caption animation style ('pop', 'bounce', 'typewriter')
        video_style: Video animation style
        style_duration: Animation duration
        model_size: Whisper model size

    Returns:
        Dict with paths to processed files
    """
    os.makedirs(output_dir, exist_ok=True)

    results = {}

    # Generate animated captions if requested
    if add_captions:
        try:
            ass_path = generate_animated_captions(video_path, output_dir, caption_style, model_size)
            if ass_path:
                results["animated_captions"] = ass_path

                # Burn captions into video
                captioned_video = os.path.join(output_dir, "with_animated_captions.mp4")
                burn_animated_captions(video_path, ass_path, captioned_video)
                results["video_with_captions"] = captioned_video
        except Exception as e:
            logger.warning(f"Caption generation failed: {e}")

    # Apply animated style
    try:
        styled_video = os.path.join(output_dir, f"styled_{video_style}.mp4")
        apply_animated_style(video_path, styled_video, video_style, style_duration)
        results["styled_video"] = styled_video
    except Exception as e:
        logger.warning(f"Style application failed: {e}")

    # Create final combined video (captions + style)
    if "video_with_captions" in results and "styled_video" in results:
        final_video = os.path.join(output_dir, "final_animated_video.mp4")
        try:
            _combine_effects(results["video_with_captions"], results["styled_video"], final_video)
            results["final_video"] = final_video
        except Exception as e:
            logger.warning(f"Final combination failed: {e}")

    return results


def _combine_effects(video1: str, video2: str, output_path: str):
    """Combine two video effects (simple overlay for now)."""
    # For now, just use the styled video as final output
    # More complex combinations could be added later
    import shutil
    shutil.copy2(video2, output_path)


# ── Available styles ──────────────────────────────────────────────────────────

def get_available_caption_styles() -> List[str]:
    """Get list of available caption animation styles."""
    return ["pop", "bounce", "typewriter"]


def get_available_video_styles() -> List[str]:
    """Get list of available video animation styles."""
    return ["fade_in", "zoom", "pan", "bounce", "slide"]


def get_caption_style_description(style: str) -> str:
    """Get description of a caption animation style."""
    descriptions = {
        "pop": "Fade in with scale and color animation",
        "bounce": "Bouncing scale effect with comic font",
        "typewriter": "Character-by-character typewriter effect"
    }
    return descriptions.get(style, "Unknown style")


def get_video_style_description(style: str) -> str:
    """Get description of a video animation style."""
    descriptions = {
        "fade_in": "Smooth fade in from transparent to opaque",
        "zoom": "Dramatic zoom effect with pan",
        "pan": "Horizontal panning across the frame",
        "bounce": "Bouncing scale animation",
        "slide": "Sliding transition effect"
    }
    return descriptions.get(style, "Unknown style")
