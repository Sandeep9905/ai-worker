#!/usr/bin/env python3
"""
Test script for animated video effects service
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from app.services.video_effects import (
    get_available_caption_styles,
    get_available_video_styles,
    get_caption_style_description,
    get_video_style_description,
    format_ass_time
)

def test_styles():
    """Test available styles"""
    caption_styles = get_available_caption_styles()
    video_styles = get_available_video_styles()

    print("🎭 Available Caption Animation Styles:")
    for style in caption_styles:
        desc = get_caption_style_description(style)
        print(f"  • {style}: {desc}")

    print("\n🎬 Available Video Animation Styles:")
    for style in video_styles:
        desc = get_video_style_description(style)
        print(f"  • {style}: {desc}")

def test_ass_time_formatting():
    """Test ASS timestamp formatting"""
    test_cases = [
        (0, "0:00:00.00"),
        (1.5, "0:00:01.50"),
        (65.5, "0:01:05.50"),
        (3661.123, "1:01:01.12"),
    ]

    print("\n⏰ Testing ASS Timestamp Formatting:")
    for seconds, expected in test_cases:
        result = format_ass_time(seconds)
        status = "✅" if result == expected else "❌"
        print(f"  {status} {seconds}s -> {result} (expected: {expected})")

def test_sample_ass_generation():
    """Test sample ASS subtitle generation"""
    from app.services.video_effects import _segments_to_srt

    # Mock transcript segments
    segments = [
        {"start": 0.0, "end": 3.5, "text": "Hello world!"},
        {"start": 3.5, "end": 7.2, "text": "This is a test video."},
        {"start": 7.2, "end": 10.8, "text": "Thank you for watching."},
    ]

    # Convert to proper format
    from app.services.video_embedding import TranscriptSegment
    proper_segments = [
        TranscriptSegment(start=s["start"], end=s["end"], text=s["text"])
        for s in segments
    ]

    srt_content = _segments_to_srt(proper_segments)
    print("\n📝 Sample SRT Generation:")
    print("=" * 50)
    print(srt_content[:200] + "..." if len(srt_content) > 200 else srt_content)
    print("=" * 50)

if __name__ == "__main__":
    test_styles()
    test_ass_time_formatting()
    test_sample_ass_generation()
    print("\n🎉 All tests completed!")