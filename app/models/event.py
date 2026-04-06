class FramesReadyEvent:
    def __init__(self, data):
        self.event_type = data.get("event_type")
        self.video_key = data.get("video_key")
        self.frames = data.get("frames", [])


class AIProcessEvent:
    def __init__(self, data):
        self.event_type = data.get("event_type")
        self.video_id = data.get("video_id")
        self.s3_key = data.get("s3_key")
        self.metadata = data.get("metadata", {})
        self.caption_style = data.get("caption_style", self.metadata.get("caption_style", "modern"))
        self.caption_animation = data.get("caption_animation", self.metadata.get("caption_animation", "fade_scale"))
        self.video_style = data.get("video_style", self.metadata.get("video_style", "fade_in"))
        self.whisper_model = data.get("whisper_model", self.metadata.get("whisper_model", "base"))