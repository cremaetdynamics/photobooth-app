from enum import Enum


class ProcessingTarget(str, Enum):
    """Defines the target for media processing, which can be a still image, a preview image, or a
    stream frame."""

    STILL = "still"
    """Target for high-quality still images."""
    PREVIEW = "preview"
    """Target for lower-resolution preview images."""
    STREAM = "stream"
    """Target for real-time stream frames, which may require faster processing and lower quality."""
