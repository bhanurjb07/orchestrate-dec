"""Video frames and image downscaling with the ffmpeg binary that ships in imageio-ffmpeg.

Nothing is installed system-wide: imageio_ffmpeg.get_ffmpeg_exe() points at the bundled binary.

- probe_video(path): duration and frame size.
- select_timestamps(duration_ms, windows): which frames to look at. One per second for videos up to
  20 s, every 2 s for longer ones, plus the start and end of every segment window; at most 24.
  Segment boundaries are kept first (they are what the evidence cites), then the regular grid fills
  the remaining slots evenly.
- extract_frames(path, timestamps_ms): (timestamp_ms, JPEG bytes), long side at most 768 px.
- image_jpeg(path): a still image as JPEG with the same size limit.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable, Sequence

import imageio_ffmpeg

MAX_SIDE = 768
MAX_FRAMES = 24
SHORT_VIDEO_MS = 20_000
END_MARGIN_MS = 100  # a frame exactly at the end often does not decode; step back a little
SCALE = f"scale=w='min({MAX_SIDE},iw)':h='min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease"


def probe_video(path: Path | str) -> dict:
    """{"duration_s", "size": [w, h], "fps"} read from the container header (no full decode)."""
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(reader)
    finally:
        reader.close()
    return {"duration_s": float(meta.get("duration") or 0.0), "size": list(meta.get("size") or (0, 0)),
            "fps": float(meta.get("fps") or 0.0)}


def _evenly(values: Sequence[int], k: int) -> list[int]:
    """k values spread evenly over a sorted sequence, first and last included."""
    if k <= 0:
        return []
    if len(values) <= k:
        return list(values)
    if k == 1:
        return [values[0]]
    return [values[round(i * (len(values) - 1) / (k - 1))] for i in range(k)]


def select_timestamps(duration_ms: int, windows: Iterable[tuple[int, int]] = (), cap: int = MAX_FRAMES) -> list[int]:
    """Frame times in ms, sorted and unique, at most `cap`."""
    duration_ms = max(int(duration_ms), 0)
    last = max(duration_ms - END_MARGIN_MS, 0)
    step = 1000 if duration_ms <= SHORT_VIDEO_MS else 2000
    grid = list(range(0, last + 1, step)) or [0]
    boundaries = sorted({min(max(int(t), 0), last) for start, end in windows for t in (start, end)})
    if len(boundaries) >= cap:
        return _evenly(boundaries, cap)
    rest = [t for t in grid if t not in set(boundaries)]
    return sorted(set(boundaries) | set(_evenly(rest, cap - len(boundaries))))


def _ffmpeg_jpeg(args: list[str]) -> bytes:
    """Run the bundled ffmpeg and return the single JPEG it writes to stdout."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *args,
           "-frames:v", "1", "-vf", SCALE, "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    done = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({done.returncode}): {done.stderr.decode('utf-8', 'replace')[-300:]}")
    return done.stdout


def extract_frames(video_path: Path | str, timestamps_ms: Iterable[int]) -> list[tuple[int, bytes]]:
    """(timestamp_ms, JPEG bytes) for each timestamp that decodes; long side at most 768 px."""
    frames = []
    for t in timestamps_ms:
        jpeg = _ffmpeg_jpeg(["-ss", f"{t / 1000:.3f}", "-i", str(video_path)])
        if jpeg:
            frames.append((int(t), jpeg))
    return frames


def image_jpeg(image_path: Path | str) -> bytes:
    """A still image as JPEG bytes, long side at most 768 px (smaller images are not enlarged)."""
    return _ffmpeg_jpeg(["-i", str(image_path)])


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a baseline or progressive JPEG's SOF marker."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    raise ValueError("no SOF marker found")


def timecode(ms: int) -> str:
    """MM:SS for a time in milliseconds (seconds rounded down)."""
    seconds = max(int(ms), 0) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
