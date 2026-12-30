"""Stitching must keep a fractional source frame rate, verified through native FFmpeg."""

import json
import shutil
import subprocess
from fractions import Fraction

import pytest

from tools.video.video_stitch import VideoStitch

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def _clip(path, rate):
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=64x48:rate={rate}:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2",
        "-shortest", str(path),
    ], check=True, capture_output=True)
    return str(path)


def _frame_duration(path):
    """How long one frame stays on screen, read from the first video packet."""
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
        "-show_entries", "stream=time_base:packet=duration", "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    data = json.loads(probe.stdout)
    return Fraction(data["streams"][0]["time_base"]) * int(data["packets"][0]["duration"])


@pytest.mark.parametrize("rate", ["30000/1001", "24000/1001", "30/1"])
@pytest.mark.parametrize("options", [
    {"transition": "crossfade"},
    {"transition": "fade"},
    {"transition": "cut", "auto_normalize": True},
])
def test_stitch_keeps_the_source_frame_rate(tmp_path, rate, options):
    clips = [_clip(tmp_path / f"clip{index}.mp4", rate) for index in range(2)]
    output = tmp_path / "stitched.mp4"

    result = VideoStitch().execute({
        "operation": "stitch", "clips": clips, "output_path": str(output),
        "preset": "ultrafast", **options,
    })

    assert result.success, result.error
    assert _frame_duration(clips[0]) == 1 / Fraction(rate)
    assert _frame_duration(output) == 1 / Fraction(rate)
