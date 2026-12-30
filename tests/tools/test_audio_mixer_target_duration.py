import shutil
import subprocess
import math
import struct
import wave
from pathlib import Path

import pytest

from tools.audio.audio_mixer import AudioMixer


pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)


def _tone(path: Path, frequency: int, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"sine=frequency={frequency}:duration={duration}", str(path),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )


def _duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    return float(result.stdout.strip())


def _tail_rms(path: Path, start_seconds: float, end_seconds: float) -> float:
    with wave.open(str(path), "rb") as handle:
        sample_width = handle.getsampwidth()
        assert sample_width == 2
        frame_rate = handle.getframerate()
        handle.setpos(int(start_seconds * frame_rate))
        raw = handle.readframes(int((end_seconds - start_seconds) * frame_rate))
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def test_full_mix_can_pin_the_composition_length(tmp_path) -> None:
    speech = tmp_path / "speech.wav"
    music = tmp_path / "music.wav"
    output = tmp_path / "mix.wav"
    _tone(speech, 440, 1)
    _tone(music, 220, 3)

    result = AudioMixer().execute({
        "operation": "full_mix",
        "tracks": [
            {"path": str(speech), "role": "speech"},
            {"path": str(music), "role": "music"},
        ],
        "ducking": {"enabled": True},
        "normalize": False,
        "target_duration": 3,
        "output_path": str(output),
    })

    assert result.success, result.error
    assert result.data["target_duration"] == 3
    assert _duration(output) == pytest.approx(3.0, abs=0.15)
    assert _tail_rms(output, 2.0, 2.5) > 100


@pytest.mark.parametrize("target", [0, -1, "not-a-number"])
def test_full_mix_rejects_invalid_target_duration(tmp_path, target) -> None:
    tone = tmp_path / "tone.wav"
    _tone(tone, 440, 0.25)

    result = AudioMixer().execute({
        "operation": "full_mix",
        "tracks": [{"path": str(tone), "role": "speech"}],
        "target_duration": target,
        "output_path": str(tmp_path / "mix.wav"),
    })

    assert result.success is False
    assert "target_duration" in result.error


def test_full_mix_target_duration_is_stable_across_runs(tmp_path) -> None:
    # Several short tracks of different lengths: FFmpeg cut the mix, or only
    # its music, at 2 s or 3 s at random for the same inputs. Repeat the same mix
    # so a nondeterministic cut shows up, and measure the tail as well as the
    # length: a padded but silent tail has the right duration.
    speech = tmp_path / "speech.wav"
    music = tmp_path / "music.wav"
    sfx = tmp_path / "sfx.wav"
    _tone(speech, 440, 2)
    _tone(music, 220, 6)
    _tone(sfx, 880, 1)
    tracks = [
        {"path": str(speech), "role": "speech"},
        {"path": str(speech), "role": "speech", "start_seconds": 1},
        {"path": str(music), "role": "music"},
        {"path": str(sfx), "role": "sfx"},
    ]

    durations = []
    tails = []
    for run in range(8):
        output = tmp_path / f"mix_{run}.wav"
        result = AudioMixer().execute({
            "operation": "full_mix",
            "tracks": tracks,
            "ducking": {"enabled": True, "attack_ms": 100, "release_ms": 200},
            "normalize": False,
            "target_duration": 6,
            "output_path": str(output),
        })
        assert result.success, result.error
        durations.append(round(_duration(output), 2))
        tails.append(round(_tail_rms(output, 4.0, 5.5)))

    assert durations == [pytest.approx(6.0, abs=0.05)] * len(durations), durations
    assert all(tail > 100 for tail in tails), tails


def test_full_mix_keeps_music_until_a_target_shorter_than_the_tracks(tmp_path) -> None:
    # Trimming the ducking key at the target cut up to ~0.2 s of music before it,
    # at random. The speech is near-silent so it cannot hide the missing music.
    speech = tmp_path / "speech.wav"
    music = tmp_path / "music.wav"
    sfx = tmp_path / "sfx.wav"
    _tone(speech, 440, 8)
    _tone(music, 220, 10)
    _tone(sfx, 880, 1)

    tails = []
    for run in range(12):
        output = tmp_path / f"mix_{run}.wav"
        result = AudioMixer().execute({
            "operation": "full_mix",
            "tracks": [
                {"path": str(speech), "role": "speech", "volume": 0.01},
                {"path": str(music), "role": "music"},
                {"path": str(sfx), "role": "sfx"},
            ],
            "ducking": {"enabled": True, "attack_ms": 100, "release_ms": 200},
            "normalize": False,
            "target_duration": 4,
            "output_path": str(output),
        })
        assert result.success, result.error
        assert _duration(output) == pytest.approx(4.0, abs=0.05)
        tails.append(round(_tail_rms(output, 3.91, 3.99)))

    assert all(tail > 100 for tail in tails), tails


@pytest.mark.parametrize("start_seconds", [0, 1])
@pytest.mark.parametrize("ducking", [True, False])
def test_full_mix_with_an_empty_first_track_keeps_the_music(
    tmp_path, monkeypatch, ducking, start_seconds
) -> None:
    # Padding a track that has no samples must not keep FFmpeg running forever,
    # nor silence the other tracks. The timeout ends a runaway mix, and MP3
    # keeps its output small.
    empty = tmp_path / "empty.wav"
    music = tmp_path / "music.wav"
    output = tmp_path / "mix.mp3"
    with wave.open(str(empty), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
    _tone(music, 220, 6)

    mixer = AudioMixer()
    run_command = mixer.run_command
    monkeypatch.setattr(
        mixer, "run_command", lambda cmd, **kwargs: run_command(cmd, **{**kwargs, "timeout": 10})
    )
    result = mixer.execute({
        "operation": "full_mix",
        "tracks": [
            {"path": str(empty), "role": "speech", "start_seconds": start_seconds},
            {"path": str(music), "role": "music"},
        ],
        "ducking": {"enabled": ducking},
        "normalize": False,
        "target_duration": 6,
        "output_path": str(output),
    })

    assert result.success, result.error
    assert _duration(output) == pytest.approx(6.0, abs=0.1)
    decoded = tmp_path / "mix.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(output), str(decoded)],
        capture_output=True, check=True, timeout=30,
    )
    assert _tail_rms(decoded, 4.0, 5.5) > 100
