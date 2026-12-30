"""Offline routing and contract checks for HappyWan on fal (no network)."""

import json

import pytest
from jsonschema import Draft202012Validator, ValidationError

from tools.video.happywan_fal_video import HappyWanFalVideo
from tools.video.video_selector import VideoSelector

MODELS = {"happywan": "", "happywan-prime": "prime/"}


def test_public_schema_and_metadata():
    tool = HappyWanFalVideo()
    Draft202012Validator.check_schema(tool.input_schema)
    assert tool.agent_skills and tool.retry_policy.max_retries == 0
    assert tool.input_schema["properties"]["model"]["enum"] == list(MODELS)
    info = tool.get_info()
    assert info["hosting_provider"] == "fal.ai"
    assert info["model_catalog"]["happywan-prime"]["verified_on"] == "2026-12-14"
    with pytest.raises(Exception):
        tool.estimate_cost({"model": "happywan", "prompt": "x"})


@pytest.mark.parametrize("model,prefix", MODELS.items())
def test_each_operation_routes_to_its_exact_endpoint(model, prefix):
    tool = HappyWanFalVideo()
    _, op, endpoint, payload = tool.build_request(
        {"model": model, "prompt": "Lanterns over a river", "duration": 45, "audio": True}
    )
    assert op == "text_to_video"
    assert endpoint == f"alibaba/happy-wan/{prefix}text-to-video"
    assert payload["duration"] == 45 and payload["audio"] is True

    _, op, endpoint, payload = tool.build_request(
        {
            "model": model,
            "prompt": "Slow push in",
            "image_url": "https://example.com/first.png",
            "end_image_url": "https://example.com/last.png",
        }
    )
    assert op == "image_to_video"
    assert endpoint == f"alibaba/happy-wan/{prefix}image-to-video"
    assert payload["start_image_url"] == "https://example.com/first.png"
    assert payload["end_image_url"] == "https://example.com/last.png"

    _, op, endpoint, payload = tool.build_request(
        {
            "model": model,
            "operation": "reference_to_video",
            "prompt": "Character from @Image1 walks in",
            "reference_image_urls": ["https://example.com/ref.png"],
            "reference_audio_urls": ["https://example.com/voice.mp3"],
        }
    )
    assert endpoint == f"alibaba/happy-wan/{prefix}reference-to-video"
    assert payload["reference_audio_urls"] == ["https://example.com/voice.mp3"]


def test_local_first_frame_is_sent_as_data_uri(tmp_path):
    image = tmp_path / "first.png"
    image.write_bytes(b"frame")
    _, op, _, payload = HappyWanFalVideo().build_request(
        {"model": "happywan", "prompt": "x", "image_path": str(image)}
    )
    assert op == "image_to_video"
    assert payload["start_image_url"].startswith("data:image/png;base64,")


def test_contract_limits_are_enforced():
    tool = HappyWanFalVideo()
    with pytest.raises(ValidationError):
        tool.build_request({"model": "happywan", "prompt": "x", "duration": 46})
    with pytest.raises(ValidationError):
        tool.build_request({"model": "happywan", "prompt": "x", "resolution": "4k"})
    with pytest.raises(ValueError):
        # Reference URLs belong to reference_to_video, not text_to_video.
        tool.build_request(
            {
                "model": "happywan",
                "operation": "text_to_video",
                "prompt": "x",
                "reference_image_urls": ["https://example.com/r.png"],
            }
        )
    with pytest.raises(ValueError):
        tool.build_request({"model": "wan-3.0", "prompt": "x"})


def test_execute_submits_polls_and_downloads(monkeypatch, tmp_path):
    import tools.fal_media as fal_media

    monkeypatch.setenv("FAL_KEY", "test")
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append((method, url, kwargs.get("json")))
        if method == "POST":
            return {
                "request_id": "r1",
                "status_url": "https://queue.fal.run/alibaba/happy-wan/requests/r1/status",
                "response_url": "https://queue.fal.run/alibaba/happy-wan/requests/r1",
            }
        if url.endswith("/status"):
            return {"status": "COMPLETED"}
        return {"video": {"url": "https://v3.fal.media/out.mp4"}}

    def fake_download(url, path):
        path.write_bytes(b"mp4")
        return str(path)

    monkeypatch.setattr(fal_media, "request_json", fake_request)
    monkeypatch.setattr(fal_media, "download", fake_download)
    monkeypatch.setattr(fal_media, "poll", lambda fn, **kw: fn())
    job_path = tmp_path / "job.json"
    result = HappyWanFalVideo().execute(
        {
            "model": "happywan-prime",
            "prompt": "x",
            "resolution": "720p",
            "output_path": str(tmp_path / "out.mp4"),
            "job_path": str(job_path),
        }
    )
    assert result.success, result.error
    assert calls[0][1] == "https://queue.fal.run/alibaba/happy-wan/prime/text-to-video"
    assert result.cost_usd is None and result.data["cost_status"] == "unquoted"
    assert json.loads(job_path.read_text())["tool"] == "happywan_fal_video"


def test_exact_model_routes_through_video_selector(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "test")
    selector = VideoSelector()
    candidates = selector._filter_candidates(
        {"model": "happywan", "prompt": "x"}, selector._providers()
    )
    assert [t.name for t in candidates] == ["happywan_fal_video"]
