"""Offline routing and contract checks for GPT Image 2.6 on fal (no network)."""

import pytest
from jsonschema import ValidationError

from tools.graphics.image_selector import ImageSelector
from tools.graphics.openai_fal_image import OpenAIFalImage

VARIANTS = ("flare", "sunburst")


def test_gpt_image_2_6_is_exposed_without_changing_default():
    tool = OpenAIFalImage()
    model = tool.input_schema["properties"]["model"]
    for v in VARIANTS:
        assert f"gpt-image-2.6-{v}" in model["enum"]
        assert f"gpt-image-2.5-{v}" in model["enum"]
    assert model["default"] == "gpt-image-2.5-flare"
    info = tool.get_info()["model_catalog"]["gpt-image-2.6-sunburst"]
    assert info["verified_on"] == "2026-12-14"


@pytest.mark.parametrize("variant", VARIANTS)
def test_gpt_image_2_6_generate_and_edit_routes(variant, tmp_path):
    tool = OpenAIFalImage()
    model = f"gpt-image-2.6-{variant}"
    _, op, endpoint, payload = tool.build_request(
        {
            "model": model,
            "prompt": "Poster with the word OPEN",
            "quality": "max",
            "provider_params": {"reasoning_effort": "high"},
        }
    )
    assert op == "generate"
    assert endpoint == f"openai/gpt-image-2.6/{variant}/text-to-image"
    assert payload["quality"] == "max"

    image = tmp_path / "in.png"
    image.write_bytes(b"in")
    _, op, endpoint, payload = tool.build_request(
        {
            "model": model,
            "prompt": "Change the sky",
            "image_path": str(image),
            "mask_url": "https://example.com/mask.png",
        }
    )
    assert op == "edit"
    assert endpoint == f"openai/gpt-image-2.6/{variant}/edit"
    assert payload["image_urls"][0].startswith("data:image/png;base64,")


def test_gpt_image_2_6_rejects_values_outside_its_contract():
    tool = OpenAIFalImage()
    with pytest.raises(ValidationError):
        tool.build_request(
            {"model": "gpt-image-2.6-flare", "prompt": "x", "quality": "ultra"}
        )
    with pytest.raises(ValidationError):
        # markup_image_url is edit-only in the published contract.
        tool.build_request(
            {
                "model": "gpt-image-2.6-flare",
                "operation": "generate",
                "prompt": "x",
                "provider_params": {"markup_image_url": "https://example.com/m.png"},
            }
        )
    with pytest.raises(ValueError):
        tool.build_request({"model": "gpt-image-2.7-flare", "prompt": "x"})


def test_gpt_image_2_5_routes_unchanged():
    _, _, endpoint, _ = OpenAIFalImage().build_request(
        {"model": "gpt-image-2.5-sunburst", "prompt": "x"}
    )
    assert endpoint == "openai/gpt-image-2.5/sunburst/text-to-image"


def test_exact_model_routes_through_image_selector(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "test")
    selector = ImageSelector()
    candidates = selector._filter_candidates(
        {"model": "gpt-image-2.6-sunburst", "prompt": "x"}, selector._providers()
    )
    assert [t.name for t in candidates] == ["openai_fal_image"]
