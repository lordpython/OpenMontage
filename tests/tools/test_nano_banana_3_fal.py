"""Offline routing and contract checks for Nano Banana 3 on fal (no network)."""

import pytest
from jsonschema import ValidationError

from tools.graphics.gemini_fal_image import GeminiFalImage
from tools.graphics.image_selector import ImageSelector


def test_nano_banana_3_is_exposed_without_changing_default():
    tool = GeminiFalImage()
    enum = tool.input_schema["properties"]["model"]["enum"]
    assert "gemini-nano-banana-3" in enum
    assert tool.input_schema["properties"]["model"]["default"] == "gemini-3-pro-image"
    catalog = tool.get_info()["model_catalog"]["gemini-nano-banana-3"]
    assert catalog["verified_on"] == "2026-12-14"
    assert catalog["pricing_status"] == "quote_required"


def test_nano_banana_3_generate_route_and_new_controls():
    model, op, endpoint, payload = GeminiFalImage().build_request(
        {
            "model": "gemini-nano-banana-3",
            "prompt": "A paper boat on a pond",
            "resolution": "8K",
            "thinking_level": "high",
            "background": "transparent",
        }
    )
    assert (model, op, endpoint) == (
        "gemini-nano-banana-3",
        "generate",
        "google/nano-banana-3",
    )
    assert payload["resolution"] == "8K"
    assert payload["thinking_level"] == "high"


def test_nano_banana_3_edit_route_with_local_reference(tmp_path):
    image = tmp_path / "ref.png"
    image.write_bytes(b"ref")
    _, op, endpoint, payload = GeminiFalImage().build_request(
        {
            "model": "gemini-nano-banana-3",
            "prompt": "Make it dusk",
            "image_path": str(image),
            "mask_url": "https://example.com/mask.png",
        }
    )
    assert op == "edit" and endpoint == "google/nano-banana-3/edit"
    assert payload["image_urls"][0].startswith("data:image/png;base64,")
    assert payload["mask_url"] == "https://example.com/mask.png"


def test_nano_banana_3_rejects_values_outside_its_contract():
    with pytest.raises(ValidationError):
        GeminiFalImage().build_request(
            {"model": "gemini-nano-banana-3", "prompt": "x", "resolution": "16K"}
        )
    with pytest.raises(ValidationError):
        GeminiFalImage().build_request(
            {
                "model": "gemini-nano-banana-3",
                "prompt": "x",
                "provider_params": {"invented_field": 1},
            }
        )
    # Mask is an edit-only input on this model.
    with pytest.raises(ValueError):
        GeminiFalImage().build_request(
            {
                "model": "gemini-nano-banana-3",
                "operation": "generate",
                "prompt": "x",
                "mask_path": "missing.png",
            }
        )


def test_exact_model_routes_through_image_selector(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "test")
    selector = ImageSelector()
    candidates = selector._filter_candidates(
        {"model": "gemini-nano-banana-3", "prompt": "x"}, selector._providers()
    )
    assert [t.name for t in candidates] == ["gemini_fal_image"]
