import mimetypes

import pytest

import tools


@pytest.mark.parametrize("extension, media_type", sorted(tools._MEDIA_TYPES.items()))
def test_missing_media_types_are_registered(monkeypatch, extension, media_type):
    # Simulate a Windows registry without the entry, as on Python < 3.13.
    db = mimetypes.MimeTypes()
    for strict in (True, False):
        db.types_map[strict].pop(extension, None)
    monkeypatch.setattr(mimetypes, "_db", db)
    assert mimetypes.guess_type("clip" + extension)[0] is None

    tools._register_missing_media_types()

    assert mimetypes.guess_type("clip" + extension)[0] == media_type


def test_existing_media_types_are_not_overridden(monkeypatch):
    db = mimetypes.MimeTypes()
    db.add_type("audio/x-flac", ".flac")
    monkeypatch.setattr(mimetypes, "_db", db)

    tools._register_missing_media_types()

    assert mimetypes.guess_type("song.flac")[0] == "audio/x-flac"


def test_local_image_uses_webp_media_type(tmp_path):
    from tools.schema_media import local_image

    image = tmp_path / "frame.webp"
    image.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")

    assert local_image(image).startswith("data:image/webp;base64,")
