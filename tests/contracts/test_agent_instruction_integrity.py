from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def test_music_plans_discover_all_music_capabilities() -> None:
    instruction_files = [
        "AGENT_GUIDE.md",
        "skills/pipelines/cinematic/idea-director.md",
        "skills/pipelines/cinematic/proposal-director.md",
        "skills/pipelines/documentary-montage/idea-director.md",
        "skills/pipelines/explainer/proposal-director.md",
    ]

    for relative_path in instruction_files:
        text = _read(relative_path)
        for capability in ("music_library", "music_search", "music_generation"):
            assert f'get_by_capability("{capability}")' in text, (
                f"{relative_path} omits the {capability!r} music source"
            )


def test_explainer_directors_do_not_reference_fictitious_submit_functions() -> None:
    for stage in ("idea", "script", "scene"):
        text = _read(f"skills/pipelines/explainer/{stage}-director.md")
        assert "handle_explainer_" not in text


def test_bfl_api_skill_no_secret_echoing_or_chat_credentials() -> None:
    bfl_skill_files = [
        ".agents/skills/bfl-api/SKILL.md",
        ".claude/skills/bfl-api/SKILL.md",
        ".agents/skills/bfl-api/references/api-key-setup.md",
        ".claude/skills/bfl-api/references/api-key-setup.md",
    ]

    for relative_path in bfl_skill_files:
        text = _read(relative_path)
        assert "echo $BFL_API_KEY" not in text, f"{relative_path} echoes $BFL_API_KEY"
        assert "Paste it here" not in text, f"{relative_path} requests raw API key in chat"
        assert "ask the user" not in text.lower() or "paste" not in text.lower(), f"{relative_path} asks for key paste in chat"
        for line in text.splitlines():
            if "grep" in line and "BFL_API_KEY" in line and ".env" in line:
                assert "grep -q" in line or "$(grep" in line, (
                    f"{relative_path} prints BFL_API_KEY from .env: {line.strip()}"
                )

