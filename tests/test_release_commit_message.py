"""Release commit contract: the semantic-release bump commit must not be parsed as a feature.

better-semantic-release parses its own release commit; a ``feat(release):`` subject
makes every release (even beta/patch) bump the minor version. Keep it ``chore``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_release_commit_message_is_chore() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    message = data["tool"]["semantic_release"]["commit_message"]
    assert message.startswith("chore(release):"), message
    assert "{version}" in message
