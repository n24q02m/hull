"""dspy >= 3.5 native lm15 routing tests (no litellm)."""

from __future__ import annotations

import sys

import dspy
import pytest

from hull_core.llm import OPENROUTER_API_BASE, ZDRUnavailableError
from hull_core.llm.dspy_lm import _routed_model, build_lm


def test_routed_model_preserves_native_and_defaults_to_openrouter():
    assert _routed_model("z-ai/glm-5") == ("openrouter", "openrouter/z-ai/glm-5")
    assert _routed_model("openrouter/anthropic/claude-sonnet-4") == (
        "openrouter",
        "openrouter/anthropic/claude-sonnet-4",
    )
    assert _routed_model("openrouter:z-ai/glm-5") == ("openrouter", "openrouter:z-ai/glm-5")
    assert _routed_model("typesafe/jev-1.13") == ("typesafe", "typesafe/jev-1.13")
    assert _routed_model("openai/gpt-4o") == ("openai", "openai/gpt-4o")
    assert _routed_model("gpt-4o-mini") == ("openrouter", "openrouter/gpt-4o-mini")


def test_build_lm_uses_native_lm15_without_litellm(monkeypatch):
    monkeypatch.setenv("HULL_OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("HULL_LLM_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    lm = build_lm(
        "z-ai/glm-5",
        temperature=0.2,
        top_p=0.95,
        max_tokens=256,
    )
    assert isinstance(lm, dspy.LM)
    assert lm.model == "openrouter/z-ai/glm-5"
    assert lm.kwargs["api_key"] == "sk-or-test"
    assert lm.kwargs["api_base"] == OPENROUTER_API_BASE
    assert lm.kwargs["extra_body"] == {"provider": {"data_collection": "deny"}}
    assert lm.engine == "lm15"
    assert "litellm" not in sys.modules

    lm_no_zdr = build_lm("typesafe/jev-1.13", temperature=0.0, top_p=1.0, zdr=False)
    assert lm_no_zdr.model == "typesafe/jev-1.13"
    assert "extra_body" not in lm_no_zdr.kwargs


def test_build_lm_zdr_fail_closed(monkeypatch):
    monkeypatch.setenv("HULL_OPENROUTER_API_KEY", "sk-or-test")
    with pytest.raises(ZDRUnavailableError, match="data_collection='deny'"):
        build_lm(
            "z-ai/glm-5",
            temperature=0.2,
            top_p=0.95,
            extra_body={"provider": {"data_collection": "allow"}},
        )

    with pytest.raises(ZDRUnavailableError, match="mapping"):
        build_lm(
            "z-ai/glm-5",
            temperature=0.2,
            top_p=0.95,
            extra_body={"provider": "allow"},
        )

    with pytest.raises(ZDRUnavailableError, match="extra_body to be a mapping"):
        build_lm(
            "z-ai/glm-5",
            temperature=0.2,
            top_p=0.95,
            extra_body="invalid",
        )

    lm_explicit = build_lm(
        "z-ai/glm-5",
        temperature=0.2,
        top_p=0.95,
        extra_body={"provider": {"data_collection": "deny"}},
    )
    assert lm_explicit.kwargs["extra_body"] == {"provider": {"data_collection": "deny"}}

    lm_override = build_lm(
        "z-ai/glm-5",
        temperature=0.2,
        top_p=0.95,
        zdr=False,
        extra_body={"provider": {"data_collection": "allow"}},
    )
    assert lm_override.kwargs["extra_body"] == {"provider": {"data_collection": "allow"}}
