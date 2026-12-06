"""DSPy LM integration using dspy >= 3.5 native lm15 routing (no litellm)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import dspy

from hull_core.llm.transport import OPENROUTER_API_BASE, ZDRUnavailableError, provider_params


def _routed_model(model: str) -> tuple[str, str]:
    """Normalize a model string for dspy >= 3.5 native lm15 routing."""
    if model.startswith(("openrouter/", "openrouter:")):
        return "openrouter", model
    if model.startswith(("typesafe/", "typesafe:")):
        return "typesafe", model
    if "/" not in model and ":" not in model:
        return "openrouter", f"openrouter/{model}"
    head = model.split(":", 1)[0] if ":" in model and "/" not in model.split(":", 1)[0] else model.split("/", 1)[0]
    from dspy._vendor.lm15.router import LITELLM_PROVIDER_PREFIXES

    if head in LITELLM_PROVIDER_PREFIXES:
        return head, model
    return "openrouter", f"openrouter/{model}"


def build_lm(
    model: str,
    *,
    env_prefix: str = "HULL_",
    temperature: float,
    top_p: float,
    max_tokens: int | None = None,
    engine: Any = "lm15",
    zdr: bool = True,
    **kwargs: Any,
) -> dspy.LM:
    """Build a ``dspy.LM`` using dspy >= 3.5 native ``lm15`` routing."""
    provider, routed = _routed_model(model)
    params = provider_params(provider, env_prefix=env_prefix)
    merged: dict[str, Any] = {**params, **kwargs}
    if provider == "openrouter":
        merged.setdefault("api_base", OPENROUTER_API_BASE)
        if zdr:
            extra_body_raw = merged.get("extra_body")
            if extra_body_raw is not None and not isinstance(extra_body_raw, Mapping):
                raise ZDRUnavailableError("strict ZDR requires extra_body to be a mapping")
            extra_body = dict(extra_body_raw or {})
            prov_raw = extra_body.get("provider")
            if prov_raw is not None and not isinstance(prov_raw, Mapping):
                raise ZDRUnavailableError("strict ZDR requires extra_body.provider to be a mapping")
            prov = dict(prov_raw or {})
            dc = prov.get("data_collection")
            if dc is not None and str(dc).lower() != "deny":
                raise ZDRUnavailableError("strict ZDR requires provider.data_collection='deny'")
            prov["data_collection"] = "deny"
            extra_body["provider"] = prov
            merged["extra_body"] = extra_body
    return dspy.LM(
        routed,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        engine=engine,
        **merged,
    )
