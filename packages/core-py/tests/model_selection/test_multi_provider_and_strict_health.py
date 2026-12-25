"""Multi-provider catalog sources, credit-weighted ranking, board 404/optional handling, and strict health checks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import hull_core.model_selection as ms
from hull_core.model_selection import (
    SOURCE_REGISTRY,
    TASKS,
    FastRetrievalLocalSource,
    ModelRegistry,
    NeonGatewayModelsSource,
    candidates,
    effective_cash_cost_1m,
    incumbent_or_slug,
    pick,
)
from hull_core.model_selection.board_aliases import NEON_MODEL_ALIASES
from hull_core.model_selection.normalize import ModelCandidate, passes_constraints
from hull_core.model_selection.sources import AaDecisionIndexV21Source, RtebHoldoutSource, SourceRecord
from hull_core.model_selection.tasks import Constraints, TaskProfile


def _load_publisher():
    script = Path(__file__).parents[4] / "scripts" / "publish_candidates.py"
    spec = importlib.util.spec_from_file_location("publish_candidates_strict_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StaticSource:
    ttl_seconds = 3600

    def __init__(self, name: str, records: dict[str, SourceRecord]) -> None:
        self.name = name
        self._records = records

    def fetch(self) -> dict[str, SourceRecord]:
        return self._records


def _or_record(
    slug: str,
    *,
    prompt: str = "0.000001",
    completion: str = "0.000002",
    zdr: bool = True,
    modality: str = "text->text",
    segments: list[str] | None = None,
) -> SourceRecord:
    return SourceRecord(
        key=slug,
        name=slug,
        raw={
            "id": slug,
            "name": slug,
            "canonical_slug": slug,
            "context_length": 128_000,
            "architecture": {"modality": modality},
            "pricing": {"prompt": prompt, "completion": completion},
            "supported_parameters": ["tools", "structured_outputs"],
            "_or_zdr_available": zdr,
            "_or_segments": segments or ["text"],
        },
    )


# --- NeonGatewayModelsSource & FastRetrievalLocalSource ----------------------


def test_neon_gateway_models_source_unconfigured_is_fail_open(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "HULL_NEON_AI_GATEWAY_BASE_URL",
        "NEON_AI_GATEWAY_BASE_URL",
        "HULL_NEON_AI_GATEWAY_API_KEY",
        "NEON_AI_GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    src = NeonGatewayModelsSource()
    assert src.is_configured() is False
    assert src.fetch() == {}
    assert src.missing_reason == "neon_gateway_not_configured"


def test_neon_gateway_models_source_fetches_and_normalizes_aliases(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NEON_AI_GATEWAY_BASE_URL", "https://ai-gateway.neon.tech/v1/")
    monkeypatch.setenv("NEON_AI_GATEWAY_API_KEY", "neon-token")
    monkeypatch.delenv("HULL_NEON_AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("HULL_NEON_AI_GATEWAY_API_KEY", raising=False)

    payload = {
        "data": [
            {"id": "qwen35-122b-a10b", "pricing": {"prompt_per_1m": 0.4, "completion_per_1m": 1.2}},
            {"id": "glm-5-3-flash", "pricing": {"prompt": "0.0000005", "completion": "0.000001"}, "zdr_verified": True},
            {"id": "deepseek-v4-1-flash-1214-fast"},
            {"id": "neon/llama-4-maverick", "max_context_length": 256_000},
            {"id": "qwen3-embedding-0-6b"},
            {"id": ""},
            "not-a-dict",
        ]
    }
    captured: list[tuple[str, dict | None]] = []

    def fake_get_json(url: str, *, headers: dict | None = None, params=None):
        captured.append((url, headers))
        return payload

    src = NeonGatewayModelsSource()
    assert src.is_configured() is True
    with patch("hull_core.model_selection.sources._get_json", side_effect=fake_get_json):
        recs = src.fetch()

    # Without API key still fetches without Authorization header
    monkeypatch.delenv("NEON_AI_GATEWAY_API_KEY", raising=False)
    src_nokey = NeonGatewayModelsSource(base_url="https://ai-gateway.neon.tech/v1")
    seen_nokey: list[dict | None] = []
    with patch(
        "hull_core.model_selection.sources._get_json",
        side_effect=lambda _u, *, headers=None, params=None: seen_nokey.append(headers) or {"data": []},
    ):
        assert src_nokey.fetch() == {}
    assert seen_nokey == [None]

    assert captured == [("https://ai-gateway.neon.tech/v1/models", {"Authorization": "Bearer neon-token"})]
    assert set(recs) == {
        "neon/qwen35-122b-a10b",
        "neon/glm-5-3-flash",
        "neon/deepseek-v4-1-flash-1214-fast",
        "neon/llama-4-maverick",
        "neon/qwen3-embedding-0-6b",
    }
    for neon_slug in (
        "qwen35-122b-a10b",
        "glm-5-3-flash",
        "deepseek-v4-1-flash-1214-fast",
        "llama-4-maverick",
        "qwen3-embedding-0-6b",
    ):
        rec = recs[f"neon/{neon_slug}"]
        assert rec.raw["provider"] == "neon"
        assert rec.raw["canonical_slug"] == NEON_MODEL_ALIASES[neon_slug]
    assert float(recs["neon/qwen35-122b-a10b"].raw["pricing"]["prompt"]) == pytest.approx(0.4e-6)
    assert float(recs["neon/qwen35-122b-a10b"].raw["pricing"]["completion"]) == pytest.approx(1.2e-6)
    assert recs["neon/glm-5-3-flash"].raw["zdr_available"] is True
    assert recs["neon/qwen35-122b-a10b"].raw["zdr_available"] is False
    assert recs["neon/llama-4-maverick"].raw["context_length"] == 256_000
    assert recs["neon/qwen3-embedding-0-6b"].raw["architecture"]["modality"] == "text->embeddings"


def test_fastretrieval_local_source_registers_and_preserves_zero_cost():
    assert "neon_gateway_models" in SOURCE_REGISTRY
    assert "fastretrieval_local" in SOURCE_REGISTRY

    src = FastRetrievalLocalSource()
    recs = src.fetch()
    assert set(recs) == {
        "n24q02m/Qwen3-Embedding-0.6B-ONNX",
        "n24q02m/Qwen3-Reranker-0.6B-ONNX-YesNo",
    }
    for rec in recs.values():
        assert rec.raw["provider"] == "local"
        assert rec.raw["zdr_available"] is True
        assert rec.raw["pricing"] == {"prompt": "0", "completion": "0"}

    # Integrated through candidates(): local $0 cost is kept (NOT erased to None) and passes ZDR
    emb_task = TaskProfile(
        name="embedding",
        specialized_sources=("mteb_v2", "vidore_v3"),
        constraints=Constraints(require_zdr=True),
        token_mix=(1.0, 0.0, 0.0),
    )
    sources = {
        "openrouter_models": _StaticSource(
            "openrouter_models",
            {
                "qwen/qwen3-embedding-0.6b": _or_record(
                    "qwen/qwen3-embedding-0.6b",
                    prompt="0.0000001",
                    completion="0",
                    zdr=True,
                    modality="text->embeddings",
                    segments=["embeddings"],
                )
            },
        ),
        "fastretrieval_local": src,
        "mteb_v2": _StaticSource(
            "mteb_v2", {"qwen-qwen3-embedding-0-6b": SourceRecord("qwen/qwen3-embedding-0.6b", score=72.0)}
        ),
        "vidore_v3": _StaticSource(
            "vidore_v3", {"qwen-qwen3-embedding-0-6b": SourceRecord("Qwen/Qwen3-Embedding-0.6B", score=68.0)}
        ),
    }
    # Default cloud mode (include_local=False) MUST EXCLUDE local ONNX models!
    cloud_cands = candidates(emb_task, sources=sources)
    assert all(c.provider != "local" for c in cloud_cands)
    assert "n24q02m/Qwen3-Embedding-0.6B-ONNX" not in {c.or_slug for c in cloud_cands}

    # Opt-in local mode (include_local=True): local $0 cost is kept and passes ZDR
    cands = candidates(emb_task, sources=sources, include_local=True)
    by_slug = {c.or_slug: c for c in cands}
    local_cand = by_slug["n24q02m/Qwen3-Embedding-0.6B-ONNX"]
    assert local_cand.provider == "local"
    assert local_cand.cost_1m_blended == 0.0
    assert local_cand.effective_cash_cost_1m == 0.0
    assert local_cand.zdr_available is True
    assert local_cand.pareto_rank == 0  # strictly dominates paid OR route at same quality!


# --- Credit-weighted effective_cash_cost_1m & multi-provider ranking ---------


def test_effective_cash_cost_1m_discount_and_auto_revert():
    neon = ModelCandidate(or_slug="neon/glm-5-3-flash", provider="neon", cost_1m_blended=2.0)
    or_cand = ModelCandidate(or_slug="z-ai/glm-5.3-flash", provider="openrouter", cost_1m_blended=1.5)
    unknown = ModelCandidate(or_slug="neon/unpriced", provider="neon", cost_1m_blended=None)

    assert effective_cash_cost_1m(unknown, {"neon": {"credit_usd": 250.0}}) is None
    assert effective_cash_cost_1m(neon, None) == pytest.approx(2.0)
    assert effective_cash_cost_1m(or_cand, {"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}}) == pytest.approx(
        1.5
    )

    # Active credit > reserve discounts cash cost (default 0.01x -> $0.02 vs $1.50)
    active = {"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}}
    assert effective_cash_cost_1m(neon, active) == pytest.approx(0.02)

    # Custom discount_factor and clamping / bad values
    assert effective_cash_cost_1m(neon, {"neon": {"credit_usd": 50.0, "discount_factor": 0.1}}) == pytest.approx(0.2)
    assert effective_cash_cost_1m(neon, {"neon": {"credit_usd": 50.0, "cash_multiplier": "bad"}}) == pytest.approx(0.02)
    assert effective_cash_cost_1m(neon, {"neon": {"credit_usd": "bad"}}) == pytest.approx(2.0)

    # Auto-revert when credit <= min_reserve_usd
    assert effective_cash_cost_1m(neon, {"neon": {"credit_usd": 10.0, "min_reserve_usd": 10.0}}) == pytest.approx(2.0)
    assert effective_cash_cost_1m(neon, {"neon": {"credit_usd": 5.0, "min_reserve_usd": 10.0}}) == pytest.approx(2.0)

    # passes_constraints honors effective_cash_cost_1m
    neon.effective_cash_cost_1m = 0.02
    assert passes_constraints(neon, Constraints(max_cost_1m=0.5)) is True


def test_credit_weighted_ranking_prefers_neon_and_reverts_when_depleted():
    task = TaskProfile(
        name="translation",
        specialized_sources=("wmt25_gmtr", "wmt24pp"),
        aggregate_sources=(),
        constraints=Constraints(min_context=8_192),
        token_mix=(0.5, 0.5, 0.0),
    )
    neon_src = NeonGatewayModelsSource(base_url="https://ai-gateway.neon.tech/v1", api_key="k")
    neon_payload = {
        "data": [
            {
                "id": "llama-4-maverick",
                "pricing": {"prompt_per_1m": 1.2, "completion_per_1m": 1.2},  # pricier list than OR ($1.0)
                "zdr_verified": False,
            },
            {
                "id": "qwen35-122b-a10b",  # Neon-only model (not in OpenRouter stub below)
                "pricing": {"prompt_per_1m": 0.8, "completion_per_1m": 0.8},
                "zdr_verified": True,
            },
        ]
    }
    with patch("hull_core.model_selection.sources._get_json", return_value=neon_payload):
        neon_recs = neon_src.fetch()

    sources = {
        "openrouter_models": _StaticSource(
            "openrouter_models",
            {
                "meta-llama/llama-4-maverick": _or_record(
                    "meta-llama/llama-4-maverick", prompt="0.000001", completion="0.000001", zdr=True
                ),
            },
        ),
        "neon_gateway_models": _StaticSource("neon_gateway_models", neon_recs),
        "wmt25_gmtr": _StaticSource(
            "wmt25_gmtr",
            {
                "llama-4-maverick": SourceRecord("llama-4-maverick", name="Llama 4 Maverick", score=88.0),
                "qwen-qwen3-5-122b-a10b": SourceRecord("qwen/qwen3.5-122b-a10b", score=86.0),
            },
        ),
        "wmt24pp": _StaticSource(
            "wmt24pp",
            {
                "meta-llama/llama-4-maverick": SourceRecord("meta-llama/llama-4-maverick", score=85.0),
                "qwen/qwen3.5-122b-a10b": SourceRecord("qwen/qwen3.5-122b-a10b", score=84.0),
            },
        ),
    }

    # With $250 Neon credit (> $10 reserve), Neon beats cash-burning OpenRouter despite higher list price
    credits_active = {"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}}
    cands_credited = candidates(task, sources=sources, provider_credits=credits_active)
    assert cands_credited[0].provider == "neon"
    assert cands_credited[0].or_slug == "neon/llama-4-maverick"
    assert cands_credited[0].pareto_rank == 0
    best = pick(task, strategy="cheapest", sources=sources, provider_credits=credits_active)
    assert best is not None and best.provider == "neon"

    # When Neon credit drops to reserve ($10 <= $10), OpenRouter ($1.0) outranks Neon ($1.2) on llama-4-maverick
    credits_low = {"neon": {"credit_usd": 10.0, "min_reserve_usd": 10.0}}
    cands_reverted = candidates(task, sources=sources, provider_credits=credits_low)
    by_slug = {c.or_slug: c for c in cands_reverted}
    assert by_slug["meta-llama/llama-4-maverick"].pareto_rank is not None
    assert by_slug["neon/llama-4-maverick"].pareto_rank is None  # dominated by cheaper OR sibling

    # ZDR gate still drops unverified Neon even with $250 credit!
    zdr_task = TaskProfile(
        name="zdr-test",
        specialized_sources=("wmt25_gmtr", "wmt24pp"),
        constraints=Constraints(require_zdr=True),
        token_mix=(0.5, 0.5, 0.0),
    )
    zdr_cands = candidates(zdr_task, sources=sources, provider_credits=credits_active)
    zdr_slugs = [c.or_slug for c in zdr_cands]
    assert "neon/llama-4-maverick" not in zdr_slugs  # zdr_verified=False blocked
    assert "neon/qwen35-122b-a10b" in zdr_slugs  # zdr_verified=True allowed
    assert "meta-llama/llama-4-maverick" in zdr_slugs


# --- ModelRegistry multi-provider promote() ----------------------------------


def test_registry_promote_preserves_candidate_provider(tmp_path: Path):
    path = tmp_path / "model_rankings.json"
    path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "openrouter_slug": "openai/gpt-5",
                        "provider": "openrouter",
                        "active": True,
                        "chain_position": 0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry.load(path)
    neon_cand = ModelCandidate(
        or_slug="neon/qwen35-122b-a10b",
        provider="neon",
        name="Qwen 3.5 122B",
        cost_1m_blended=0.8,
        raw={"pricing": {"prompt": "0.0000004", "completion": "0.0000012"}},
    )
    entry = reg.promote("neon/qwen35-122b-a10b", candidate=neon_cand)
    assert entry["provider"] == "neon"
    assert entry["openrouter_slug"] == "neon/qwen35-122b-a10b"

    # Explicit provider override on existing entry
    updated = reg.promote("openai/gpt-5", provider="local")
    assert updated["provider"] == "local"
    assert incumbent_or_slug("neon/qwen35-122b-a10b") == "neon/qwen35-122b-a10b"


# --- Optional aa_decision_index_v2_1 & rteb_holdout 404 fallback -------------


def test_aa_decision_index_optional_on_free_key_and_rteb_404_graceful():
    req = httpx.Request("GET", "https://artificialanalysis.ai/api/v2/language/decision")
    err_403 = httpx.HTTPStatusError("403 Forbidden", request=req, response=httpx.Response(403, request=req))
    aa_src = AaDecisionIndexV21Source(api_key="free-key")
    with patch("hull_core.model_selection.sources._get_json", side_effect=err_403):
        status: dict = {}
        assert ms._fetch_source(aa_src, None, True, status) == {}
    assert aa_src.missing_reason == "aa_decision_index_optional_on_free_key"
    assert status["aa_decision_index_v2_1"]["status"] == "optional"
    assert status["aa_decision_index_v2_1"]["optional"] is True

    # Non-401/403/404 errors still fail open through _BaseSource
    err_500 = httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))
    aa_src_err = AaDecisionIndexV21Source(api_key="free-key")
    with patch("hull_core.model_selection.sources._get_json", side_effect=err_500):
        assert aa_src_err.fetch() == {}
        reason = aa_src_err.missing_reason or ""
        assert "error:" in reason

    # rteb_holdout: 404 on first URL falls back cleanly to second URL
    rteb_req = httpx.Request("GET", "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB%28beta%29/scores")
    err_404 = httpx.HTTPStatusError("404", request=rteb_req, response=httpx.Response(404, request=rteb_req))
    calls: list[str] = []

    def fallback_get(url: str, **_kw):
        calls.append(url)
        if len(calls) == 1:
            raise err_404
        return {"rows": [{"model": {"name": "qwen/qwen3-embedding-8b"}, "meanTask": 0.75}]}

    rteb_src = RtebHoldoutSource()
    with patch("hull_core.model_selection.sources._get_json", side_effect=fallback_get):
        recs = rteb_src.fetch()
    assert len(calls) == 2
    assert recs["qwen-qwen3-embedding-8b"].score == pytest.approx(0.75)

    # All URLs 404 -> graceful empty with explicit missing_reason; 500 still fails open
    with patch("hull_core.model_selection.sources._get_json", side_effect=err_404):
        assert rteb_src.fetch() == {}
        assert rteb_src.missing_reason == "rteb_holdout_404_not_found"
    err_rteb_500 = httpx.HTTPStatusError("500", request=rteb_req, response=httpx.Response(500, request=rteb_req))
    with patch("hull_core.model_selection.sources._get_json", side_effect=err_rteb_500):
        assert rteb_src.fetch() == {}
        assert "error:" in (rteb_src.missing_reason or "")


# --- scripts/publish_candidates.py --strict-health ---------------------------


def test_publish_candidates_strict_health_fails_loud_and_passes_when_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    publisher = _load_publisher()
    assert "provider" in publisher.FIELDS
    assert "effective_cash_cost_1m" in publisher.FIELDS

    monkeypatch.setenv("HULL_SNAPSHOT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HULL_NEON_AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("NEON_AI_GATEWAY_BASE_URL", raising=False)

    # Case 1: Backbone returns 0 models -> --strict-health exits non-zero (1)
    def empty_candidates(
        name, *, cache=None, refresh=False, status_out=None, provider_credits=None, include_local=False
    ):
        if status_out is not None:
            status_out["openrouter_models"] = {"status": "missing", "row_count": 0, "reason": "empty_fetch"}
        return []

    out_empty = tmp_path / "empty.json"
    with patch.object(publisher, "candidates", side_effect=empty_candidates):
        assert publisher.main(["--out", str(out_empty), "--strict-health"]) == 1
        err = capsys.readouterr().err
        assert "STRICT HEALTH CHECK FAILED" in err
        assert "openrouter_models" in err

        # Without --strict-health, backward-compatible exit 0
        assert publisher.main(["--out", str(out_empty)]) == 0

    # Case 2: Backbone ok, but one required production profile has 0 candidates -> exits non-zero (1)
    sample_cand = ModelCandidate(
        or_slug="m/ok",
        provider="openrouter",
        name="OK",
        quality=85.0,
        cost_1m_blended=1.0,
        effective_cash_cost_1m=1.0,
        pareto_rank=0,
        scores={"b1": 85.0, "b2": 85.0},
        evidence=("b1", "b2"),
    )

    def one_profile_empty(
        name, *, cache=None, refresh=False, status_out=None, provider_credits=None, include_local=False
    ):
        if status_out is not None:
            status_out["openrouter_models"] = {"status": "ok", "row_count": 100}
            status_out["aa_decision_index_v2_1"] = {
                "status": "optional",
                "row_count": 0,
                "reason": "aa_decision_index_optional_on_free_key",
                "optional": True,
            }
        return [] if name == "embedding" else [sample_cand]

    out_partial = tmp_path / "partial.json"
    with patch.object(publisher, "candidates", side_effect=one_profile_empty):
        assert publisher.main(["--out", str(out_partial), "--strict-health"]) == 1
        err = capsys.readouterr().err
        assert "embedding" in err

    # Case 3: Active backbone >0 models AND every required profile >=1 candidate (optional AA skipped) -> exits 0
    seen_credits: list[object] = []
    seen_local: list[bool] = []

    def all_healthy(name, *, cache=None, refresh=False, status_out=None, provider_credits=None, include_local=False):
        seen_credits.append(provider_credits)
        seen_local.append(include_local)
        if status_out is not None:
            status_out["openrouter_models"] = {"status": "ok", "row_count": 100}
            status_out["aa_decision_index_v2_1"] = {
                "status": "optional",
                "row_count": 0,
                "reason": "aa_decision_index_optional_on_free_key",
                "optional": True,
            }
        return [sample_cand]

    out_ok = tmp_path / "ok.json"
    with patch.object(publisher, "candidates", side_effect=all_healthy):
        rc = publisher.main(
            [
                "--out",
                str(out_ok),
                "--strict-health",
                "--provider-credits-json",
                '{"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}}',
            ]
        )
    assert rc == 0
    assert seen_credits and seen_credits[0] == {"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}}
    assert seen_local and all(flag is False for flag in seen_local)
    seen_local.clear()
    with patch.object(publisher, "candidates", side_effect=all_healthy):
        assert publisher.main(["--out", str(out_ok), "--include-local"]) == 0
    assert seen_local and all(flag is True for flag in seen_local)
    snap = json.loads(out_ok.read_text(encoding="utf-8"))
    assert len(snap["tasks"]) == len(TASKS)
    assert snap["tasks"]["translation"]["candidates"][0]["provider"] == "openrouter"
    assert snap["tasks"]["translation"]["candidates"][0]["effective_cash_cost_1m"] == pytest.approx(1.0)


def test_neon_bare_canonical_slug_override_and_endpoint_segments() -> None:
    """Live Neon /v1/models sets bare canonical_slug (e.g. 'qwen35-122b-a10b');
    NEON_MODEL_ALIASES must take precedence and endpoints must drive _or_segments."""
    payload = {
        "data": [
            {
                "id": "qwen35-122b-a10b",
                "name": "Qwen 3.5 122B A10B",
                "canonical_slug": "qwen35-122b-a10b",
                "endpoints": ["/v1/chat/completions"],
                "dialects": ["chat_completions"],
                "pricing": {"prompt": "0.00000022", "completion": "0.0000022"},
            },
            {
                "id": "bge-large-en",
                "name": "BGE Large EN",
                "canonical_slug": "bge-large-en",
                "endpoints": ["/v1/embeddings"],
                "features": {"embeddings": True},
                "pricing": {"prompt": "0.0000001", "completion": "0"},
            },
            {
                "id": "typesafeai-jev-1-14-0",
                "name": "Jev 1.14",
                "canonical_slug": "typesafeai-jev-1-14-0",
                "endpoints": ["/typesafe/v1/systemone"],
                "dialects": ["systemone"],
                "pricing": {"prompt": "0.000000042", "completion": "0"},
            },
            {
                "id": "deepseek-v4-1-flash-1214-fast",
                "name": "DeepSeek V4.1 Flash Fast",
                "canonical_slug": "deepseek-v4-1-flash-1214-fast",
                "endpoints": ["/v1/chat/completions"],
                "dialects": ["chat_completions"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ]
    }
    src = NeonGatewayModelsSource(base_url="https://neon.example/v1", api_key="test-key")
    with patch("hull_core.model_selection.sources._get_json", return_value=payload):
        records = src.fetch()

    assert records["neon/qwen35-122b-a10b"].raw["canonical_slug"] == "qwen/qwen3.5-122b-a10b"
    assert records["neon/qwen35-122b-a10b"].raw["_or_segments"] == ["text"]
    assert records["neon/bge-large-en"].raw["canonical_slug"] == "baai/bge-large-en-v1.5"
    assert records["neon/bge-large-en"].raw["_or_segments"] == ["embeddings"]
    assert records["neon/typesafeai-jev-1-14-0"].raw["canonical_slug"] == "typesafe/jev-1.14"
    assert records["neon/typesafeai-jev-1-14-0"].raw["_or_segments"] == ["decisions"]
    assert records["neon/deepseek-v4-1-flash-1214-fast"].raw["canonical_slug"] == "deepseek/deepseek-v4.1-flash-1214"


def test_join_sources_scores_both_openrouter_and_unaliased_neon_plus_zero_promo() -> None:
    """Secondary providers receive board scores even when OpenRouter also matches,
    and $0 promo Neon chat models stay priced instead of being wiped to None."""
    or_rec = SourceRecord(
        key="deepseek/deepseek-v4.1-flash-1214",
        name="DeepSeek V4.1 Flash 1214",
        raw={
            "id": "deepseek/deepseek-v4.1-flash-1214",
            "provider": "openrouter",
            "canonical_slug": "deepseek/deepseek-v4.1-flash-20261214",
            "context_length": 131072,
            "architecture": {"modality": "text->text"},
            "pricing": {"prompt": "0.0000001", "completion": "0.0000003"},
            "supported_parameters": ["tools", "structured_outputs"],
            "_or_segments": ["text"],
        },
    )
    neon_rec = SourceRecord(
        key="neon/deepseek-v4-1-flash-1214-fast",
        name="DeepSeek V4.1 Flash 1214",
        raw={
            "id": "neon/deepseek-v4-1-flash-1214-fast",
            "provider": "neon",
            "canonical_slug": "deepseek/deepseek-v4.1-flash-1214",
            "context_length": 131072,
            "architecture": {"modality": "text->text"},
            "pricing": {"prompt": "0", "completion": "0"},
            "supported_parameters": ["tools", "structured_outputs"],
            "_or_segments": ["text"],
            "zdr_available": False,
        },
    )

    class _StaticSource:
        ttl_seconds = 60

        def __init__(self, name: str, rows: dict[str, SourceRecord]) -> None:
            self.name = name
            self._rows = rows

        def fetch(self) -> dict[str, SourceRecord]:
            return dict(self._rows)

    board_row = SourceRecord(key="deepseek-v4-1-flash-1214", name="DeepSeek V4.1 Flash 1214", score=88.0)
    sources = {
        "openrouter_models": _StaticSource("openrouter_models", {or_rec.key: or_rec}),
        "neon_gateway_models": _StaticSource("neon_gateway_models", {neon_rec.key: neon_rec}),
        "benchlm": _StaticSource("benchlm", {board_row.key: board_row}),
        "livebench_v2": _StaticSource("livebench_v2", {board_row.key: board_row}),
    }
    ranked = candidates(
        "translation",
        sources=sources,
        provider_credits={"neon": {"credit_usd": 250.0, "min_reserve_usd": 10.0}},
    )
    by_slug = {c.or_slug: c for c in ranked}
    assert "deepseek/deepseek-v4.1-flash-1214" in by_slug
    assert "neon/deepseek-v4-1-flash-1214-fast" in by_slug
    neon_cand = by_slug["neon/deepseek-v4-1-flash-1214-fast"]
    assert neon_cand.cost_1m_blended == pytest.approx(0.0)
    assert neon_cand.effective_cash_cost_1m == pytest.approx(0.0)
    assert neon_cand.pareto_rank == 0
