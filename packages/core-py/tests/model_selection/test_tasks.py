"""TaskProfile registry tests — 11/2026 leaderboards, 2-tier lm fallback, ZDR strictness."""

from __future__ import annotations

import pytest

from hull_core.model_selection.sources import SOURCE_REGISTRY
from hull_core.model_selection.tasks import LM_GENERAL_SOURCES, TASKS, TASK_ALIASES, get_task


def test_required_profiles_present():
    """Core task profiles + aliases resolve cleanly."""
    for name in (
        "translation",
        "story-gen",
        "permissive",
        "permissive-vision",
        "vision",
        "embedding",
        "rerank",
        "decision",
        "healthcare-advice",
        "aqi-advice",
        "classification",
        "agentic",
        "manga-text",
    ):
        assert name in TASKS, name


def test_all_declared_sources_exist_in_registry():
    """Every specialized/aggregate/usage source declared in TASKS resolves in SOURCE_REGISTRY."""
    for name, profile in TASKS.items():
        for src in (*profile.specialized_sources, *profile.aggregate_sources, *profile.usage_sources):
            assert src in SOURCE_REGISTRY, f"{name}: {src} missing from SOURCE_REGISTRY"


def test_discontinued_sources_removed_from_registry_and_tasks():
    """Discontinued boards (medhelm, hindsight_*, or_usage in defaults) are absent."""
    for removed in ("medhelm", "hindsight_embeddings", "hindsight_reranker"):
        assert removed not in SOURCE_REGISTRY
    for name, profile in TASKS.items():
        assert profile.usage_sources == (), f"{name} unexpectedly enables usage_sources"
        all_sources = (*profile.specialized_sources, *profile.aggregate_sources)
        for removed in ("or_usage", "medhelm", "hindsight_embeddings", "hindsight_reranker"):
            assert removed not in all_sources, f"{name} still references {removed}"


def test_decision_profile_uses_11_2026_decision_boards_only():
    p = get_task("decision")
    assert set(p.specialized_sources) == {
        "aa_decision_index_v2_1",
        "jev_decision_index",
        "s1mb",
        "system_one_bench",
    }
    assert p.aggregate_sources == ()
    assert p.constraints.require_zdr is True
    for proxy in ("tau2_bench_or", "bfcl", "arena_agent"):
        assert proxy not in p.specialized_sources
        assert proxy not in p.aggregate_sources


def test_embedding_and_rerank_boards_and_zdr():
    emb = get_task("embedding")
    assert set(emb.specialized_sources) == {"mteb_v2", "rteb_holdout", "rteb_health_v1", "beir", "agentset_elo"}
    assert "vidore_v3" not in emb.specialized_sources
    assert emb.aggregate_sources == ()
    assert emb.constraints.require_zdr is True

    rerank = get_task("rerank")
    assert set(rerank.specialized_sources) == {"agentset_rerank", "mteb_v2_crossencoder"}
    assert "air_bench" not in rerank.specialized_sources
    assert rerank.aggregate_sources == ()
    assert rerank.constraints.require_zdr is True


def test_lm_profiles_use_late_2026_lm_general_and_drop_stale_boards():
    expected_general = (
        "artificial_analysis",
        "epoch_eci",
        "arena",
        "livebench_v2",
        "scale_seal",
        "vals_index",
        "benchlm",
    )
    assert LM_GENERAL_SOURCES == expected_general
    stale_dropped = {
        "wmt25_gmtr",
        "wmt24pp",
        "openvlm",
        "ocrbench",
        "manga109_v2026",
        "mangavqa",
        "vectara_hhem",
        "vidore_v3",
        "air_bench",
        "aiora_triage_eval",
    }
    for name, profile in TASKS.items():
        all_srcs = set(profile.specialized_sources) | set(profile.aggregate_sources)
        assert not (all_srcs & stale_dropped), f"{name} still references stale boards {all_srcs & stale_dropped}"
    for name in (
        "translation",
        "story-gen",
        "manga-text",
        "healthcare-advice",
        "aqi-advice",
        "classification",
        "agentic",
        "vision",
        "permissive",
        "permissive-vision",
    ):
        p = get_task(name)
        assert p.aggregate_sources == LM_GENERAL_SOURCES, name


def test_specialized_lm_profiles_wire_late_2026_boards():
    assert set(get_task("translation").specialized_sources) == {"arena_non_english"}
    assert set(get_task("story-gen").specialized_sources) == {
        "arena_creative_writing",
        "eqbench_creative_v3",
        "eqbench_longform",
        "eqbench4",
    }
    assert set(get_task("healthcare-advice").specialized_sources) == {
        "aa_healthcare_index",
        "vals_medscribe",
        "vals_medcode",
        "healthbench",
        "arena_healthcare",
        "arena_factuality",
    }
    assert set(get_task("vision").specialized_sources) == {
        "arena_vision",
        "vals_multimodal_index",
        "mmmu_pro",
    }
    assert set(get_task("manga-text").specialized_sources) == {
        "arena_vision_ocr",
        "arena_document",
        "arena_vision",
        "vals_multimodal_index",
    }
    assert set(get_task("classification").specialized_sources) == {
        "arena_if",
        "ifbench",
        "vals_legal_bench",
    }
    assert set(get_task("agentic").specialized_sources) == {
        "arena_agent",
        "livebench_v2_agentic",
        "scale_agentic",
        "vals_terminal_bench",
        "vals_swebench",
    }
    assert "ugi" in get_task("permissive").specialized_sources


def test_zdr_required_for_sensitive_profiles():
    for name in ("embedding", "rerank", "healthcare-advice", "aqi-advice", "classification", "decision"):
        assert get_task(name).constraints.require_zdr is True, name


def test_embed_alias_and_unknown_task():
    assert get_task("embed") is TASKS["embedding"]
    assert TASK_ALIASES["embed"] == "embedding"
    assert get_task("vision").constraints.required_input_modality == "image"
    profile = get_task("translation")
    assert get_task(profile) is profile
    with pytest.raises(KeyError):
        get_task("nonexistent-task")
