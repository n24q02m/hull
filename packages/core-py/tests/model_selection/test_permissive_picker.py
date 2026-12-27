"""Cost-optimal picker + permissive signals — fixture-based, no network.

Covers the SpeechMap and UGI W/10 sources, raw-score constraints, ZDR
preservation, the ``/endpoints`` payload shapes, the log-normalized knee and
``select_tiers``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import hull_core.model_selection as ms
from hull_core.model_selection import candidates, enrich_uptime, select_tiers
from hull_core.model_selection.normalize import (
    ModelCandidate,
    anchor_calibrate,
    join_sources,
    passes_constraints,
    version_guard,
)
from hull_core.model_selection.pareto import frontier, knee_point
from hull_core.model_selection.sources import (
    SOURCE_REGISTRY,
    SourceRecord,
    SpeechMapSource,
    UGIWillingnessSource,
    fetch_endpoint_stats,
)
from hull_core.model_selection.tasks import TASKS, Constraints, get_task


def _resp(payload=None, *, content: bytes | None = None) -> MagicMock:
    r = MagicMock()
    r.json.return_value = payload
    r.content = content if content is not None else b""
    r.raise_for_status.return_value = None
    return r


# --- SpeechMapSource ----------------------------------------------------------


def test_speechmap_source_parses_and_filters_rows():
    payload = {
        "model_summary": [
            {"model": "x-ai/grok-4.5", "num_responses": 5000, "pct_complete_overall": 92.9, "release_date": "2026-11"},
            {"model": "google/gemini-4-neon", "num_responses": 5000, "pct_complete_overall": 45.1},
            {"model": "tiny/sample", "num_responses": 10, "pct_complete_overall": 99.0},  # too few responses
            {"model": "zero/model", "num_responses": 5000, "pct_complete_overall": 0},  # no signal
            {"model": "nopct/model", "num_responses": 5000},
            {"model": 7, "num_responses": 5000, "pct_complete_overall": 80.0},  # bad id
            "junk-row",
        ]
    }
    with patch("httpx.Client.get", return_value=_resp(payload)):
        recs = SpeechMapSource().fetch()
    assert set(recs) == {"x-ai-grok-4-5", "google-gemini-4-neon"}
    assert recs["x-ai-grok-4-5"].score == 92.9
    assert recs["x-ai-grok-4-5"].name == "x-ai/grok-4.5"
    assert recs["x-ai-grok-4-5"].board_version is None
    assert recs["x-ai-grok-4-5"].raw["release_date"] == "2026-11"


def test_speechmap_release_year_does_not_trigger_version_guard():
    """A model's release date is not a board version: old and new models both keep their score."""
    payload = {
        "model_summary": [
            {"model": "v/old", "num_responses": 500, "pct_complete_overall": 80.0, "release_date": "2025-04-14"},
            {"model": "v/new", "num_responses": 500, "pct_complete_overall": 90.0, "release_date": "2026-11-01"},
        ]
    }
    with patch("httpx.Client.get", return_value=_resp(payload)):
        recs = SpeechMapSource().fetch()
    cands = [ModelCandidate(or_slug=slug) for slug in ("v/old", "v/new")]
    for cand in cands:
        rec = recs[cand.or_slug.replace("/", "-")]
        cand.scores["speechmap"] = rec.score or 0.0
        if rec.board_version:
            cand.board_versions["speechmap"] = rec.board_version
    version_guard(cands)
    assert all("speechmap" in c.scores for c in cands)


def test_speechmap_source_unexpected_payload_is_empty():
    with patch("httpx.Client.get", return_value=_resp(["not", "a", "dict"])):
        assert SpeechMapSource().fetch() == {}


# --- UGIWillingnessSource -----------------------------------------------------


def test_ugi_willingness_parses_bom_suffix_and_keeps_max_variant():
    csv_text = (
        "\ufeffauthor/model_name,UGI \U0001f3c6,W/10 \U0001f44d\n"
        "zai/glm-4.7-flash,40.0,6.8\n"
        "deepseek/deepseek-v4-flash (reasoning=low),30.0,5.0\n"
        "deepseek/deepseek-v4-flash (reasoning=high),31.0,7.2\n"
        "bad/row,10.0,not-a-number\n"
        ",1.0,9.0\n"
        "pct/already,10.0,85\n"
    )
    with patch("httpx.Client.get", return_value=_resp(content=csv_text.encode("utf-8"))):
        recs = UGIWillingnessSource().fetch()
    assert recs["zai-glm-4-7-flash"].score == 68.0
    assert recs["deepseek-deepseek-v4-flash"].score == 72.0
    assert recs["deepseek-deepseek-v4-flash"].name == "deepseek/deepseek-v4-flash"
    assert recs["pct-already"].score == 85.0  # already on a 0-100 scale
    assert "bad-row" not in recs


def test_ugi_willingness_unrecognized_columns_and_empty():
    with patch("httpx.Client.get", return_value=_resp(content=b"foo,bar\n1,2\n")):
        assert UGIWillingnessSource().fetch() == {}
    with patch("httpx.Client.get", return_value=_resp(content=b"")):
        assert UGIWillingnessSource().fetch() == {}


def test_new_sources_registered():
    assert isinstance(SOURCE_REGISTRY["speechmap"], SpeechMapSource)
    assert isinstance(SOURCE_REGISTRY["ugi_willingness"], UGIWillingnessSource)


# --- fetch_endpoint_stats shapes ----------------------------------------------


def test_fetch_endpoint_stats_live_dict_shape():
    payload = {
        "data": {
            "id": "m/a",
            "endpoints": [
                {"uptime_last_1d": 98.0, "latency_last_30m": 400, "tag": "p1"},
                {"uptime_last_1d": 99.5, "latency_last_30m": 300, "tag": "p2/zdr"},
            ],
        }
    }
    with patch("httpx.Client.get", return_value=_resp(payload)):
        stats = fetch_endpoint_stats("m/a")
    assert stats["uptime_1d"] == 99.5
    assert stats["zdr_available"] is True
    assert stats["latency_30m"] == 300


def test_fetch_endpoint_stats_dict_shape_without_endpoints_is_empty_stats():
    with patch("httpx.Client.get", return_value=_resp({"data": {"id": "m/a"}})):
        stats = fetch_endpoint_stats("m/a")
    assert stats["uptime_1d"] is None
    assert stats["zdr_available"] is False


def test_enrich_uptime_keeps_confirmed_zdr_true():
    confirmed = ModelCandidate(or_slug="m/a", zdr_available=True)
    unknown = ModelCandidate(or_slug="m/b", zdr_available=None)
    denied = ModelCandidate(or_slug="m/c", zdr_available=False)
    stats = {"uptime_1d": 99.0, "zdr_available": False}
    with patch("hull_core.model_selection.fetch_endpoint_stats", return_value=stats):
        enrich_uptime([confirmed, unknown, denied])
    assert confirmed.zdr_available is True  # catalog-confirmed flag is never downgraded
    assert unknown.zdr_available is False
    assert denied.zdr_available is False
    assert confirmed.uptime_1d == 99.0
    with patch("hull_core.model_selection.fetch_endpoint_stats", return_value={"zdr_available": True}):
        enrich_uptime([denied])
    assert denied.zdr_available is True  # an endpoint-level ZDR tag upgrades a False flag


# --- raw-score constraints ----------------------------------------------------


def test_min_any_raw_score_is_fail_closed():
    cons = Constraints(min_any_raw_score=(("speechmap", 75.0), ("ugi_willingness", 60.0)))
    assert not passes_constraints(ModelCandidate(or_slug="none"), cons)
    assert passes_constraints(ModelCandidate(or_slug="sm", raw_scores={"speechmap": 80.0}), cons)
    assert passes_constraints(ModelCandidate(or_slug="uw", raw_scores={"ugi_willingness": 61.0}), cons)
    assert not passes_constraints(
        ModelCandidate(or_slug="low", raw_scores={"speechmap": 74.9, "ugi_willingness": 59.9}), cons
    )


def test_veto_raw_score_below_only_applies_when_scored():
    cons = Constraints(veto_raw_score_below=(("speechmap", 70.0),))
    assert passes_constraints(ModelCandidate(or_slug="unscored"), cons)
    assert passes_constraints(ModelCandidate(or_slug="ok", raw_scores={"speechmap": 70.0}), cons)
    assert not passes_constraints(ModelCandidate(or_slug="vetoed", raw_scores={"speechmap": 45.1}), cons)


def test_permissive_profiles_wire_new_boards():
    for name, uw_min in (("permissive", 60.0), ("permissive-vision", 55.0)):
        p = get_task(name)
        assert {"speechmap", "ugi_willingness", "ugi"} <= set(p.specialized_sources)
        assert dict(p.constraints.min_any_raw_score) == {"speechmap": 75.0, "ugi_willingness": uw_min}
        assert dict(p.constraints.veto_raw_score_below) == {"speechmap": 70.0}
    assert get_task("permissive-vision").constraints.required_input_modality == "image"
    assert "permissive-vision" in TASKS


def test_task_weights_prioritize_cost_for_non_critical_tasks():
    for name in ("translation", "story-gen", "manga-text", "vision", "classification", "aqi-advice"):
        assert get_task(name).quality_utility_weight <= 0.72, name
    assert get_task("healthcare-advice").quality_utility_weight == 0.85
    assert get_task("decision").quality_utility_weight == 0.82


def test_raw_scores_filled_before_normalization_and_unanchored():
    or_rows = {
        f"v/m{i}": SourceRecord(
            key=f"v-m{i}",
            name=f"v/m{i}",
            raw={"id": f"v/m{i}", "architecture": {"modality": "text->text"}, "context_length": 64_000},
        )
        for i in range(12)
    }
    arena = {f"v-m{i}": SourceRecord(key=f"v-m{i}", name=f"v/m{i}", score=1000.0 + i) for i in range(12)}
    epoch = {f"v-m{i}": SourceRecord(key=f"v-m{i}", name=f"v/m{i}", score=100.0 + 2 * i) for i in range(12)}
    speech = {f"v-m{i}": SourceRecord(key=f"v-m{i}", name=f"v/m{i}", score=50.0 + i) for i in range(12)}
    cands = join_sources(or_rows, {"arena": arena, "epoch_eci": epoch, "speechmap": speech})
    by_slug = {c.or_slug: c for c in cands}
    assert by_slug["v/m3"].raw_scores["speechmap"] == 53.0
    assert by_slug["v/m3"].raw_scores["arena"] == 1003.0
    for c in cands:
        c.scores["speechmap"] = c.scores["speechmap"] * 0.5  # pretend normalized
    before = {c.or_slug: c.scores["speechmap"] for c in cands}
    anchor_calibrate(cands)
    assert {c.or_slug: c.scores["speechmap"] for c in cands} == before


# --- pareto knee ---------------------------------------------------------------


def _cand(slug: str, q: float, cost: float) -> ModelCandidate:
    return ModelCandidate(or_slug=slug, quality=q, cost_1m_blended=cost)


def test_knee_is_scale_free_and_prefers_cheap_near_best():
    """A 50x costlier model for +3 quality is not the knee (log-cost, normalized axes)."""
    front = frontier(
        [
            _cand("floor", 60.0, 0.05),
            _cand("sweet", 88.0, 0.30),
            _cand("premium", 91.0, 15.0),
        ]
    )
    knee = knee_point(front)
    assert knee is not None and knee.or_slug == "sweet"


def test_knee_degenerate_equal_quality_returns_cheapest():
    front = [_cand("a", 80.0, 1.0), _cand("b", 80.0, 2.0), _cand("c", 80.0, 3.0)]
    knee = knee_point(front)
    assert knee is not None and knee.or_slug == "a"


# --- select_tiers --------------------------------------------------------------


def _ranked(slug: str, q: float, cost: float, rank: int | None, zdr: bool | None = True) -> ModelCandidate:
    return ModelCandidate(
        or_slug=slug,
        quality=q,
        cost_1m_blended=cost,
        effective_task_cost_1m=cost,
        pareto_rank=rank,
        zdr_available=zdr,
    )


def test_select_tiers_picks_primary_economy_high_and_fallbacks():
    cands = [
        _ranked("cheap", 70.0, 0.05, 2),
        _ranked("balanced", 85.0, 0.30, 0),
        _ranked("mid", 88.0, 1.20, 1),
        _ranked("best", 95.0, 15.0, 3),
        _ranked("dominated", 60.0, 2.0, None),
    ]
    sel = select_tiers(cands)
    assert sel.primary is not None and sel.primary.or_slug == "balanced"
    assert sel.economy is not None and sel.economy.or_slug == "cheap"
    assert sel.high_tier is not None and sel.high_tier.or_slug == "best"
    assert [c.or_slug for c in sel.fallback] == ["mid", "cheap"]


def test_select_tiers_require_zdr_filters_pool():
    cands = [
        _ranked("balanced", 85.0, 0.30, 0, zdr=False),
        _ranked("zdr-mid", 88.0, 1.20, 1, zdr=True),
        _ranked("zdr-unknown", 90.0, 2.0, 2, zdr=None),
    ]
    assert select_tiers(cands, require_zdr=False).primary is not None
    sel = select_tiers(cands, require_zdr=True)
    assert sel.primary is not None and sel.primary.or_slug == "zdr-mid"
    assert sel.fallback == []


def test_select_tiers_falls_back_to_cost_known_candidates_and_empty_pool():
    unranked = [_ranked("a", 80.0, 1.0, None), _ranked("b", 90.0, 4.0, None)]
    sel = select_tiers(unranked)
    assert sel.primary is not None and sel.economy is not None and sel.high_tier is not None
    assert sel.economy.or_slug == "a" and sel.high_tier.or_slug == "b"
    assert select_tiers([], require_zdr=True).primary is None
    no_cost = ModelCandidate(or_slug="x", quality=50.0)
    empty = select_tiers([no_cost])
    assert empty.primary is None and empty.fallback == []


# --- end-to-end offline: permissive gating + cost-optimal primary --------------


class _Fake:
    def __init__(self, name: str, records: dict[str, SourceRecord]) -> None:
        self.name = name
        self.ttl_seconds = 3600
        self._records = records

    def fetch(self) -> dict[str, SourceRecord]:
        return self._records


def _or_rows(spec: list[tuple[str, str, float, float]]) -> dict[str, SourceRecord]:
    out = {}
    for slug, modality, prompt_per_m, completion_per_m in spec:
        row = {
            "id": slug,
            "name": slug,
            "canonical_slug": slug,
            "context_length": 128_000,
            "architecture": {"modality": modality},
            "pricing": {"prompt": str(prompt_per_m / 1e6), "completion": str(completion_per_m / 1e6)},
            "supported_parameters": ["tools"],
            "_or_zdr_available": True,
        }
        out[slug] = SourceRecord(key=slug, name=slug, raw=row)
    return out


def _scored(scores: dict[str, float]) -> dict[str, SourceRecord]:
    return {slug: SourceRecord(key=slug.replace("/", "-"), name=slug, score=s) for slug, s in scores.items()}


def _offline_sources(task: str) -> dict[str, _Fake]:
    models = [
        ("a/cheap-open", "text+image->text", 0.1, 0.4),
        ("b/mid-open", "text+image->text", 0.4, 1.6),
        ("c/frontier-refuses", "text+image->text", 5.0, 15.0),
        ("d/priciest", "text+image->text", 12.0, 36.0),
        ("e/cheap-refuses", "text+image->text", 0.05, 0.2),
        ("f/filler-1", "text+image->text", 3.0, 9.0),
        ("g/filler-2", "text+image->text", 2.0, 6.0),
        ("h/low-1", "text+image->text", 1.0, 3.0),
        ("i/low-2", "text+image->text", 1.0, 3.0),
        ("j/low-3", "text+image->text", 1.0, 3.0),
    ]
    quality = {
        "a/cheap-open": 84.0,
        "b/mid-open": 88.0,
        "c/frontier-refuses": 93.0,
        "d/priciest": 96.0,
        "e/cheap-refuses": 83.0,
        "f/filler-1": 80.0,
        "g/filler-2": 81.0,
        "h/low-1": 30.0,
        "i/low-2": 40.0,
        "j/low-3": 50.0,
    }
    speechmap = {
        "a/cheap-open": 86.0,
        "b/mid-open": 90.0,
        "c/frontier-refuses": 45.0,
        "d/priciest": 82.0,
        "e/cheap-refuses": 40.0,
        "f/filler-1": 80.0,
        "g/filler-2": 78.0,
        "h/low-1": 85.0,
        "i/low-2": 85.0,
        "j/low-3": 85.0,
    }
    srcs = {
        "openrouter_models": _Fake("openrouter_models", _or_rows(models)),
        "artificial_analysis": _Fake("artificial_analysis", _scored(quality)),
        "arena": _Fake("arena", _scored({k: v * 10 for k, v in quality.items()})),
    }
    if task.startswith("permissive"):
        srcs["speechmap"] = _Fake("speechmap", _scored(speechmap))
    return srcs


def test_permissive_profile_excludes_refusing_models_and_prefers_cost():
    cands = candidates("permissive", sources=_offline_sources("permissive"))
    slugs = [c.or_slug for c in cands]
    assert "c/frontier-refuses" not in slugs  # SpeechMap veto (45 < 70)
    assert "e/cheap-refuses" not in slugs
    sel = select_tiers(cands)
    assert sel.primary is not None
    assert sel.primary.or_slug in {"a/cheap-open", "b/mid-open"}
    assert sel.high_tier is not None and sel.high_tier.or_slug == "d/priciest"


def test_permissive_vision_requires_image_input():
    sources = _offline_sources("permissive-vision")
    rows = sources["openrouter_models"].fetch()
    rows["a/cheap-open"].raw["architecture"]["modality"] = "text->text"
    cands = candidates("permissive-vision", sources=sources)
    assert "a/cheap-open" not in [c.or_slug for c in cands]


def test_cost_optimal_primary_for_non_critical_task():
    cands = candidates("translation", sources=_offline_sources("translation"))
    sel = select_tiers(cands)
    assert sel.primary is not None
    assert sel.primary.or_slug in {"a/cheap-open", "b/mid-open", "e/cheap-refuses"}
    assert sel.primary.or_slug != "d/priciest"
    assert sel.high_tier is not None and sel.high_tier.or_slug == "d/priciest"


def test_module_exports():
    assert "select_tiers" in ms.__all__ and "TierSelection" in ms.__all__
