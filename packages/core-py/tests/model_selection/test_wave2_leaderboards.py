"""Wave 2 (11/2026) leaderboard parser/fetcher, 2-tier selection, ZDR, and per-profile candidate tests."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from hull_core.model_selection import candidates
from hull_core.model_selection.sources import (
    SOURCE_REGISTRY,
    AaDecisionIndexV21Source,
    ArenaSource,
    ArtificialAnalysisSource,
    EpochECISource,
    LiveBenchV2AgenticSource,
    LiveBenchV2Source,
    MtebV2CrossEncoderSource,
    MtebV2Source,
    OpenRouterModelsSource,
    OpenVLMSource,
    RtebHoldoutSource,
    S1MBSource,
    ScaleAgenticSource,
    ScaleSealSource,
    Source,
    SourceRecord,
    SystemOneBenchSource,
    UnimplementedSource,
    VectaraHHEMSource,
    ViDoReV3Source,
    _discover_livebench_v2_release,
    _parse_aa_decision_index_v2_1,
    _parse_epoch_eci_csv,
    _parse_livebench_v2_csv,
    _parse_mteb_v2_crossencoder_json,
    _parse_mteb_v2_json,
    _parse_openvlm_json,
    _parse_rteb_holdout_json,
    _parse_s1mb_json,
    _parse_scale_html,
    _parse_system_one_bench_json,
    _parse_vectara_hhem,
    _parse_vidore_v3_json,
)
from hull_core.model_selection.tasks import LM_GENERAL_SOURCES, TASKS, Constraints, TaskProfile


class _StaticSource:
    ttl_seconds = 3600

    def __init__(self, name: str, records: dict[str, SourceRecord]) -> None:
        self.name = name
        self._records = records

    def fetch(self) -> dict[str, SourceRecord]:
        return self._records


def _or_row(
    slug: str,
    *,
    modality: str = "text->text",
    segments: list[str] | None = None,
    zdr: bool | None = True,
    context: int = 128_000,
    params: list[str] | None = None,
) -> SourceRecord:
    raw = {
        "id": slug,
        "name": slug,
        "canonical_slug": slug,
        "context_length": context,
        "architecture": {"modality": modality},
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        "supported_parameters": params or ["tools", "structured_outputs"],
        "_or_segments": segments or ["text"],
    }
    if zdr is not None:
        raw["_or_zdr_available"] = zdr
    return SourceRecord(key=slug, name=slug, raw=raw)


# --- 11/2026 parser fixture unit tests --------------------------------------


def test_parse_decision_boards_11_2026():
    aa_payload = {
        "data": [
            {
                "slug": "typesafe-jev-1-13",
                "name": "Jev 1.13",
                "evaluations": {"artificial_analysis_decision_index_v2_1": 81.4},
            }
        ]
    }
    aa_recs = _parse_aa_decision_index_v2_1(aa_payload)
    assert aa_recs["typesafe-jev-1-13"].score == pytest.approx(81.4)
    assert aa_recs["typesafe-jev-1-13"].board_version == "v2.1"

    # Real S1MB /api/display schema
    s1mb_display = {
        "version": 1,
        "generatedAt": "2026-11-24T01:35:15.330Z",
        "payload": {
            "categories": [{"id": "english-v1", "benchmarks": ["b1", "b2"]}],
            "benchmarks": [{"id": "b1"}, {"id": "b2"}, {"id": "ja-only"}],
            "models": [
                {"run_id": "r0", "model": {"id": "perplexity/pplx-decider-v1.2"}},
                {"run_id": "r1", "model": {"id": "perplexity/pplx-decider-v1.2"}},
                {"run_id": "r2", "model": {"id": "cloudflare/clef"}},
            ],
            "results": [
                {
                    "status": "complete",
                    "scoring": {"eligible": True},
                    "model": 0,
                    "benchmark": 0,
                    "metrics": {"baseline_adjusted_score": 0.72},
                },
                {
                    "status": "complete",
                    "scoring": {"eligible": True},
                    "model": 0,
                    "benchmark": 1,
                    "metrics": {"balanced_accuracy": 0.78},
                },
                # Higher duplicate run wins for same model slug
                {
                    "status": "complete",
                    "scoring": {"eligible": True},
                    "model": 1,
                    "benchmark": 0,
                    "metrics": {"accuracy": 0.80},
                },
                # Ineligible / incomplete / out-of-category ignored
                {
                    "status": "incomplete",
                    "scoring": {"eligible": True},
                    "model": 2,
                    "benchmark": 0,
                    "metrics": {"accuracy": 0.99},
                },
                {
                    "status": "complete",
                    "scoring": {"eligible": False},
                    "model": 2,
                    "benchmark": 0,
                    "metrics": {"accuracy": 0.99},
                },
                {
                    "status": "complete",
                    "scoring": {"eligible": True},
                    "model": 2,
                    "benchmark": 2,
                    "metrics": {"accuracy": 0.99},
                },
            ],
        },
    }
    s1mb = _parse_s1mb_json(s1mb_display)
    assert s1mb["perplexity-pplx-decider-v1-2"].score == pytest.approx(80.0)
    assert s1mb["perplexity-pplx-decider-v1-2"].board_version == "2026-11-24"
    assert "cloudflare-clef" not in s1mb

    # Flat fallback still works
    s1mb_flat = _parse_s1mb_json({"models": [{"model": "cloudflare/clef", "s1mb_score": 77.2}]})
    assert s1mb_flat["cloudflare-clef"].score == pytest.approx(77.2)

    # Real systemonebench.dev results.json + meta.json schema
    s1b_results = {
        "or_jev": {"all": {"acc": 0.7701, "n": 4850}},
        "or_jev_dup": {"all": {"acc": 0.7900, "n": 4850}},
        "bad_row": {"all": {"acc": None}},
    }
    s1b_meta = {
        "models": {
            "or_jev": {"label": "Jev 1.13", "slug": "typesafe/jev-1.13:free", "run": "2026-10-07"},
            "or_jev_dup": {"label": "Jev 1.13", "slug": "typesafe/jev-1.13", "run": "2026-10-15"},
        }
    }
    s1b = _parse_system_one_bench_json(s1b_results, meta=s1b_meta)
    assert s1b["typesafe-jev-1-13"].score == pytest.approx(79.0)
    assert s1b["typesafe-jev-1-13"].board_version is None
    assert s1b["typesafe-jev-1-13"].raw["run_date"] == "2026-10-15"

    s1b_flat = _parse_system_one_bench_json([{"name": "inception/mercury-decide", "system_one_score": 79.5}])
    assert s1b_flat["inception-mercury-decide"].score == pytest.approx(79.5)


def test_parse_embed_and_rerank_boards_11_2026():
    # Real mteb-leaderboard-backend.hf.space/v1/benchmarks/<name>/scores schema
    rteb_payload = {
        "benchmarkName": "RTEB(beta)",
        "tasks": ["t1", "t2"],
        "rows": [
            {
                "model": {
                    "name": "mongodb/voyage-4-large (embed_dim=2048, evolved_prompts=True)",
                    "modelType": "dense",
                },
                "meanTask": 0.746,
                "meanPrivate": None,
            },
            {
                "model": {"name": "mongodb/voyage-4-large", "modelType": "dense"},
                "meanTask": 0.725,
                "meanPrivate": None,
            },
            {
                "model": {"name": "qwen/qwen3-embedding-8b", "modelType": "dense"},
                "meanTask": None,
                "meanPrivate": None,
                "scoresByTask": {"t1": 0.68, "t2": 0.70},
            },
        ],
    }
    rteb = _parse_rteb_holdout_json(rteb_payload)
    assert rteb["mongodb-voyage-4-large"].score == pytest.approx(0.746)
    assert rteb["qwen-qwen3-embedding-8b"].score == pytest.approx(0.69)

    mteb2_payload = {
        "benchmarkName": "MTEB(Multilingual, v2)",
        "taskTypes": ["Retrieval", "STS"],
        "rows": [
            {
                "model": {"name": "google/gemini-embedding-001", "modelType": "dense"},
                "meanTask": 0.684,
            },
            {
                "model": {"name": "openai/text-embedding-3-large", "modelType": "dense"},
                "meanTask": None,
                "scoresByTaskType": {"Retrieval": 0.60, "STS": 0.70},
            },
        ],
    }
    mteb2 = _parse_mteb_v2_json(mteb2_payload)
    assert mteb2["google-gemini-embedding-001"].score == pytest.approx(0.684)
    assert mteb2["google-gemini-embedding-001"].board_version == "v2"
    assert mteb2["openai-text-embedding-3-large"].score == pytest.approx(0.65)

    vidore_payload = {
        "benchmarkName": "ViDoRe(v3)",
        "rows": [
            {"model": {"name": "nvidia/Nemotron-3.5-Embed-8B-BF16"}, "meanTask": 0.602, "meanPrivate": 0.596},
            {"model": {"name": "partial/priv-only"}, "meanTask": None, "meanPrivate": 0.55},
        ],
    }
    vidore = _parse_vidore_v3_json(vidore_payload)
    assert vidore["nvidia-nemotron-3-5-embed-8b-bf16"].score == pytest.approx(0.602)
    assert vidore["nvidia-nemotron-3-5-embed-8b-bf16"].board_version == "v3"
    assert vidore["partial-priv-only"].score == pytest.approx(0.55)

    ce_payload = {
        "benchmarkName": "ViDoRe(v3.1, reranking)",
        "rows": [
            {"model": {"name": "nvidia/Nemotron-3.5-Rerank-8B-BF16", "modelType": "cross-encoder"}, "meanTask": 0.605},
            {"model": {"name": "mteb/baseline-bm25s", "modelType": "sparse"}, "meanTask": 0.333},
        ],
    }
    ce = _parse_mteb_v2_crossencoder_json(ce_payload)
    assert ce["nvidia-nemotron-3-5-rerank-8b-bf16"].score == pytest.approx(0.605)
    assert "mteb-baseline-bm25s" not in ce

    # Flat fallback paths
    assert _parse_rteb_holdout_json({"results": [{"model_name": "m/a", "ndcg_at_10": 68.4}]})[
        "m-a"
    ].score == pytest.approx(68.4)
    assert _parse_mteb_v2_json({"data": [{"model": "m/a", "mteb_v2_mean": 71.9}]})["m-a"].score == pytest.approx(71.9)
    assert _parse_vidore_v3_json({"models": [{"model": "m/a", "ndcg_at_5": 84.1}]})["m-a"].score == pytest.approx(84.1)
    assert _parse_mteb_v2_crossencoder_json({"data": [{"model": "m/a", "map": 66.3}]})["m-a"].score == pytest.approx(
        66.3
    )

    # AIR-Bench is honestly registered as UnimplementedSource (no public aggregated endpoint)
    assert isinstance(SOURCE_REGISTRY["air_bench"], UnimplementedSource)


def test_parse_lm_general_and_specialized_11_2026():
    # Real epoch.ai/data/eci_scores.csv schema
    eci_csv = (
        "Model,Display name,eci,eci_ci_low,eci_ci_high,date,Organization\n"
        "Claude Fable 5.2,Claude Fable 5.2,173.16,169.73,176.88,2026-11-09,Anthropic\n"
        "Gemini 4 Neon,Gemini 4 Neon,171.79,168.42,175.65,2026-11-18,Google DeepMind\n"
    )
    eci = _parse_epoch_eci_csv(eci_csv)
    assert eci["claude-fable-5-2"].score == pytest.approx(173.16)
    assert eci["claude-fable-5-2"].score_ci == pytest.approx((176.88 - 169.73) / 2, rel=1e-3)
    assert eci["claude-fable-5-2"].board_version is None  # never per-model release date
    assert eci["claude-fable-5-2"].raw["_model_date"] == "2026-11-09"
    assert _parse_epoch_eci_csv("") == {}

    # Real LiveBench 2.0 table.csv + categories.json schema
    lb_csv = "model,long_agentic,reasoning,coding,design\nclaude-fable-5.2,80.0,90.0,80.0,90.0\n"
    lb_cats = {
        "Long Agentic": ["long_agentic"],
        "Reasoning": ["reasoning"],
        "Coding": ["coding"],
        "Design": ["design"],
        "_overall_weights": {"Long Agentic": 2.0, "Coding": 1.5, "Design": 1.5},
    }
    lb = _parse_livebench_v2_csv(lb_csv, categories=lb_cats, agentic=False, release="20261106")
    lb_ag = _parse_livebench_v2_csv(lb_csv, categories=lb_cats, agentic=True, release="20261106")
    # Weighted mean: (80*2 + 90*1 + 80*1.5 + 90*1.5) / (2 + 1 + 1.5 + 1.5) = 505 / 6 = 84.1667
    assert lb["claude-fable-5-2"].score == pytest.approx(505.0 / 6.0, rel=1e-4)
    assert lb["claude-fable-5-2"].board_version == "2026-11-06"
    assert lb_ag["claude-fable-5-2"].score == pytest.approx(80.0)
    assert _parse_livebench_v2_csv("") == {}

    # Real Scale SEAL SSR HTML schema (strips harness & effort tier, keeps best score)
    scale_html = (
        '<p data-model-name="true">Claude Fable 5.2 (Claude Code) max</p>'
        '<span class="text-ink">80.55</span><span class="text-neutral-600">±<!-- -->2.80</span>'
        '<p data-model-name="true">Claude Fable 5.2 (mini-swe-agent) high</p>'
        '<span class="text-ink">75.10</span><span class="text-neutral-600">±<!-- -->3.00</span>'
        '<p data-model-name="true">Gemini 4 Neon xhigh</p>'
        '<span class="text-ink">75.86</span><span class="text-neutral-600">±<!-- -->3.40</span>'
    )
    scale = _parse_scale_html(scale_html)
    assert scale["claude-fable-5-2"].score == pytest.approx(80.55)
    assert scale["claude-fable-5-2"].score_ci == pytest.approx(2.80)
    assert scale["gemini-4-neon"].score == pytest.approx(75.86)

    # Real OpenCompass OpenVLM.json schema (8 DEFAULT_BENCH incl. MMBench_V11 & OCRBench/10)
    openvlm_live = {
        "time": "20250917132916",
        "results": {
            "GPT-4o": {
                "MMBench_TEST_EN_V11": {"Overall": 83.0},
                "MMBench_TEST_CN_V11": {"Overall": 81.0},  # avg 82.0
                "MMStar": {"Overall": 64.0},
                "OCRBench": {"Final Score": 800},  # /10 = 80.0
                "AI2D": {"Overall": 84.0},
            }
        },
    }
    vlm_live = _parse_openvlm_json(openvlm_live)
    assert vlm_live["gpt-4o"].score == pytest.approx((82.0 + 64.0 + 80.0 + 84.0) / 4.0)
    assert vlm_live["gpt-4o"].board_version == "2025-09-17"
    vlm_flat = _parse_openvlm_json({"openai/gpt-5.4": {"average": 78.9}, "google/gemini-3.5-pro": 77.1})
    assert vlm_flat["openai-gpt-5-4"].score == pytest.approx(78.9)
    assert vlm_flat["google-gemini-3-5-pro"].score == pytest.approx(77.1)

    # Real Vectara HHEM README.md markdown pipe table + CSV + JSON fallbacks
    hhem_md = (
        "# Hallucination Leaderboard\n\n"
        "|Model|Hallucination Rate|Factual Consistency Rate|Answer Rate|\n"
        "|----|----:|----:|----:|\n"
        "|openai/gpt-5.4-nano-2026-03-17|3.1 %|96.9 %|100.0 %|\n"
        "|google/gemini-2.5-flash-lite|3.3 %||99.5 %|\n"
    )
    hhem_from_md = _parse_vectara_hhem(hhem_md)
    assert hhem_from_md["openai-gpt-5-4-nano-2026-03-17"].score == pytest.approx(96.9)
    assert hhem_from_md["google-gemini-2-5-flash-lite"].score == pytest.approx(96.7)
    hhem_csv = _parse_vectara_hhem("model,hallucination_rate\nz-ai/glm-5,0.032\n")
    assert hhem_csv["z-ai-glm-5"].score == pytest.approx(96.8)
    hhem_json = _parse_vectara_hhem(json.dumps([{"model": "openai/gpt-5.4", "factual_consistency": 97.5}]))
    assert hhem_json["openai-gpt-5-4"].score == pytest.approx(97.5)


def test_source_fetchers_11_2026_wire_endpoints(monkeypatch):
    # AaDecisionIndexV21Source requires AA_API_KEY
    monkeypatch.delenv("AA_API_KEY", raising=False)
    aa = AaDecisionIndexV21Source()
    assert aa.fetch() == {}
    assert aa.missing_reason == "aa_api_key_required"

    with patch(
        "hull_core.model_selection.sources._get_json",
        return_value={"data": [{"slug": "m/a", "decision_index_v2_1": 80.0}]},
    ):
        recs = AaDecisionIndexV21Source(api_key="aa-test").fetch()
        assert recs["m-a"].score == pytest.approx(80.0)

    with patch("hull_core.model_selection.sources._get_bytes", return_value=b"Model,eci,date\nm/a,140,2026-11-20\n"):
        eci_src = EpochECISource()
        assert eci_src.fetch()["m-a"].score == pytest.approx(140.0)
        assert eci_src.board_updated_at == "2026-11-20"

    with (
        patch(
            "hull_core.model_selection.sources._get_bytes",
            return_value=b"|Model|Factual Consistency Rate|\n|---|---:|\n|m/a|95.0 %|\n",
        ),
        patch("hull_core.model_selection.sources._github_commit_date", return_value="2026-11-18"),
    ):
        vh_src = VectaraHHEMSource()
        assert vh_src.fetch()["m-a"].score == pytest.approx(95.0)
        assert vh_src.board_updated_at == "2026-11-18"

    # LiveBench release discovery + CSV fetch
    def fake_lb_bytes(url: str) -> bytes:
        if url.endswith("livebench.ai/"):
            return b'<script src="./static/js/main.abc123.js"></script>'
        if "main.abc123.js" in url:
            return b'Yt=["20261014","20261106"]'
        return b"model,long_agentic,reasoning\nm/a,78.0,82.0\n"

    with (
        patch("hull_core.model_selection.sources._get_bytes", side_effect=fake_lb_bytes),
        patch(
            "hull_core.model_selection.sources._get_json",
            return_value={
                "Long Agentic": ["long_agentic"],
                "Reasoning": ["reasoning"],
                "_overall_weights": {"Long Agentic": 2.0},
            },
        ),
    ):
        assert _discover_livebench_v2_release() == "20261106"
        lb_src = LiveBenchV2Source()
        assert lb_src.fetch()["m-a"].score == pytest.approx((78.0 * 2 + 82.0) / 3.0, rel=1e-4)
        assert lb_src.board_updated_at == "2026-11-06"
        lb_ag = LiveBenchV2AgenticSource()
        assert lb_ag.fetch()["m-a"].score == pytest.approx(78.0)

    # Scale SEAL & Scale Agentic SSR HTML multi-board aggregation
    scale_sample = (
        b'<p data-model-name="true">m/a high</p>'
        b'<span class="text-ink">79.0</span><span class="text-neutral-600">\xc2\xb1<!-- -->2.0</span>'
    )
    with patch("hull_core.model_selection.sources._get_bytes", return_value=scale_sample):
        assert ScaleSealSource().fetch()["m-a"].score == pytest.approx(79.0)
        assert ScaleAgenticSource().fetch()["m-a"].score == pytest.approx(79.0)

    # SystemOne-Bench results.json + meta.json
    def fake_s1b_json(url: str):
        if "meta.json" in url:
            return {"models": {"r1": {"slug": "m/a", "run": "2026-11-11"}}}
        return {"r1": {"all": {"acc": 0.71}}}

    with patch("hull_core.model_selection.sources._get_json", side_effect=fake_s1b_json):
        s1b_src = SystemOneBenchSource()
        assert s1b_src.fetch()["m-a"].score == pytest.approx(71.0)
        assert s1b_src.board_updated_at == "2026-11-11"

    json_sources = [
        (S1MBSource(), {"generatedAt": "2026-11-24T00:00:00Z", "data": [{"model": "m/a", "score": 70.0}]}),
        (RtebHoldoutSource(), {"rows": [{"model": {"name": "m/a"}, "meanTask": 0.72}]}),
        (MtebV2Source(), {"rows": [{"model": {"name": "m/a"}, "meanTask": 0.73}]}),
        (ViDoReV3Source(), {"rows": [{"model": {"name": "m/a"}, "meanTask": 0.74}]}),
        (MtebV2CrossEncoderSource(), {"rows": [{"model": {"name": "m/a"}, "meanTask": 0.75}]}),
        (OpenVLMSource(), {"time": "20250917132916", "results": {"m/a": {"AI2D": {"Overall": 81.0}}}}),
    ]
    for src, payload in json_sources:
        with patch("hull_core.model_selection.sources._get_json", return_value=payload):
            out = src.fetch()
        assert "m-a" in out and out["m-a"].score is not None, src.name


def test_wave2_parsers_edge_cases_and_fail_open():
    # S1MB edge cases: out-of-range model/bench, missing metric, low coverage, non-dict items, tie score
    s1mb_edge = {
        "generatedAt": "2026-11-24T00:00:00Z",
        "payload": {
            "categories": [{"id": "english-v1", "benchmarks": ["b1", "b2", "b3", "b4"]}],
            "benchmarks": [{"id": "b1"}, {"id": "b2"}, {"id": "b3"}, {"id": "b4"}],
            "models": [
                {"run_id": "r0", "model": {"id": "m/low-cov"}},
                {"run_id": "r1", "model": {"id": "!!!"}},
                {"run_id": "r2", "model": {"id": "m/ok"}},
                {"run_id": "r3", "model": {"id": "m/ok"}},
            ],
            "results": [
                "not-a-dict",
                {"status": "complete", "model": 99, "benchmark": 0, "metrics": {"accuracy": 0.9}},
                {"status": "complete", "model": 0, "benchmark": 0, "metrics": {}},  # no numeric metric
                {"status": "complete", "model": 0, "benchmark": 0, "metrics": {"accuracy": 0.9}},  # n=1 < min_tasks(2)
                {"status": "complete", "model": 1, "benchmark": 0, "metrics": {"accuracy": 0.9}},
                {"status": "complete", "model": 1, "benchmark": 1, "metrics": {"accuracy": 0.9}},
                {"status": "complete", "model": 2, "benchmark": 0, "metrics": {"accuracy": 0.8}},
                {"status": "complete", "model": 2, "benchmark": 1, "metrics": {"accuracy": 0.8}},
                {"status": "complete", "model": 3, "benchmark": 0, "metrics": {"accuracy": 0.7}},
                {"status": "complete", "model": 3, "benchmark": 1, "metrics": {"accuracy": 0.7}},
            ],
        },
    }
    s1mb_out = _parse_s1mb_json(s1mb_edge)
    assert list(s1mb_out) == ["m-ok"]
    assert s1mb_out["m-ok"].score == pytest.approx(80.0)

    # SystemOne-Bench edge cases + fail-open meta fetch
    s1b_edge = {
        "bad1": "not-a-dict",
        "bad2": {"other": 1},
        "bad_slug": {"all": {"acc": 0.5}},
        "ok1": {"all": {"acc": 0.8}},
        "ok2": {"all": {"acc": 0.7}},
    }
    s1b_meta = {"models": {"bad_slug": {"slug": "!!!"}, "ok1": {"slug": "m/ok"}, "ok2": {"slug": "m/ok"}}}
    assert list(_parse_system_one_bench_json(s1b_edge, meta=s1b_meta)) == ["m-ok"]

    def s1b_meta_fail(url: str):
        if "meta.json" in url:
            raise ConnectionError("meta down")
        return {"ok1": {"all": {"acc": 0.75}}}

    with patch("hull_core.model_selection.sources._get_json", side_effect=s1b_meta_fail):
        assert SystemOneBenchSource().fetch()["ok1"].score == pytest.approx(75.0)

    # MTEB backend edge cases: empty/malformed rows, missing name, missing score, invalid key, low task coverage
    mteb_edge = {
        "tasks": ["t1", "t2", "t3", "t4"],
        "rows": [
            "bad-row",
            {"model": "not-a-dict"},
            {"model": {"name": ""}},
            {"model": {"name": "!!!"}, "meanTask": 0.5},
            {"model": {"name": "m/low"}, "meanTask": None, "scoresByTask": {"t1": 0.9}},
            {"model": {"name": "m/noscore"}, "meanTask": None},
            {"model": {"name": "m/ok"}, "meanTask": 0.8},
            {"model": {"name": "m/ok (alt)"}, "meanTask": 0.7},
        ],
    }
    mteb_out = _parse_mteb_v2_json(mteb_edge)
    assert list(mteb_out) == ["m-ok"]
    assert mteb_out["m-ok"].score == pytest.approx(0.8)

    # Epoch ECI edge cases: missing columns, invalid rows, blank slug
    assert _parse_epoch_eci_csv("foo,bar\n1,2\n") == {}
    assert _parse_epoch_eci_csv("Model,eci\n,100\n!!!,100\nGood,bad\n") == {}

    # LiveBench discovery fallbacks + CSV edge cases + categories fail-open
    with patch("hull_core.model_selection.sources._get_bytes", return_value=b"<html>no script</html>"):
        assert _discover_livebench_v2_release() == "20261106"
    with patch(
        "hull_core.model_selection.sources._get_bytes",
        side_effect=[b'<script src="./static/js/main.x.js"></script>', b"no release list"],
    ):
        assert _discover_livebench_v2_release() == "20261106"
    with patch("hull_core.model_selection.sources._get_bytes", side_effect=ConnectionError("offline")):
        assert _discover_livebench_v2_release() == "20261106"

    assert _parse_livebench_v2_csv("foo,bar\n1,2\n") == {}
    assert _parse_livebench_v2_csv("model,coding\n!!!,80\nm/empty,bad\n") == {}

    with (
        patch("hull_core.model_selection.sources._discover_livebench_v2_release", return_value="20261106"),
        patch("hull_core.model_selection.sources._get_bytes", return_value=b"model,coding\nm/a,80.0\n"),
        patch("hull_core.model_selection.sources._get_json", side_effect=ConnectionError("cat fail")),
    ):
        assert LiveBenchV2Source().fetch()["m-a"].score == pytest.approx(80.0)

    # Scale HTML edge cases + fail-open board fetch
    scale_bad = (
        '<p data-model-name="true">no score here</p>'
        '<p data-model-name="true">!!!</p><span class="text-ink">50.0</span>'
        '<p data-model-name="true">m/a</p><span class="text-ink">bad</span>'
    )
    assert _parse_scale_html(scale_bad) == {}
    calls = {"n": 0}

    def scale_partial(_url: str) -> bytes:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("one board down")
        return b'<p data-model-name="true">m/a</p><span class="text-ink">70.0</span>'

    with patch("hull_core.model_selection.sources._get_bytes", side_effect=scale_partial):
        out = ScaleSealSource().fetch()
        assert out["m-a"].score == pytest.approx(70.0)
        assert out["m-a"].score_ci is None

    # Vectara HHEM edge cases: invalid JSON, JSON hallucination_rate, CSV consistency, trailing text after MD table, commit-date fail-open
    assert _parse_vectara_hhem("{broken json") == {}
    assert _parse_vectara_hhem(json.dumps([{"model": "m/a", "hallucination_rate": 0.05}]))[
        "m-a"
    ].score == pytest.approx(95.0)
    assert _parse_vectara_hhem("model,factual_consistency\nm/a,94.0\n")["m-a"].score == pytest.approx(94.0)
    md_trailing = (
        "|Other|Col|\n|---|---|\n|x|y|\n\n"
        "|Model|Hallucination Rate|Factual Consistency Rate|\n"
        "|---|---:|---:|\n"
        "|!!!|1.0%|99.0%|\n"
        "|m/bad|bad|bad|\n"
        "|m/ok|2.0%|98.0%|\n\n"
        "Footer paragraph.\n"
    )
    assert list(_parse_vectara_hhem(md_trailing)) == ["m-ok"]
    with (
        patch(
            "hull_core.model_selection.sources._get_bytes",
            return_value=b"|Model|Factual Consistency Rate|\n|---|---:|\n|m/a|91%|\n",
        ),
        patch("hull_core.model_selection.sources._github_commit_date", side_effect=ConnectionError("gh rate limit")),
    ):
        vh = VectaraHHEMSource()
        assert vh.fetch()["m-a"].score == pytest.approx(91.0)
        assert vh.board_updated_at is None

    # OpenVLM edge cases: non-dict item, empty scores, blank key
    vlm_edge = {
        "time": "20250917132916",
        "results": {
            "bad_item": "not-a-dict",
            "no_scores": {"META": {}},
            "!!!": {"AI2D": {"Overall": 80.0}},
            "good": {"AI2D": {"Overall": 85.0}},
        },
    }
    assert list(_parse_openvlm_json(vlm_edge)) == ["good"]


# --- OpenRouter ZDR + Arena Style Control + AA v5.0.2 ------------------------


def test_openrouter_models_source_enriches_zdr_fail_open():
    def fake_get_json(url, **_kw):
        if url.endswith("/endpoints/zdr"):
            return {"data": [{"model_id": "a/zdr-ok:free"}, {"slug": "a/zdr-only"}]}
        if "output_modalities=" in url:
            return {"data": []}
        return {
            "data": [
                {"id": "a/zdr-ok", "name": "ZDR OK", "architecture": {"modality": "text->text"}},
                {"id": "a/no-zdr", "name": "No ZDR", "architecture": {"modality": "text->text"}},
            ]
        }

    with patch("hull_core.model_selection.sources._get_json", side_effect=fake_get_json):
        recs = OpenRouterModelsSource().fetch()
    assert recs["a/zdr-ok"].raw["_or_zdr_available"] is True
    assert recs["a/no-zdr"].raw["_or_zdr_available"] is False


def test_arena_prefers_style_control_and_aa_prefers_v502():
    rows = [
        {"category": "overall", "model_name": "Model A", "rating": 1350.0, "leaderboard_publish_date": "2026-11-20"},
        {
            "category": "overall_style_control",
            "model_name": "Model A",
            "rating": 1320.0,
            "leaderboard_publish_date": "2026-11-20",
        },
    ]
    with (
        patch("hull_core.model_selection.sources._get_bytes", return_value=b"pq"),
        patch("hull_core.model_selection.sources._read_parquet_rows", return_value=rows),
    ):
        arena = ArenaSource().fetch()
    assert arena["model-a"].score == pytest.approx(1320.0)

    aa_data = {
        "data": [
            {
                "slug": "m/a",
                "name": "M A",
                "evaluations": {
                    "artificial_analysis_intelligence_index_v5_0_2": 91.2,
                    "artificial_analysis_intelligence_index": 80.0,
                },
            }
        ]
    }
    with patch("hull_core.model_selection.sources._get_json", return_value=aa_data):
        aa = ArtificialAnalysisSource(api_key="test-key").fetch()
    assert aa["m/a"].score == pytest.approx(91.2)
    assert aa["m/a"].board_version == "v5.0.2"


# --- 2-tier lm selection + candidates() per profile --------------------------


def test_two_tier_lm_selection_uses_specialized_when_coverage_passes_else_lm_general():
    or_rows = {
        "a/one": _or_row("a/one"),
        "a/two": _or_row("a/two"),
        "a/three": _or_row("a/three"),
    }
    task = TaskProfile(
        name="custom-lm",
        specialized_sources=("spec_a", "spec_b"),
        aggregate_sources=LM_GENERAL_SOURCES,
        two_tier=True,
        specialized_coverage_threshold=0.6,
        constraints=Constraints(min_context=16_000),
    )

    # Case 1: specialized coverage = 2/3 >= 0.6 -> Tier 1 specialized boards win, lm_general ignored for a/one & a/two
    sources_high_cov = {
        "openrouter_models": _StaticSource("openrouter_models", or_rows),
        "spec_a": _StaticSource(
            "spec_a",
            {"a/one": SourceRecord(key="a/one", score=90.0), "a/two": SourceRecord(key="a/two", score=70.0)},
        ),
        "spec_b": _StaticSource(
            "spec_b",
            {"a/one": SourceRecord(key="a/one", score=88.0), "a/two": SourceRecord(key="a/two", score=72.0)},
        ),
        "artificial_analysis": _StaticSource(
            "artificial_analysis",
            {
                "a/one": SourceRecord(key="a/one", score=10.0),
                "a/two": SourceRecord(key="a/two", score=95.0),
                "a/three": SourceRecord(key="a/three", score=80.0),
            },
        ),
    }
    by_slug_t1 = {c.or_slug: c for c in candidates(task, sources=sources_high_cov)}
    assert by_slug_t1["a/one"].quality == pytest.approx(100.0)
    assert by_slug_t1["a/one"].openrouter_slug == "a/one"

    # Case 2: specialized coverage = 1/3 < 0.6 -> falls back cleanly to Tier 2 lm_general
    sources_low_cov = {
        "openrouter_models": _StaticSource("openrouter_models", or_rows),
        "spec_a": _StaticSource("spec_a", {"a/one": SourceRecord(key="a/one", score=99.0)}),
        "artificial_analysis": _StaticSource(
            "artificial_analysis",
            {"a/two": SourceRecord(key="a/two", score=95.0), "a/three": SourceRecord(key="a/three", score=50.0)},
        ),
    }
    by_slug_t2 = {c.or_slug: c for c in candidates(task, sources=sources_low_cov)}
    assert "a/one" not in by_slug_t2 or by_slug_t2["a/one"].quality == pytest.approx(0.0)
    assert by_slug_t2["a/two"].quality == pytest.approx(100.0)


@pytest.mark.parametrize("profile_name", sorted(TASKS))
def test_candidates_per_profile_runs_and_enforces_zdr(profile_name):
    profile = TASKS[profile_name]
    mod = "text+image->text" if profile.constraints.required_input_modality == "image" else "text->text"
    seg = (
        "embeddings"
        if profile_name == "embedding"
        else ("rerank" if profile_name == "rerank" else ("decisions" if profile_name == "decision" else "text"))
    )
    or_rows = {
        "org/good-zdr": _or_row("org/good-zdr", modality=mod, segments=[seg], zdr=True, context=200_000),
        "org/no-zdr": _or_row("org/no-zdr", modality=mod, segments=[seg], zdr=False, context=200_000),
    }
    sources: dict[str, Source] = {"openrouter_models": _StaticSource("openrouter_models", or_rows)}
    for idx, src_name in enumerate((*profile.specialized_sources, *profile.aggregate_sources)):
        assert src_name in SOURCE_REGISTRY
        sources[src_name] = _StaticSource(
            src_name,
            {
                "org/good-zdr": SourceRecord(key="org/good-zdr", score=80.0 + idx),
                "org/no-zdr": SourceRecord(key="org/no-zdr", score=95.0 + idx),
            },
        )
    out = candidates(profile, sources=sources)
    slugs = [c.or_slug for c in out]
    assert "org/good-zdr" in slugs
    if profile.constraints.require_zdr:
        assert "org/no-zdr" not in slugs
    else:
        assert "org/no-zdr" in slugs


def test_arena_effort_stripping_scale_calibration_mteb_backend_and_vals_multiharness():
    from hull_core.model_selection.sources import (
        MtebBackendBenchmarkSource,
        _calibrate_scale_subboards,
        _parse_vals_table,
    )

    # ArenaSource strips effort suffixes (Max/High/xHigh/Medium) and keeps highest rating per base model
    rows = [
        {
            "category": "ocr",
            "model_name": "GPT-6.3 Astra (Max)",
            "rating": 1380.0,
            "leaderboard_publish_date": "2026-12-23",
        },
        {
            "category": "ocr",
            "model_name": "GPT-6.3 Astra (Medium)",
            "rating": 1340.0,
            "leaderboard_publish_date": "2026-12-23",
        },
        {
            "category": "overall",
            "model_name": "Other Model",
            "rating": 1200.0,
            "leaderboard_publish_date": "2026-12-23",
        },
    ]
    with (
        patch("hull_core.model_selection.sources._get_bytes", return_value=b"pq"),
        patch("hull_core.model_selection.sources._read_parquet_rows", return_value=rows),
    ):
        recs = ArenaSource("arena_vision_ocr", subset="vision_style_control", category="ocr").fetch()
    assert list(recs) == ["gpt-6-3-astra"]
    assert recs["gpt-6-3-astra"].score == pytest.approx(1380.0)

    # _calibrate_scale_subboards: hard subboard (rli max=52.9) aligns cleanly with easy subboard (mcp_atlas max=90.7)
    cal = _calibrate_scale_subboards(
        {
            "mcp_atlas": {"a": 90.0, "b": 80.0, "c": 60.0, "d": 40.0},
            "rli": {"a": 52.0, "b": 40.0, "c": 20.0, "opus": 53.0},
            "solo": {"x": 77.0},
            "flat": {"y1": 50.0, "y2": 50.0},
        }
    )
    assert cal["rli"]["opus"] > 90.0  # #1 on hard rli is NOT punished to 53!
    assert cal["solo"]["x"] == pytest.approx(77.0)
    assert cal["flat"]["y1"] == pytest.approx(100.0)

    # MtebBackendBenchmarkSource parses standard MTEB rows & flat JSON fallback
    src = MtebBackendBenchmarkSource("beir", "https://example.test/beir")
    with patch(
        "hull_core.model_selection.sources._get_json",
        return_value={"rows": [{"model": {"name": "qwen/qwen3-embedding-8b"}, "meanTask": 0.72}]},
    ):
        assert src.fetch()["qwen-qwen3-embedding-8b"].score == pytest.approx(0.72)
    with patch(
        "hull_core.model_selection.sources._get_json",
        return_value={"data": [{"model": "qwen/qwen3-embedding-8b", "ndcg_at_10": 0.71}]},
    ):
        assert src.fetch()["qwen-qwen3-embedding-8b"].score == pytest.approx(0.71)

    # _parse_vals_table: multi-harness rows keep max % accuracy and never confuse Rank for score
    html = (
        "<table><tbody>"
        '<tr><td>1</td><th><a href="/models/m_a">Model A</a></th><td>Harness 1</td><td>71.72%</td><td>$8</td></tr>'
        '<tr><td>5</td><th><a href="/models/m_a">Model A</a></th><td>Harness 2</td><td>65.00%</td><td>$8</td></tr>'
        '<tr><td>2</td><th><a href="/models/m_b">Model B</a></th><td>68.5</td><td>$4</td></tr>'
        "</tbody></table>"
    )
    parsed = _parse_vals_table(html)
    assert parsed["m_a"].score == pytest.approx(71.72)
    assert parsed["m_b"].score == pytest.approx(68.5)
