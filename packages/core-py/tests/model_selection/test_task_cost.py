"""Task-cost telemetry parsing, verbosity/reasoning multipliers, and dual-axis Pareto tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from hull_core.model_selection import TASKS, candidates, compute_task_costs
from hull_core.model_selection.normalize import ModelCandidate, effective_cost
from hull_core.model_selection.pareto import frontier
from hull_core.model_selection.sources import SourceRecord, _parse_vals_metric, _parse_vals_table
from hull_core.model_selection.tasks import Constraints, TaskProfile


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
    prompt: str = "0.000001",
    completion: str = "0.000002",
    internal_reasoning: str | None = None,
    provider: str = "openrouter",
) -> SourceRecord:
    pricing: dict[str, str] = {"prompt": prompt, "completion": completion}
    if internal_reasoning is not None:
        pricing["internal_reasoning"] = internal_reasoning
    return SourceRecord(
        key=slug,
        name=slug,
        raw={
            "id": slug,
            "name": slug,
            "canonical_slug": slug,
            "provider": provider,
            "context_length": 128_000,
            "architecture": {"modality": "text->text"},
            "pricing": pricing,
            "supported_parameters": ["tools", "structured_outputs"],
            "_or_zdr_available": True,
            "_or_segments": ["text"],
        },
    )


def test_parse_vals_metric_and_table_telemetry() -> None:
    assert _parse_vals_metric("$19.70", require_dollar=True) == pytest.approx(19.70)
    assert _parse_vals_metric("19.70", require_dollar=True) is None
    assert _parse_vals_metric("16.75m") == pytest.approx(16_750_000.0)
    assert _parse_vals_metric("65.37k") == pytest.approx(65_370.0)
    assert _parse_vals_metric("1.5b") == pytest.approx(1_500_000_000.0)
    assert _parse_vals_metric("$4 / $20") is None
    assert _parse_vals_metric("-") is None
    assert _parse_vals_metric("n/a") is None

    # Table with Cost / Test + Tokens / Test (6 models -> even median)
    html = (
        "<table><thead><tr>"
        "<th>Rank</th><th>Model</th><th>Accuracy</th><th>Cost / Test</th><th>Tokens / Test</th>"
        "</tr></thead><tbody>"
        '<tr><td>1</td><th><a href="/models/m1">M1</a></th><td>90.0%</td><td>$10.00</td><td>10m</td></tr>'
        '<tr><td>2</td><th><a href="/models/m2">M2</a></th><td>88.0%</td><td>$8.00</td><td>20m</td></tr>'
        '<tr><td>3</td><th><a href="/models/m3">M3</a></th><td>86.0%</td><td>$6.00</td><td>30m</td></tr>'
        '<tr><td>4</td><th><a href="/models/m4">M4</a></th><td>84.0%</td><td>$4.00</td><td>40m</td></tr>'
        '<tr><td>5</td><th><a href="/models/m5">M5</a></th><td>82.0%</td><td>$2.00</td><td>50m</td></tr>'
        '<tr><td>6</td><th><a href="/models/m6">M6</a></th><td>80.0%</td><td>$1.00</td><td>60m</td></tr>'
        "</tbody></table>"
    )
    recs = _parse_vals_table(html)
    assert recs["m1"].score == pytest.approx(90.0)
    assert recs["m1"].raw["cost_per_test_usd"] == pytest.approx(10.0)
    assert recs["m1"].raw["tokens_per_test"] == pytest.approx(10_000_000.0)
    # Median of [10m, 20m, 30m, 40m, 50m, 60m] = 35m
    assert recs["m1"].raw["board_median_tokens_per_test"] == pytest.approx(35_000_000.0)

    # Table with Cost In / Out (must NOT be misread as cost_per_test_usd) + odd 5 rows
    html_rate = (
        "<table><thead><tr>"
        "<th>Rank</th><th>Model</th><th>Accuracy</th><th>Cost In / Out</th><th>Tokens / Test</th>"
        "</tr></thead><tbody>"
        '<tr><td>1</td><th><a href="/models/a">A</a></th><td>91.0%</td><td>$4 / $20</td><td>10k</td></tr>'
        '<tr><td>2</td><th><a href="/models/b">B</a></th><td>90.0%</td><td>$2 / $10</td><td>20k</td></tr>'
        '<tr><td>3</td><th><a href="/models/c">C</a></th><td>89.0%</td><td>$1 / $5</td><td>30k</td></tr>'
        '<tr><td>4</td><th><a href="/models/d">D</a></th><td>88.0%</td><td>$1 / $5</td><td>40k</td></tr>'
        '<tr><td>5</td><th><a href="/models/e">E</a></th><td>87.0%</td><td>$1 / $5</td><td>50k</td></tr>'
        "</tbody></table>"
    )
    recs_rate = _parse_vals_table(html_rate)
    assert "cost_per_test_usd" not in recs_rate["a"].raw
    assert recs_rate["a"].raw["tokens_per_test"] == pytest.approx(10_000.0)
    assert recs_rate["a"].raw["board_median_tokens_per_test"] == pytest.approx(30_000.0)


def test_compute_task_costs_prefers_implied_cost_vol_exposes_pre_post_credit_and_handles_none() -> None:
    lm_task = TaskProfile(
        name="custom-lm",
        specialized_sources=("vals_spec",),
        aggregate_sources=("vals_index",),
    )
    # 5 paid models with BOTH cost_per_test_usd and tokens_per_test:
    # m0 has low raw tokens (10M) but high cost_per_test ($20 at $1/1M -> implied 20M spend-weighted vol!),
    # while m1..m4 have implied vol 10M -> m0 MUST get ~2.0x (proving cost_per_test/api_rate is preferred over raw tokens).
    cands = [
        ModelCandidate(
            or_slug="m/0",
            cost_1m_blended=1.0,
            effective_cash_cost_1m=1.0,
            board_telemetry={"vals_index": {"cost_per_test_usd": 20.0, "tokens_per_test": 10_000_000.0}},
        ),
        ModelCandidate(
            or_slug="m/1",
            cost_1m_blended=2.0,
            effective_cash_cost_1m=0.02,  # credited Neon model!
            board_telemetry={"vals_index": {"cost_per_test_usd": 20.0, "tokens_per_test": 20_000_000.0}},
        ),
        ModelCandidate(
            or_slug="m/2",
            cost_1m_blended=1.0,
            effective_cash_cost_1m=1.0,
            board_telemetry={"vals_index": {"cost_per_test_usd": 10.0, "tokens_per_test": 20_000_000.0}},
        ),
        ModelCandidate(
            or_slug="m/3",
            cost_1m_blended=1.0,
            effective_cash_cost_1m=1.0,
            board_telemetry={"vals_index": {"cost_per_test_usd": 10.0, "tokens_per_test": 20_000_000.0}},
        ),
        ModelCandidate(
            or_slug="m/4",
            cost_1m_blended=1.0,
            effective_cash_cost_1m=1.0,
            board_telemetry={"vals_index": {"cost_per_test_usd": 5.0, "tokens_per_test": 20_000_000.0}},
        ),
        # $0 promo Neon route: cannot divide by 0, falls back to tokens_per_test ratio (40M / 20M = 2.0x)
        ModelCandidate(
            or_slug="neon/promo",
            provider="neon",
            cost_1m_blended=0.0,
            effective_cash_cost_1m=0.0,
            board_telemetry={
                "vals_index": {
                    "cost_per_test_usd": 1.0,
                    "tokens_per_test": 40_000_000.0,
                    "board_median_tokens_per_test": 20_000_000.0,
                }
            },
        ),
        # Unmeasured reasoning model -> conservative 1.25x prior
        ModelCandidate(
            or_slug="m/unmeasured-reasoning",
            cost_1m_blended=2.0,
            effective_cash_cost_1m=2.0,
            raw={"pricing": {"internal_reasoning": "0.00001"}},
        ),
        # Unmeasured model with invalid / zero internal_reasoning -> 1.0x default
        ModelCandidate(
            or_slug="m/unmeasured-bad-price",
            cost_1m_blended=2.0,
            effective_cash_cost_1m=2.0,
            raw={"pricing": {"internal_reasoning": "bad"}},
        ),
        # Unpriced model (cost_1m_blended=None) -> BOTH task_cost_1m and effective_task_cost_1m MUST stay None!
        ModelCandidate(
            or_slug="m/unpriced",
            cost_1m_blended=None,
            effective_cash_cost_1m=None,
            raw={"pricing": {"internal_reasoning": "0.00001"}},
        ),
    ]
    compute_task_costs(cands, lm_task)
    by = {c.or_slug: c for c in cands}

    assert by["m/0"].task_cost_multiplier == pytest.approx(2.0)
    assert by["m/0"].task_cost_source == "measured:vals_index"
    assert by["m/0"].task_cost_1m == pytest.approx(2.0)
    assert by["m/0"].effective_task_cost_1m == pytest.approx(2.0)

    # Credited Neon exposes BOTH pre-credit task_cost_1m AND post-credit effective_task_cost_1m
    assert by["m/1"].task_cost_multiplier == pytest.approx(1.0)
    assert by["m/1"].task_cost_1m == pytest.approx(2.0)
    assert by["m/1"].effective_task_cost_1m == pytest.approx(0.02)

    # $0 promo falls back to measured token ratio cleanly
    assert by["neon/promo"].task_cost_multiplier == pytest.approx(2.0)
    assert by["neon/promo"].task_cost_1m == pytest.approx(0.0)
    assert by["neon/promo"].effective_task_cost_1m == pytest.approx(0.0)

    assert by["m/unmeasured-reasoning"].task_cost_multiplier == pytest.approx(1.25)
    assert by["m/unmeasured-reasoning"].task_cost_source == "prior:reasoning"
    assert by["m/unmeasured-reasoning"].task_cost_1m == pytest.approx(2.5)

    assert by["m/unmeasured-bad-price"].task_cost_multiplier == pytest.approx(1.0)
    assert by["m/unmeasured-bad-price"].task_cost_source is None

    assert by["m/unpriced"].task_cost_1m is None
    assert by["m/unpriced"].effective_task_cost_1m is None

    # Non-LM profile (embedding) always keeps multiplier 1.0
    emb_cands = [ModelCandidate(or_slug="e/1", cost_1m_blended=0.1, effective_cash_cost_1m=0.1)]
    compute_task_costs(emb_cands, TASKS["embedding"])
    assert emb_cands[0].task_cost_multiplier == 1.0
    assert emb_cands[0].task_cost_1m == pytest.approx(0.1)
    assert emb_cands[0].effective_task_cost_1m == pytest.approx(0.1)


def test_task_cost_pareto_prefers_concise_over_verbose_same_api_rate() -> None:
    """End-to-end: two models with identical API $/1M rate and identical quality;
    the concise model (0.25x token burn) strictly dominates the verbose model
    (2.5x token burn) on the task-cost Pareto frontier."""
    task = TaskProfile(
        name="lm-concise-vs-verbose",
        specialized_sources=("vals_spec",),
        aggregate_sources=("vals_index",),
        constraints=Constraints(min_context=8_192),
        token_mix=(0.5, 0.5, 0.0),
    )
    slugs = ["m/concise", "m/verbose", "m/mid1", "m/mid2", "m/mid3"]
    or_rows = {s: _or_row(s, prompt="0.000001", completion="0.000001") for s in slugs}
    toks = {"m/concise": 2_500.0, "m/verbose": 25_000.0, "m/mid1": 10_000.0, "m/mid2": 10_000.0, "m/mid3": 10_000.0}
    scores = {"m/concise": 90.0, "m/verbose": 90.0, "m/mid1": 85.0, "m/mid2": 80.0, "m/mid3": 75.0}
    sources = {
        "openrouter_models": _StaticSource("openrouter_models", or_rows),
        "vals_spec": _StaticSource(
            "vals_spec",
            {
                s: SourceRecord(
                    key=s,
                    name=s,
                    score=scores[s],
                    raw={"tokens_per_test": toks[s], "board_median_tokens_per_test": 10_000.0},
                )
                for s in slugs
            },
        ),
        "vals_index": _StaticSource(
            "vals_index",
            {s: SourceRecord(key=s, name=s, score=scores[s]) for s in slugs},
        ),
    }
    ranked = candidates(task, sources=sources)
    by = {c.or_slug: c for c in ranked}

    assert by["m/concise"].task_cost_multiplier == pytest.approx(0.25)
    assert by["m/verbose"].task_cost_multiplier == pytest.approx(2.5)
    assert by["m/concise"].effective_task_cost_1m == pytest.approx(0.25)
    assert by["m/verbose"].effective_task_cost_1m == pytest.approx(2.5)
    assert effective_cost(by["m/concise"]) == pytest.approx(0.25)
    # Concise strictly dominates verbose (same quality, 10x lower task cost)!
    assert by["m/concise"].pareto_rank == 0
    assert by["m/verbose"].pareto_rank is None
    assert [c.or_slug for c in frontier(ranked)] == ["m/concise"]

    # Verify publish_candidates.py exposes all dual-cost fields
    script = Path(__file__).parents[4] / "scripts" / "publish_candidates.py"
    spec = importlib.util.spec_from_file_location("publish_candidates_task_cost_test", script)
    assert spec is not None and spec.loader is not None
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    for field_name in (
        "cost_1m_blended",
        "effective_cash_cost_1m",
        "task_cost_multiplier",
        "task_cost_source",
        "task_cost_1m",
        "effective_task_cost_1m",
    ):
        assert field_name in pub.FIELDS
