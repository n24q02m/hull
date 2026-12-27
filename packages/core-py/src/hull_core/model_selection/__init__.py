"""hull_core.model_selection — leaderboard-driven model picker, publicly reusable.

Usage::

    from hull_core.model_selection import candidates, pick, TASKS

    cands = candidates("healthcare-advice")   # rank-aggregated: board mean + price, strong first
    best = pick("healthcare-advice", strategy="knee")

    # runtime registry + refresh -> eval-on-change -> promote (hull addition)
    from hull_core.model_selection import ModelRegistry, refresh
    reg = ModelRegistry.load("model_rankings.json")
    report = refresh("translation", reg, cands, eval_fn=my_eval_fn)

Pipeline: fetch the OR backbone (text + embeddings + rerank catalog segments)
-> fetch each source (fail-open) -> join by normalized name -> version guard
-> min-max normalize per board -> blended cost -> constraint prefilter ->
rank aggregation (coverage-neutral, 2026-10-08 fix): ``board_rank`` by MEAN
per-board score (0-100) so fewer measured boards is not a coverage penalty,
``price_rank`` cheapest-first among cost-known models; the order optimizes
both dimensions — smallest ``board_rank + price_rank``, then smallest
``rank_distance = |board_rank - price_rank|``, then ``board_rank``. A strong
model strictly dominated on BOTH axes (mean quality and price) by another
strong model is excluded from rank assignment (``pareto_rank=None``) — a
dominated model can never take rank 0. Models with weak evidence trail
behind strong ones. The module does not run evals — consumers eval and
promote from the ranked candidate list.

Selection constraints (2026-09-25 + 2026-10-07/08 directives)
-------------------------------------------------------------

- Every candidate is joined into the OR ``/api/v1/models`` catalog
  (including its embeddings/rerank output-modality segments); non-catalog
  rows are dropped at join time and can never reach rank-0.
- Embed/rerank picks MUST be OR-servable (2026-10-08 directive): the MTEB
  boards are the quality axis, OR's embeddings/rerank segments are the
  candidate + price axis.
- Free-tier models are never selected: OR's ':free' promo variants are
  excluded outright. A $0 catalog price WITHOUT the suffix (the rerank
  segment — OR bills per request) is "no price signal", not free: those
  models stay listed but unpriced.
- Unpriced models cannot take a price rank; they stay in the list but trail
  with ``pareto_rank=None``. Models measured by fewer than 2 boards carry
  ``weak_evidence=True`` and trail after strong ones — consumers should gate
  on ``rank == 0 and not weak_evidence``.

Ported from web_core.model_selection v2.10.6 (itself ported from
knowledge_core.model_selection); hull_core conventions: stdlib logging, no structlog, and the
``mteb_*`` fetchers implemented on the public ``mteb/results`` dataset.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from hull_core.model_selection.cache import FileCache
from hull_core.model_selection.normalize import (
    ModelCandidate,
    anchor_calibrate,
    blend_quality,
    blended_cost_1m,
    compute_task_costs,
    effective_cash_cost_1m,
    effective_cost,
    join_sources,
    minmax_normalize,
    passes_constraints,
    version_guard,
)
from hull_core.model_selection.pareto import pick as _pick
from hull_core.model_selection.registry import (
    ModelRegistry,
    PromotionDecision,
    RefreshReport,
    challengers,
    decide_promotion,
    eval_needed,
    incumbent_or_slug,
    refresh,
)
from hull_core.model_selection.sources import (
    SOURCE_REGISTRY,
    FastRetrievalLocalSource,
    NeonGatewayModelsSource,
    Source,
    SourceRecord,
    SourceStatus,
    UnimplementedSource,
    fetch_endpoint_stats,
)
from hull_core.model_selection.tasks import TASKS, Constraints, TaskProfile, get_task

logger = logging.getLogger(__name__)

__all__ = [
    "SOURCE_REGISTRY",
    "TASKS",
    "Constraints",
    "FastRetrievalLocalSource",
    "FileCache",
    "ModelCandidate",
    "NeonGatewayModelsSource",
    "Source",
    "SourceRecord",
    "SourceStatus",
    "TaskProfile",
    "TierSelection",
    "candidates",
    "compute_task_costs",
    "effective_cash_cost_1m",
    "enrich_uptime",
    "get_task",
    "pick",
    "select_tiers",
]


# Runtime registry + refresh/eval/promote (hull addition over the web-core port)
# is imported at the top of this module and re-exported via __all__.
__all__ += [
    "ModelRegistry",
    "PromotionDecision",
    "RefreshReport",
    "challengers",
    "decide_promotion",
    "eval_needed",
    "incumbent_or_slug",
    "refresh",
]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _fetched_iso(epoch: float | None) -> str | None:
    return _now_iso() if epoch is None else datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


def _record_status(
    status_out: dict[str, dict[str, Any]] | None,
    name: str,
    status: str,
    *,
    row_count: int = 0,
    reason: str | None = None,
    fetched_at: str | None = None,
    board_updated_at: str | None = None,
    attribution: str | None = None,
    requires_golden_set_confirmation: bool = False,
    optional: bool = False,
) -> None:
    if status_out is not None:
        status_out[name] = SourceStatus(
            status,
            fetched_at=fetched_at,
            row_count=row_count,
            reason=reason,
            board_updated_at=board_updated_at,
            attribution=attribution,
            requires_golden_set_confirmation=requires_golden_set_confirmation,
            optional=optional,
        ).to_dict()


def _fetch_source(
    source: Source,
    cache: FileCache | None,
    refresh: bool,
    status_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, SourceRecord]:
    """Fetch one source through the cache; empty/failed fetch -> try stale snapshot.

    When ``status_out`` is given, records per-source health (ok / stale /
    missing / unimplemented_access) under the source's name.
    """
    golden_gate = bool(getattr(source, "requires_golden_set_confirmation", False))
    if isinstance(source, UnimplementedSource):
        _record_status(status_out, source.name, "unimplemented_access", reason=source.reason)
        return {}
    if cache is not None and not refresh:
        cached = cache.get(source.name, source.ttl_seconds)
        if cached is not None:
            # boards-v2: same-process source singletons keep the metadata a
            # fresh fetch captured earlier in this run, so a cache hit for a
            # later profile still publishes board_updated_at/attribution; a
            # cross-run cache hit (fresh process, no fetch yet) honestly
            # records None - a stale cache cannot re-derive them.
            _record_status(
                status_out,
                source.name,
                "ok",
                row_count=len(cached),
                fetched_at=_fetched_iso(cache.fetched_at(source.name)),
                board_updated_at=getattr(source, "board_updated_at", None),
                attribution=getattr(source, "attribution", None),
                requires_golden_set_confirmation=golden_gate,
            )
            return {k: SourceRecord.from_dict(v) for k, v in cached.items()}
    try:
        records = source.fetch()
    except Exception as exc:  # plugin sources that do not inherit _BaseSource
        logger.warning("model_selection source raised: source=%s error=%s", source.name, exc)
        records = {}
    if records:
        if cache is not None:
            cache.set(source.name, {k: r.to_dict() for k, r in records.items()})
        # boards-v2: sources may capture board_updated_at (API/commit metadata)
        # and attribution (e.g. CC BY 4.0) at fetch time; recorded only on a
        # fresh fetch — a stale-cache hit cannot re-derive them. A source may
        # also flag ``degraded_reason`` while still serving rows (e.g. jevals
        # static anchor): the board contributes evidence but is no longer live.
        degraded = getattr(source, "degraded_reason", None)
        _record_status(
            status_out,
            source.name,
            "degraded" if degraded else "ok",
            row_count=len(records),
            reason=degraded,
            fetched_at=_now_iso(),
            board_updated_at=getattr(source, "board_updated_at", None),
            attribution=getattr(source, "attribution", None),
            requires_golden_set_confirmation=golden_gate,
        )
        return records
    reason = getattr(source, "missing_reason", None) or "empty_fetch"
    if cache is not None:
        stale = cache.get(source.name, float("inf"), allow_stale=True)
        if stale:
            logger.info("model_selection using stale cache: source=%s", source.name)
            _record_status(
                status_out,
                source.name,
                "stale",
                row_count=len(stale),
                reason=f"{reason}; served from stale cache",
                fetched_at=_fetched_iso(cache.fetched_at(source.name)),
            )
            return {k: SourceRecord.from_dict(v) for k, v in stale.items()}
    is_optional_free_key = bool(getattr(source, "optional_on_free_key", False)) and reason in (
        "aa_api_key_required",
        "aa_decision_index_optional_on_free_key",
    )
    _record_status(
        status_out,
        source.name,
        "optional" if is_optional_free_key else "missing",
        reason=reason,
        optional=is_optional_free_key,
    )
    return records


def candidates(
    task: TaskProfile | str,
    *,
    refresh: bool = False,
    cache: FileCache | None = None,
    sources: Mapping[str, Source] | None = None,
    status_out: dict[str, dict[str, Any]] | None = None,
    provider_credits: Mapping[str, Mapping[str, Any]] | None = None,
    include_local: bool = False,
) -> list[ModelCandidate]:
    """Ranked candidate list for a task, quality-prioritized rank aggregation
    over anchor-calibrated ``cand.quality`` + price, dominance-filtered, weak after.

    ``include_local`` defaults to ``False`` (cloud SaaS mode): local ONNX
    models (``fastretrieval_local``) are excluded unless the caller explicitly
    opts in with ``include_local=True`` (e.g. local MCP servers).

    ``sources`` overrides the registry (tests/plugins); defaults to
    ``SOURCE_REGISTRY``. Names in the TaskProfile resolve against the map;
    a name missing from the override map is skipped fail-open (registry
    defaults resolve everything).

    ``status_out`` (optional) collects per-source health as
    ``{source_name: {status, fetched_at, row_count, reason}}`` — the same dict
    can be reused across ``candidates()`` calls (the publisher does exactly
    that for its ``source_status`` snapshot block).

    ``provider_credits`` (optional) maps provider name -> ``{"credit_usd": ...,
    "min_reserve_usd": ...}`` so active credits discount ``effective_cash_cost_1m``
    and naturally prefer credited routes (e.g. Neon) over cash-burning providers
    while preserving quality/ZDR gates and auto-reverting when credits drop to
    or below ``min_reserve_usd``.

    Returns ``[]`` when no catalog backbone supplies rows
    (``or_backbone_empty`` is logged): without catalog rows there is nothing
    the module is allowed to auto-promote. Free-tier (':free') models are
    never selected; $0 OpenRouter catalog prices without the suffix (OR rerank
    segments) count as unpriced, not free, whereas ``provider="local"`` keeps
    ``cost_1m_blended=0.0``.
    """
    profile = get_task(task)
    registry = sources if sources is not None else SOURCE_REGISTRY
    use_cache = cache if sources is None else None  # fixtures/plugins do not write cache

    or_source = registry.get("openrouter_models")
    neon_source = registry.get("neon_gateway_models")
    local_source = registry.get("fastretrieval_local")

    use_neon = neon_source is not None and (
        sources is not None or (isinstance(neon_source, NeonGatewayModelsSource) and neon_source.is_configured())
    )
    use_local = (
        include_local and local_source is not None and (sources is not None or profile.name in ("embedding", "rerank"))
    )

    if or_source is None and not use_neon and not use_local:
        logger.warning("model_selection: missing openrouter_models backbone")
        _record_status(status_out, "openrouter_models", "missing", reason="backbone_source_absent")
        return []

    catalog_records: dict[str, SourceRecord] = {}
    if or_source is not None:
        catalog_records.update(_fetch_source(or_source, use_cache, refresh, status_out))
    if use_neon and neon_source is not None:
        catalog_records.update(_fetch_source(neon_source, use_cache, refresh, status_out))
    if use_local and local_source is not None:
        local_rows = _fetch_source(local_source, use_cache, refresh, status_out)
        if sources is None and profile.name in ("embedding", "rerank"):
            want_seg = "embeddings" if profile.name == "embedding" else "rerank"
            local_rows = {k: v for k, v in local_rows.items() if want_seg in (v.raw.get("_or_segments") or [])}
        catalog_records.update(local_rows)

    or_records = catalog_records
    if not or_records:
        logger.warning(
            "model_selection or_backbone_empty: task=%s — no catalog-listed models to "
            "auto-promote; pass a sources override with joinable catalog entries to proceed",
            profile.name,
        )
        return []

    # Modality gate (profile decision, 2026-10-09): rows that ONLY exist in
    # OR's structured-decisions segment enter the candidate pool of the
    # ``decision`` profile alone. Chat/embed/rerank profiles never see them,
    # even if a board name would match. Records missing the segment tag
    # (older cached rows) are treated as text and never gated.
    if profile.name != "decision":
        gated: dict[str, SourceRecord] = {}
        for slug, rec in or_records.items():
            segs = rec.raw.get("_or_segments")
            if segs == ["decisions"]:
                continue
            gated[slug] = rec
        if len(gated) != len(or_records):
            logger.info(
                "model_selection modality gate: dropped %d decisions-only catalog rows for task=%s",
                len(or_records) - len(gated),
                profile.name,
            )
        or_records = gated

    source_records: dict[str, dict[str, SourceRecord]] = {}
    for name in (*profile.specialized_sources, *profile.aggregate_sources):
        source = registry.get(name)
        if source is None:
            continue  # source missing from an override map — fail-open
        source_records[name] = _fetch_source(source, use_cache, refresh, status_out)

    # boards-v2 usage feeds (2026-10-09): fetched OUTSIDE the board map —
    # they are not quality boards and must never enter scores/evidence.
    usage_records: dict[str, SourceRecord] = {}
    for name in profile.usage_sources:
        source = registry.get(name)
        if source is None:
            continue
        for key, rec in _fetch_source(source, use_cache, refresh, status_out).items():
            usage_records[key] = rec

    cands = join_sources(or_records, source_records, task=profile, status_out=status_out)
    version_guard(cands)
    minmax_normalize(cands)
    anchor_calibrate(cands)
    blend_quality(cands, profile)
    unmeasured = len(cands) - sum(1 for c in cands if c.scores)
    if unmeasured:
        logger.info("model_selection: dropped %d catalog rows with no board score", unmeasured)
    cands = [c for c in cands if c.scores]
    for cand in cands:
        cand.cost_1m_blended = blended_cost_1m(cand, profile)
    # Free-tier exclusion (2026-10-07 directive): OR's ':free' promo variants
    # are never selected. A $0 catalog price WITHOUT the suffix (e.g. the
    # rerank segment — OR bills per request, not per token) is "no price
    # signal", not free: cost drops to None so the model stays listed but
    # cannot take a price rank (2026-10-08 directive).
    free = [c for c in cands if c.cost_1m_blended == 0 and str(c.or_slug or "").endswith(":free")]
    unpriced_zero = 0
    for cand in cands:
        if cand.cost_1m_blended == 0 and cand not in free and cand.provider not in ("local", "neon"):
            cand.cost_1m_blended = None
            unpriced_zero += 1
    if free:
        logger.info("model_selection: excluded %d free-tier models", len(free))
    if unpriced_zero:
        logger.info("model_selection: %d $0-catalog rows treated as unpriced", unpriced_zero)
    cands = [c for c in cands if c not in free]
    for cand in cands:
        cand.effective_cash_cost_1m = effective_cash_cost_1m(cand, provider_credits)
    compute_task_costs(cands, profile)
    if profile.constraints.require_zdr and sources is None:
        need_zdr = [c for c in cands if c.zdr_available is None and c.provider == "openrouter"]
        if need_zdr:
            enrich_uptime(need_zdr, limit=20)
    cands = [c for c in cands if passes_constraints(c, profile.constraints)]

    # OR usage -> or_task_spend_share (boards-v2 2026-10-09): share of this
    # pool's OR spend (total tokens over the trailing window), used ONLY as
    # the quadrant tie-break; absence stays None (neutral). Never a board or
    # quality axis.
    if usage_records:
        pool_tokens: dict[int, float] = {}
        for cand in cands:
            rec = usage_records.get((cand.or_slug or "").split(":", 1)[0])
            if rec is not None and rec.score is not None:
                pool_tokens[id(cand)] = rec.score
        total = sum(pool_tokens.values())
        if total > 0:
            for cand in cands:
                if id(cand) in pool_tokens:
                    cand.or_task_spend_share = pool_tokens[id(cand)] / total

    # Quality-prioritized rank-aggregation picker (2026-12-25 overhaul):
    # - Single unified quality axis: ``cand.quality`` drives BOTH dominance
    #   filtering AND ``board_rank`` (zero ``quality <= 0.0`` Pareto winners).
    # - Quality floor gate (when >= 5 strong candidates exist): models more
    #   than ``profile.quality_floor_delta`` below pool max quality trail off
    #   the frontier so cheap mediocre/antique models never take top ranks.
    # - Quality-weighted rank sum: ``quality_rank_weight * board_rank +
    #   price_rank`` (default 2.0x quality priority), tie-broken by
    #   ``rank_distance = |board_rank - price_rank|``, then ``board_rank``.
    def _candidate_cost(c: ModelCandidate) -> float | None:
        if c.effective_task_cost_1m is not None:
            return c.effective_task_cost_1m
        return c.effective_cash_cost_1m if c.effective_cash_cost_1m is not None else c.cost_1m_blended

    def _strong(c: ModelCandidate) -> bool:
        return not c.weak_evidence and len(c.evidence) >= 2 and _candidate_cost(c) is not None

    strong = [c for c in cands if _strong(c)]
    weak = [c for c in cands if not _strong(c)]

    def _cost(c: ModelCandidate) -> float:
        cost = _candidate_cost(c)
        assert cost is not None  # filtered into ``strong`` above
        return cost

    qualities = {id(c): c.quality for c in strong}
    costs = {id(c): _cost(c) for c in strong}

    below_floor: set[int] = set()
    if len(strong) >= 5:
        q_max = max(qualities.values())
        q_floor = max(40.0, q_max - profile.quality_floor_delta)
        for c in strong:
            if qualities[id(c)] < q_floor:
                below_floor.add(id(c))
        if len(below_floor) == len(strong):
            below_floor.clear()

    eligible = [c for c in strong if id(c) not in below_floor]
    dominated: set[int] = set()
    for c in eligible:
        q, cost = qualities[id(c)], costs[id(c)]
        for other in eligible:
            if other is c:
                continue
            oq, ocost = qualities[id(other)], costs[id(other)]
            if oq >= q and ocost <= cost and (oq > q or ocost < cost):
                dominated.add(id(c))
                break
    ranked_pool = [c for c in eligible if id(c) not in dominated]
    trail = [c for c in strong if id(c) in dominated or id(c) in below_floor]

    board_order = sorted(ranked_pool, key=lambda c: (-qualities[id(c)], c.or_slug or ""))
    price_order = sorted(ranked_pool, key=lambda c: (costs[id(c)], -qualities[id(c)]))
    board_rank = {id(c): i + 1 for i, c in enumerate(board_order)}
    price_rank = {id(c): i + 1 for i, c in enumerate(price_order)}

    # Continuous quality-prioritized log-cost utility on the non-dominated frontier:
    # avoids the Pareto-frontier rank-sum trap (where price_rank == K+1-board_rank
    # causes linear rank sums to ignore price or degenerate to median) while keeping
    # quality strongly dominant (w_q = 0.80..0.85) and rewarding genuine 3x-100x
    # cost/credit advantages via a 1.5-decade (~31x) log-cost floor span.
    log_eps = 0.01
    log_costs = {id(c): math.log10(max(costs[id(c)], 0.0) + log_eps) for c in ranked_pool}
    log_min = min(log_costs.values()) if log_costs else 0.0
    log_max = max(log_costs.values()) if log_costs else 0.0
    log_span = max(log_max - log_min, 1.5)
    w_q = profile.quality_utility_weight
    keyed = []
    for cand in ranked_pool:
        cand.rank_distance = abs(board_rank[id(cand)] - price_rank[id(cand)])
        q_norm = qualities[id(cand)] / 100.0
        cost_save = (log_max - log_costs[id(cand)]) / log_span
        utility = w_q * q_norm + (1.0 - w_q) * cost_save
        keyed.append(
            (
                -utility,
                cand.rank_distance,
                board_rank[id(cand)],
                cand,
            )
        )
    keyed.sort(key=lambda t: (t[0], t[1], t[2]))
    ranked = [t[3] for t in keyed]
    for i, cand in enumerate(ranked):
        cand.pareto_rank = i
    trail.sort(key=lambda c: (-qualities[id(c)], c.or_slug or ""))
    weak.sort(key=lambda c: -c.quality)
    cands = ranked + trail + weak
    return cands


def pick(
    task: TaskProfile | str,
    *,
    strategy: Literal["knee", "quadrant", "cheapest"] = "knee",
    refresh: bool = False,
    cache: FileCache | None = None,
    sources: Mapping[str, Source] | None = None,
    provider_credits: Mapping[str, Mapping[str, Any]] | None = None,
    include_local: bool = False,
) -> ModelCandidate | None:
    """Pick one model per strategy; ``None`` when no candidate survives."""
    return _pick(
        candidates(
            task,
            refresh=refresh,
            cache=cache,
            sources=sources,
            provider_credits=provider_credits,
            include_local=include_local,
        ),
        strategy,
    )


def enrich_uptime(cands: list[ModelCandidate], *, limit: int = 20) -> list[ModelCandidate]:
    """Fetch uptime_1d + zdr_available from OR /endpoints for the top-N candidates.

    Call AFTER shortlisting (1 request/model). Constraint ``min_uptime_1d``
    only filters when the field has data; ``require_zdr`` is fail-closed on
    this data.
    """
    for cand in cands[:limit]:
        stats = fetch_endpoint_stats(cand.or_slug)
        if not stats:
            continue
        cand.uptime_1d = stats.get("uptime_1d")
        # The /endpoints/zdr catalog is authoritative for a positive flag; the per-model
        # endpoints payload only upgrades unknown values (never downgrades a confirmed True).
        if stats.get("zdr_available") is True or cand.zdr_available is None:
            cand.zdr_available = stats.get("zdr_available")
    return cands


@dataclass(frozen=True)
class TierSelection:
    """Per-task tier picks derived from a ranked candidate list."""

    primary: ModelCandidate | None = None
    economy: ModelCandidate | None = None
    high_tier: ModelCandidate | None = None
    fallback: list[ModelCandidate] = field(default_factory=list)


def select_tiers(cands: list[ModelCandidate], *, require_zdr: bool = False) -> TierSelection:
    """Pick primary/economy/high_tier/fallback from ``candidates()`` output.

    ``primary`` is the best utility (cost-optimal) frontier member, ``economy`` the
    cheapest, ``high_tier`` the highest quality, ``fallback`` up to two others. The pool is
    the ranked frontier (``pareto_rank`` set), restricted to confirmed-ZDR models when
    ``require_zdr``; when no frontier member qualifies it falls back to any cost-known
    candidate with the same ZDR restriction.
    """

    def _ok(c: ModelCandidate) -> bool:
        return not require_zdr or c.zdr_available is True

    pool = [c for c in cands if c.pareto_rank is not None and _ok(c)]
    pool.sort(key=lambda c: c.pareto_rank if c.pareto_rank is not None else 0)
    if not pool:
        pool = [c for c in cands if effective_cost(c) != math.inf and _ok(c)]
    if not pool:
        return TierSelection()
    primary = pool[0]
    economy = min(pool, key=lambda c: (effective_cost(c), -c.quality))
    high_tier = max(pool, key=lambda c: (c.quality, -effective_cost(c)))
    others = [c for c in pool if c is not primary]
    distinct = [c for c in others if c is not economy and c is not high_tier]
    fallback = (distinct + [c for c in others if c not in distinct])[:2]
    return TierSelection(primary=primary, economy=economy, high_tier=high_tier, fallback=fallback)
