"""Join sources into the OpenRouter backbone + normalize/blend scores + prefilter.

Backbone = OR ``/api/v1/models`` (text + embeddings + rerank segments): a
model that is not in the OR catalog never becomes a candidate (2026-10-08
directive: embed/rerank picks must be OR-servable too). Join key priority:
canonical_slug -> id -> hugging_face_id -> slug of display name.

Cost semantics: ``ModelCandidate.cost_1m_blended`` is ``None`` when no OR
pricing can be parsed (unlisted / free / unknown). ``None``-cost candidates
are excluded from the pareto frontier — without a cost signal a model cannot
be a best-value pick (it also cannot be beaten on price, which would make the
frontier meaningless).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hull_core.model_selection.board_aliases import BOARD_ALIASES, UNMATCHED_REPORT_LIMIT
from hull_core.model_selection.sources import SourceRecord, slugify
from hull_core.model_selection.tasks import Constraints, TaskProfile

logger = logging.getLogger(__name__)

_COST_UNKNOWN = math.inf
DEFAULT_CREDIT_CASH_MULTIPLIER = 0.01


@dataclass
class ModelCandidate:
    """A routable model candidate after join + normalize + pareto."""

    or_slug: str  # primary catalog route id (OpenRouter id, neon/<id>, or local model id)
    provider: str = "openrouter"
    name: str = ""
    hf_id: str | None = None
    litellm_id: str | None = None
    canonical_slug: str | None = None
    scores: dict[str, float] = field(default_factory=dict)  # per-source, normalized 0-100
    raw_scores: dict[str, float] = field(default_factory=dict)  # per-source, as published (pre-normalization)
    score_cis: dict[str, float] = field(default_factory=dict)
    board_versions: dict[str, str] = field(default_factory=dict)
    quality: float = 0.0  # blended 0-100
    quality_ci: float | None = None
    cost_1m_blended: float | None = None  # USD / 1M tokens per task token_mix; None = unknown cost
    effective_cash_cost_1m: float | None = None  # credit-weighted out-of-pocket USD / 1M tokens
    task_cost_multiplier: float = 1.0  # measured verbosity/reasoning token multiplier vs pool median
    task_cost_source: str | None = None  # provenance: "measured:<boards>", "prior:reasoning", or None
    task_cost_1m: float | None = None  # pre-credit task cost = cost_1m_blended * task_cost_multiplier
    effective_task_cost_1m: float | None = None  # post-credit task cost = effective_cash_cost_1m * task_cost_multiplier
    board_telemetry: dict[str, dict[str, float]] = field(default_factory=dict)  # per-board tokens/cost telemetry
    context: int = 0
    modalities: tuple[str, ...] = ()
    supported_parameters: tuple[str, ...] = ()
    uptime_1d: float | None = None
    zdr_available: bool | None = None
    or_task_spend_share: float | None = None
    pareto_rank: int | None = None  # 0..k-1 on the frontier; None = dominated or unknown cost
    rank_distance: int | None = None  # |board_rank - price_rank|; None when no price rank
    evidence: tuple[str, ...] = ()  # boards that contributed a score
    weak_evidence: bool = False  # fewer than two contributing boards (honest label)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def openrouter_slug(self) -> str:
        """Primary routing key (OpenRouter slug or provider-qualified route id)."""
        return self.or_slug


def _alias_index(or_records: dict[str, SourceRecord]) -> dict[str, str]:
    """Alias -> or_slug index: id, canonical_slug, hugging_face_id, slug(name)."""
    index: dict[str, str] = {}
    tilde: list[tuple[str, str]] = []
    for slug, rec in or_records.items():
        row = rec.raw
        keys = {slug, slugify(slug)}
        canonical = row.get("canonical_slug")
        if canonical:
            keys.add(canonical)
            keys.add(slugify(canonical))
        hf = row.get("hugging_face_id")
        if hf:
            keys.add(hf)
            keys.add(slugify(hf))
        name = rec.name or row.get("name")
        if name:
            keys.add(slugify(name))
        for k in keys:
            index.setdefault(k, slug)
        # Tilde-prefix alias routes (profile decision, 2026-10-09): OR lists
        # redirect ids like "~typesafe/jev-latest" whose ``alias_target.slug``
        # names the concrete route they resolve to. A second pass maps the
        # alias id (and its target slug) onto the target catalog entry — only
        # when the target really is in the catalog, never guessed.
        if str(slug).startswith("~") and isinstance(row.get("alias_target"), dict):
            target = str(row["alias_target"].get("slug") or "")
            if target:
                tilde.append((slug, target))
    for tilde_slug, target in tilde:
        if target in or_records:
            # a tilde id is a pure redirect — it must resolve to the concrete
            # target route, never to itself
            index[tilde_slug] = target
            index[slugify(tilde_slug)] = target
            index.setdefault(target, target)
            index.setdefault(slugify(target), target)
    return index


def _part_index(or_records: dict[str, SourceRecord]) -> dict[str, list[str]]:
    """Model-part -> or_slugs index: last ``/`` segment of each slug, slugified.

    Boards frequently publish vendor-less keys (``claude-opus-5-5`` vs the
    catalog's ``anthropic/claude-opus-5.5``). The part maps back only when it
    is unique across the catalog — ambiguous parts stay unmatched.
    """
    index: dict[str, list[str]] = {}
    for slug in or_records:
        part = slugify(slug.rsplit("/", 1)[-1])
        slugs = index.setdefault(part, [])
        if slug not in slugs:
            slugs.append(slug)
    return index


# --- Escalating name normalization (2026-10-08 join fix) ----------------------
#
# Board-side join audit (live OR catalog + 13 boards, 2026-10-08) split the
# unmatched rows into (a) legitimately non-OR models — UGI community
# finetunes, open_medical_llm biomedical finetunes, GAIA agent scaffolds,
# retired claude-3.x/gemini-1.x rows — and (b) OR-listed models lost to
# spelling: dated snapshots (``claude-opus-4-5-20251101``), route markers
# (``-preview``/``-thinking``/``-latest``), vendor-prefixed keys
# (``alibaba_qwen3.8-27b``, ``xai-grok-4.3``), version-dot placement
# (``qwen2-5-7b-instruct`` vs ``qwen-2.5-7b-instruct``) and token order
# (``claude-4-1-opus`` vs ``claude-opus-4.1``). The ladder below rescues
# class (b) only, always uniqueness-gated against the catalog: an ambiguous
# variant stays unmatched instead of guessing.

_ROUTE_MARKERS = frozenset({"non-thinking", "thinking", "preview", "exp", "beta", "latest", "instruct", "it", "chat"})
_QUANT_TAILS = frozenset({"gguf", "f16", "fp16", "bf16", "fp8", "int8", "int4", "nvfp4", "awq", "gptq", "exl2"})
_DATE_TAIL = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")
_SHORT_DATE_TAIL = re.compile(r"-\d{4}$")
_VERSION_ZERO_TAIL = re.compile(r"-v(\d+)-0$")
# Vendor org tokens boards prepend with ``-`` or ``_`` where OR uses ``/``.
_VENDOR_PREFIXES: tuple[str, ...] = (
    "meta-llama",
    "deepseek-ai",
    "mistralai",
    "moonshotai",
    "anthropic",
    "microsoft",
    "alibaba",
    "cohere",
    "deepseek",
    "google",
    "minimax",
    "mistral",
    "moonshot",
    "nvidia",
    "openai",
    "perplexity",
    "amazon",
    "qwen",
    "x-ai",
    "xai",
    "z-ai",
    "zai",
)
# Tokens a catalog slug may have beyond a board key and still be the same
# model route: dates, preview classes, and the instruction-tuned suffixes
# (``-it``/``-instruct``) — boards publish bare names (``gemma-3-12b``,
# ``qwen2-vl-72b``) while OR lists only the served instruct route. Model
# variants beyond that (``-thinking``, size suffixes) stay distinct.
_PREFIX_MARKERS = re.compile(r"^(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{4}|preview|exp|beta|latest|it|instruct)$")
_MAX_STRIPS = 4


def _condensed(key: str) -> str:
    """Alnum-only form so ``qwen2-5`` == ``qwen-2.5`` == ``qwen25``."""
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _strip_one_tail(key: str) -> str | None:
    """One tail-token normalization round: version-zero collapse, date, then
    route-marker/quant token. ``None`` when nothing applies."""
    if _VERSION_ZERO_TAIL.search(key):
        return _VERSION_ZERO_TAIL.sub(r"-v\1", key)
    if _DATE_TAIL.search(key):
        return _DATE_TAIL.sub("", key)
    if _SHORT_DATE_TAIL.search(key):
        return _SHORT_DATE_TAIL.sub("", key)
    head, sep, last = key.rpartition("-")
    if sep and (last in _ROUTE_MARKERS or last in _QUANT_TAILS):
        return head
    return None


def _strip_vendor(key: str) -> str | None:
    """Drop one leading vendor-org token (longest match first)."""
    for vendor in _VENDOR_PREFIXES:
        if key.startswith(vendor + "-"):
            return key[len(vendor) + 1 :]
    return None


def _variant_lattice(key: str) -> list[tuple[str, int]]:
    """``(variant, strip_count)`` pairs reachable by tail strips and vendor
    strips, fewest-strips first (original excluded). Bounded depth keeps the
    lattice from drifting into unrelated model names."""
    out: dict[str, int] = {}
    frontier: list[tuple[int, str]] = [(0, key)]
    while frontier:
        cost, cur = frontier.pop()
        for step in (_strip_one_tail(cur), _strip_vendor(cur)):
            if not step:
                continue
            nxt = cost + 1
            if nxt > _MAX_STRIPS:
                continue
            if step not in out or out[step] > nxt:
                out[step] = nxt
                frontier.append((nxt, step))
    return sorted(out.items(), key=lambda t: (t[1], t[0]))


class _JoinIndexes:
    """OR-side indexes for the escalation ladder, precomputed once per join.

    Route variants (``:batch``, ``:free`` suffixes) are excluded here: they
    share the base model's quality and the exact-match alias index already
    reaches them directly, while their twin parts would only add ambiguity.
    """

    def __init__(self, or_records: dict[str, SourceRecord]) -> None:
        self.alias: dict[str, str] = _alias_index(or_records)
        self.part: dict[str, list[str]] = _part_index(or_records)
        self.cond_part: dict[str, list[str]] = {}
        self.cond_full: dict[str, list[str]] = {}
        self.sorted_part: dict[str, list[str]] = {}
        self.prefix_part: dict[str, list[str]] = {}
        for slug in or_records:
            base = slug.split(":", 1)[0]
            part = slugify(base.rsplit("/", 1)[-1])
            tokens = part.split("-")
            self.cond_part.setdefault(_condensed(part), []).append(slug)
            self.cond_full.setdefault(_condensed(base), []).append(slug)
            if len(tokens) >= 3:
                self.sorted_part.setdefault(" ".join(sorted(tokens)), []).append(slug)
            for i in range(1, len(tokens)):
                if _PREFIX_MARKERS.match(tokens[-i]):
                    hits = self.prefix_part.setdefault("-".join(tokens[:-i]), [])
                    if slug not in hits:
                        hits.append(slug)

    @staticmethod
    def _unique(hits: list[str] | None) -> str | None:
        return hits[0] if hits and len(hits) == 1 else None

    def _by_part(self, key: str) -> str | None:
        """Exact part/alias hit for a (possibly transformed) board variant."""
        for cand in (key.rsplit("/", 1)[-1], key):
            hit = self._unique(self.part.get(cand))
            if hit:
                return hit
        return self.alias.get(key)

    def rescue(self, key: str, name: str) -> str | None:
        """Escalating uniqueness-gated match for one board row: tail/date
        strips -> vendor strip -> condensed -> sorted tokens -> prefix+route
        marker. Fewest transformations wins; an ambiguous level is skipped
        (deeper levels may still disambiguate) and full ambiguity -> None."""
        base = slugify(key)
        lattices = [[(base, 0), *_variant_lattice(base)]]
        display = slugify(name) if name else ""
        if display and display != base:
            lattices.append([(display, 0), *_variant_lattice(display)])
        for lattice in lattices:
            for variant, _cost in lattice:
                hit = self._by_part(variant) or self._unique(self.cond_part.get(_condensed(variant.rsplit("/", 1)[-1])))
                if hit:
                    return hit
                tokens = variant.split("-")
                if len(tokens) >= 3:
                    hit = self._unique(self.sorted_part.get(" ".join(sorted(tokens))))
                    if hit:
                        return hit
                hit = self._unique(self.cond_full.get(_condensed(variant)))
                if hit:
                    return hit
                hit = self._unique(self.prefix_part.get(variant))
                if hit:
                    return hit
        return None


def _match_key(
    rec: SourceRecord,
    alias_index: dict[str, str],
    part_index: dict[str, list[str]] | None = None,
    join_indexes: "_JoinIndexes | None" = None,
) -> str | None:
    for cand in (rec.key, slugify(rec.key), slugify(rec.name) if rec.name else None):
        if cand and cand in alias_index:
            return alias_index[cand]
    if part_index is not None:
        for cand in (slugify(rec.key), slugify(rec.name) if rec.name else None):
            hits = part_index.get(cand) if cand else None
            if hits and len(hits) == 1:
                return hits[0]
    if join_indexes is not None:
        return join_indexes.rescue(rec.key, rec.name)
    return None


def join_sources(
    or_records: dict[str, SourceRecord],
    source_records: dict[str, dict[str, SourceRecord]],
    *,
    task: TaskProfile | None = None,
    status_out: dict[str, dict[str, Any]] | None = None,
) -> list[ModelCandidate]:
    """Join every source into the OR backbone. Unmatched records are dropped.

    Scores come ONLY from fetched board records (all boards join equally —
    specialized and aggregate alike). The OpenRouter catalog is the pricing/
    routing backbone, never a source of quality; models with no board score
    are not measurable and are filtered downstream (boards-first
    qualification). Picks must be OR-servable (2026-10-08 directive), so
    board rows that match no OR catalog entry create no candidate.

    boards-v2 (2026-10-09): sources declared in ``board_aliases.BOARD_ALIASES``
    resolve their rows through the versioned explicit mapping table FIRST
    (uniqueness-gated ladder still applies to unmapped rows); rows matching
    nothing are REPORTED via ``status_out[source]["unmatched_names"]``, never
    guessed.
    """
    primary_records: dict[str, SourceRecord] = {}
    secondary_records: dict[str, SourceRecord] = {}
    candidates: dict[str, ModelCandidate] = {}
    canonical_siblings: dict[str, list[str]] = {}
    for slug, rec in or_records.items():
        row = rec.raw
        provider = str(row.get("provider") or "openrouter")
        if provider == "openrouter":
            primary_records[slug] = rec
        else:
            secondary_records[slug] = rec
        modality = str(row.get("architecture", {}).get("modality") or "")
        inputs = tuple(m.strip() for m in modality.split("->")[0].split("+") if m.strip())
        zdr_flag = (
            row.get("_or_zdr_available") if isinstance(row.get("_or_zdr_available"), bool) else row.get("zdr_available")
        )
        canonical = row.get("canonical_slug")
        candidates[slug] = ModelCandidate(
            or_slug=slug,
            provider=provider,
            name=rec.name,
            hf_id=row.get("hugging_face_id"),
            litellm_id=None,
            canonical_slug=canonical,
            context=int(row.get("context_length") or 0),
            modalities=inputs,
            supported_parameters=tuple(row.get("supported_parameters") or ()),
            zdr_available=zdr_flag if isinstance(zdr_flag, bool) else None,
            raw=row,
        )
        for group_key in (canonical, slug if provider == "openrouter" else None):
            if isinstance(group_key, str) and group_key:
                group = canonical_siblings.setdefault(group_key, [])
                if slug not in group:
                    group.append(slug)

    alias_index = _alias_index(primary_records)
    part_index = _part_index(primary_records)
    join_idx = _JoinIndexes(primary_records)
    sec_alias_index = _alias_index(secondary_records) if secondary_records else {}
    sec_part_index = _part_index(secondary_records) if secondary_records else {}
    sec_join_idx = _JoinIndexes(secondary_records) if secondary_records else None

    for source_name, records in source_records.items():
        if source_name in ("openrouter_models", "neon_gateway_models", "fastretrieval_local"):
            continue
        # boards-v2 (2026-10-09): explicit versioned name->or_slug mappings
        # win over the ladder; a mapped slug missing from the catalog is
        # UNMATCHED (reported — the table is authoritative, never re-guessed).
        alias_map = BOARD_ALIASES.get(source_name, {})
        matched = 0
        unmatched: list[str] = []
        for rec in records.values():
            mapped = alias_map.get(rec.key) or (alias_map.get(slugify(rec.name)) if rec.name else None)
            target_slugs: list[str] = []
            if mapped is not None:
                if mapped in candidates:
                    target_slugs.append(mapped)
                for sib in canonical_siblings.get(mapped, ()):
                    if sib not in target_slugs:
                        target_slugs.append(sib)
            else:
                slug = _match_key(rec, alias_index, part_index, join_idx)
                if slug is not None:
                    target_slugs.append(slug)
                    cand_obj = candidates[slug]
                    for key in (slug, cand_obj.canonical_slug):
                        if key:
                            for sib in canonical_siblings.get(key, ()):
                                if sib not in target_slugs and candidates[sib].provider != cand_obj.provider:
                                    target_slugs.append(sib)
                if sec_join_idx is not None and not any(candidates[t].provider != "openrouter" for t in target_slugs):
                    sec_slug = _match_key(rec, sec_alias_index, sec_part_index, sec_join_idx)
                    if sec_slug is not None:
                        if sec_slug not in target_slugs:
                            target_slugs.append(sec_slug)
                        sec_cand = candidates[sec_slug]
                        if sec_cand.canonical_slug:
                            for sib in canonical_siblings.get(sec_cand.canonical_slug, ()):
                                if sib not in target_slugs and candidates[sib].provider != sec_cand.provider:
                                    target_slugs.append(sib)
            if not target_slugs:
                if source_name in BOARD_ALIASES:  # declared boards report, empty map included
                    unmatched.append(rec.name or rec.key)
                continue
            matched += 1
            for target in target_slugs:
                cand = candidates[target]
                if rec.score is not None:
                    cand.scores[source_name] = rec.score
                    cand.raw_scores[source_name] = rec.score
                if rec.score_ci is not None:
                    cand.score_cis[source_name] = rec.score_ci
                if rec.board_version:
                    cand.board_versions[source_name] = rec.board_version
                if isinstance(rec.raw, dict):
                    tel: dict[str, float] = {}
                    for tkey in ("tokens_per_test", "cost_per_test_usd", "board_median_tokens_per_test"):
                        tval = rec.raw.get(tkey)
                        if isinstance(tval, (int, float)) and tval > 0:
                            tel[tkey] = float(tval)
                    if tel:
                        cand.board_telemetry[source_name] = tel
        if status_out is not None:
            # Self-monitoring: ``row_count=214 matched_count=0`` exposes a broken
            # join instead of silently falling back to catalog-embedded scores.
            entry = status_out.setdefault(source_name, {})
            entry["matched_count"] = matched
            # Zero-join starvation (2026-10-08): a board that fetched rows but
            # joined NONE of them into the OR backbone reports ``degraded`` —
            # ``ok`` would hide that the board contributes nothing to
            # OR-routable selection.
            if task is not None and matched == 0 and records:
                entry["status"] = "degraded"
                entry["reason"] = "zero_join"
            # boards-v2 unmapped-name report (2026-10-09): every alias-declared
            # board (including an intentionally empty map like arena_agent)
            # publishes the rows neither the table nor the ladder resolved, so
            # a renamed board or a delisted OR slug is visible in the snapshot
            # instead of silently dropped.
            if source_name in BOARD_ALIASES and unmatched:
                entry["unmatched_names"] = sorted(set(unmatched))[:UNMATCHED_REPORT_LIMIT]
                if len(unmatched) > UNMATCHED_REPORT_LIMIT:
                    entry["unmatched_names_total"] = len(unmatched)

    return list(candidates.values())


def version_guard(candidates: list[ModelCandidate]) -> None:
    """Drop scores from stale board versions when one source has many majors.

    AA re-baselines its index between major versions (e.g. v3 -> v4):
    cross-version comparison is wrong. Keep only the newest major version per
    source, drop the rest.
    """
    newest: dict[str, int] = {}
    for cand in candidates:
        for source, ver in cand.board_versions.items():
            m = re.match(r"v?(\d+)", ver)
            if m:
                newest[source] = max(newest.get(source, 0), int(m.group(1)))
    for cand in candidates:
        for source, ver in list(cand.board_versions.items()):
            m = re.match(r"v?(\d+)", ver)
            if m and int(m.group(1)) < newest[source]:
                logger.warning(
                    "model_selection version guard drop: source=%s model=%s version=%s newest=v%d",
                    source,
                    cand.or_slug,
                    ver,
                    newest[source],
                )
                cand.scores.pop(source, None)
                cand.score_cis.pop(source, None)


def minmax_normalize(candidates: list[ModelCandidate]) -> None:
    """Min-max normalize each board to 0-100 IN-PLACE before blending.

    A board with a single value (or all values equal) gives 100.0 to every
    scored model: nothing to differentiate on, let cost decide.
    """
    sources = {s for c in candidates for s in c.scores}
    for source in sources:
        vals = [c.scores[source] for c in candidates if source in c.scores]
        lo, hi = min(vals), max(vals)
        for cand in candidates:
            if source not in cand.scores:
                continue
            cand.scores[source] = 100.0 if hi == lo else (cand.scores[source] - lo) / (hi - lo) * 100.0


_PREFERRED_ANCHORS: tuple[str, ...] = (
    "epoch_eci",
    "arena",
    "mteb_v2",
    "jev_decision_index",
    "system_one_bench",
)
_ANCHOR_MIN_MODELS = 10
_ANCHOR_MIN_OVERLAP = 5
_ANCHOR_MIN_CORR = 0.2
# Behavioural boards (refusal/compliance) measure a different axis than capability: never anchor-align them.
_UNANCHORED_BOARDS: frozenset[str] = frozenset({"speechmap", "ugi_willingness"})
_AGG_BOARD_WEIGHTS: dict[str, float] = {"benchlm": 0.5}


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-9 or dy <= 1e-9:
        return 0.0
    return num / (dx * dy)


def anchor_calibrate(candidates: list[ModelCandidate]) -> None:
    """Align per-board 0-100 scores onto a common anchor distribution IN-PLACE.

    Eliminates Simpson's paradox across mixed-difficulty pools: narrow elite
    boards (e.g. ``livebench_v2``, ``healthbench``) no longer penalize late-2026
    frontier models to 0.0, while wide legacy-heavy boards (e.g. ``arena``) are
    compressed onto the continuous capability anchor (``epoch_eci`` for LLMs,
    ``mteb_v2`` for embeddings, ``jev_decision_index`` for decisions).

    Small pools (no board with >= 10 scored models) are untouched so small
    specialized boards and synthetic unit tests keep exact min-max scores.
    """
    board_counts: dict[str, int] = {}
    for cand in candidates:
        for src in cand.scores:
            if src in _UNANCHORED_BOARDS:
                continue
            board_counts[src] = board_counts.get(src, 0) + 1
    if len(board_counts) < 2:
        return

    anchor_name: str | None = None
    for preferred in _PREFERRED_ANCHORS:
        if board_counts.get(preferred, 0) >= _ANCHOR_MIN_MODELS:
            anchor_name = preferred
            break
    if anchor_name is None:
        broadest = max(board_counts, key=lambda b: board_counts[b])
        if board_counts[broadest] < _ANCHOR_MIN_MODELS:
            return
        anchor_name = broadest

    anchor_map: dict[int, float] = {id(c): c.scores[anchor_name] for c in candidates if anchor_name in c.scores}
    calibrated_boards: set[str] = {anchor_name}
    remaining = sorted(b for b in board_counts if b != anchor_name)

    # Up to 2 passes: pass 1 aligns direct-overlap boards (e.g. arena, livebench_v2,
    # scale_seal, vals_*); pass 2 aligns specialized boards that overlap with
    # newly calibrated boards (e.g. arena -> specialized slices).
    for _pass in range(2):
        progressed = False
        next_remaining: list[str] = []
        for board in remaining:
            overlap = [c for c in candidates if board in c.scores and id(c) in anchor_map]
            if len(overlap) < _ANCHOR_MIN_OVERLAP:
                next_remaining.append(board)
                continue
            b_vals = [c.scores[board] for c in overlap]
            a_vals = [anchor_map[id(c)] for c in overlap]
            corr = _pearson(b_vals, a_vals)
            mu_b = sum(b_vals) / len(b_vals)
            mu_a = sum(a_vals) / len(a_vals)
            sd_b = math.sqrt(sum((v - mu_b) ** 2 for v in b_vals) / len(b_vals))
            sd_a = math.sqrt(sum((v - mu_a) ** 2 for v in a_vals) / len(a_vals))
            if corr >= _ANCHOR_MIN_CORR and sd_b > 1e-6 and sd_a > 1e-6:
                scale = corr * (sd_a / sd_b)
                for cand in candidates:
                    if board not in cand.scores:
                        continue
                    aligned = mu_a + scale * (cand.scores[board] - mu_b)
                    cand.scores[board] = min(max(aligned, 0.0), 100.0)
                for cand in candidates:
                    if board in cand.scores and id(cand) not in anchor_map:
                        anchor_map[id(cand)] = cand.scores[board]
                calibrated_boards.add(board)
                progressed = True
            else:
                next_remaining.append(board)
        remaining = next_remaining
        if not progressed or not remaining:
            break


def _weighted_mean(score_items: list[tuple[str, float]], weights: Mapping[str, float] | None = None) -> float:
    if not score_items:
        return 0.0
    if not weights:
        return sum(v for _, v in score_items) / len(score_items)
    total_w = 0.0
    total_v = 0.0
    for src, val in score_items:
        w = weights.get(src, 1.0)
        total_w += w
        total_v += w * val
    return total_v / total_w if total_w > 0 else 0.0


def blend_quality(candidates: list[ModelCandidate], task: TaskProfile) -> None:
    """Compute candidate quality from specialized and/or general boards.

    When ``task.two_tier`` is True and ``aggregate_sources`` is non-empty:
    Tier 1 uses ``specialized_sources`` whenever specialized coverage reaches
    ``task.specialized_coverage_threshold``; otherwise Tier 2 falls back to
    ``aggregate_sources`` cleanly.

    Otherwise (default coverage-gated shrinkage blend):
    - Both specialized and general present: blends them using
      ``w_eff = w_spec * n_spec / (n_spec + 1)`` when the task declares
      multiple specialized boards (or ``w_spec`` for single-board tasks).
    - General only: uses general mean (models new to specialized boards are
      not dropped).
    - Specialized only on a general-backed task: applies mild shrinkage toward
      the pool midpoint when ``n_spec >= 2`` so unanchored niche models cannot
      outrank broadly verified frontier models while still keeping an honest
      non-zero quality score.

    Evidence semantics: fewer than TWO contributing boards is weak evidence.
    """
    spec = set(task.specialized_sources)
    agg = set(task.aggregate_sources)
    scored = [c for c in candidates if c.scores]
    covered = sum(1 for c in scored if spec & set(c.scores))
    coverage = (covered / len(scored)) if scored else 0.0
    threshold = task.specialized_coverage_threshold
    spec_passes = bool(spec) and bool(scored) and coverage >= threshold
    w_spec = task.quality_weight if spec_passes else min(task.quality_weight, 0.5)
    for cand in candidates:
        spec_items = [(s, v) for s, v in cand.scores.items() if s in spec]
        agg_items = [(s, v) for s, v in cand.scores.items() if s in agg]
        spec_mean = _weighted_mean(spec_items) if spec_items else None
        agg_mean = _weighted_mean(agg_items, _AGG_BOARD_WEIGHTS if len(agg_items) > 1 else None) if agg_items else None
        if task.two_tier and agg:
            if spec_passes:
                if spec_mean is not None:
                    cand.quality = spec_mean
                    active_boards = tuple(sorted(s for s, _ in spec_items))
                elif agg_mean is not None:
                    cand.quality = agg_mean
                    active_boards = tuple(sorted(s for s, _ in agg_items))
                else:
                    cand.quality = 0.0
                    active_boards = ()
            else:
                if agg_mean is not None:
                    cand.quality = agg_mean
                    active_boards = tuple(sorted(s for s, _ in agg_items))
                else:
                    cand.quality = 0.0
                    active_boards = ()
        elif spec_mean is not None and agg_mean is not None:
            w_eff = w_spec if len(spec) <= 1 else w_spec * (len(spec_items) / (len(spec_items) + 1.0))
            cand.quality = w_eff * spec_mean + (1.0 - w_eff) * agg_mean
            active_boards = tuple(sorted(cand.scores))
        elif spec_mean is not None:
            if agg and len(spec_items) >= 2 and len(scored) >= _ANCHOR_MIN_MODELS:
                cand.quality = 0.85 * spec_mean + 0.15 * 50.0
            else:
                cand.quality = spec_mean
            active_boards = tuple(sorted(cand.scores))
        elif agg_mean is not None:
            cand.quality = agg_mean
            active_boards = tuple(sorted(cand.scores))
        else:
            cand.quality = 0.0
            active_boards = ()
        cand.evidence = active_boards
        # weak = fewer than two contributing active-tier boards (zero-board
        # candidates and two-tier fallback misses included).
        cand.weak_evidence = len(cand.evidence) < 2
        cis = [cand.score_cis[s] for s in cand.scores if s in cand.score_cis]
        cand.quality_ci = max(cis) if cis else None


def _tiered_price(pricing: dict[str, Any], expected_prompt_tokens: int) -> dict[str, Any]:
    """Apply OR ``pricing.overrides`` when the expected prompt exceeds ``min_prompt_tokens``."""
    if not expected_prompt_tokens:
        return pricing
    best: dict[str, Any] | None = None
    best_min = -1
    for ov in pricing.get("overrides") or []:
        if not isinstance(ov, dict):
            continue
        sub = ov.get("pricing") if isinstance(ov.get("pricing"), dict) else ov
        try:
            min_tokens = int(ov.get("min_prompt_tokens") or 0)
        except (TypeError, ValueError):
            continue
        if min_tokens > best_min and expected_prompt_tokens >= min_tokens:
            best, best_min = sub, min_tokens
    return best or pricing


def blended_cost_1m(cand: ModelCandidate, task: TaskProfile) -> float | None:
    """c = in_share*p_in + out_share*p_out + cache_share*p_cache_read (USD/1M).

    OR prices are USD/token -> x1e6. Unparseable price (unlisted / free /
    unknown) -> ``None``: unknown-cost candidates are excluded from the pareto
    frontier instead of silently ranking as free or infinitely expensive.
    """
    pricing = cand.raw.get("pricing")
    if not isinstance(pricing, dict):
        return None
    pricing = _tiered_price(pricing, task.expected_prompt_tokens)

    def _price(key: str) -> float | None:
        try:
            return float(pricing[key])
        except (KeyError, TypeError, ValueError):
            return None

    p_in = _price("prompt")
    p_out = _price("completion")
    p_cache = _price("input_cache_read")
    if p_in is None or p_out is None:
        return None
    if p_cache is None:
        p_cache = p_in
    in_share, out_share, cache_share = task.token_mix
    blended = (in_share * p_in + out_share * p_out + cache_share * p_cache) * 1e6
    # OR uses ``-1`` as a sentinel price on internal routes (e.g.
    # ``openrouter/auto``): a negative blended cost is a missing signal, not a
    # bargain — treat it as unknown so it cannot dominate the frontier.
    if blended < 0:
        return None
    return blended


def effective_cash_cost_1m(
    cand: ModelCandidate,
    provider_credits: Mapping[str, Mapping[str, Any]] | None = None,
) -> float | None:
    """Out-of-pocket cash cost (USD/1M tokens) discounted by active provider credits.

    When ``provider_credits`` has an entry for ``cand.provider`` whose
    ``credit_usd`` strictly exceeds ``min_reserve_usd`` (default ``0.0``),
    the cash cost is scaled by ``cash_multiplier`` / ``discount_factor``
    (default ``0.01``, i.e. 99% credit discount). Keeping a small positive
    multiplier preserves relative price ordering among models inside the same
    credited provider while letting credited routes outrank cash-burning
    providers. When ``credit_usd <= min_reserve_usd``, the full list cost
    ``cand.cost_1m_blended`` is returned unchanged (auto-revert).
    """
    if cand.cost_1m_blended is None:
        return None
    if not provider_credits:
        return cand.cost_1m_blended
    entry = provider_credits.get(cand.provider)
    if not isinstance(entry, Mapping):
        return cand.cost_1m_blended
    try:
        credit_usd = float(entry.get("credit_usd", 0.0))
        min_reserve_usd = float(entry.get("min_reserve_usd", 0.0))
    except (TypeError, ValueError):
        return cand.cost_1m_blended
    if credit_usd <= min_reserve_usd:
        return cand.cost_1m_blended
    raw_mult = entry.get("cash_multiplier")
    if raw_mult is None:
        raw_mult = entry.get("discount_factor", DEFAULT_CREDIT_CASH_MULTIPLIER)
    try:
        multiplier = float(raw_mult)
    except (TypeError, ValueError):
        multiplier = DEFAULT_CREDIT_CASH_MULTIPLIER
    multiplier = min(max(multiplier, 0.0), 1.0)
    return cand.cost_1m_blended * multiplier


_TASK_COST_MIN_MODELS = 5
_TASK_COST_CLAMP_LOW = 0.15
_TASK_COST_CLAMP_HIGH = 5.0
_REASONING_PRIOR_MULTIPLIER = 1.25


def _has_reasoning_pricing_prior(cand: ModelCandidate) -> bool:
    pricing = cand.raw.get("pricing")
    if not isinstance(pricing, Mapping):
        return False
    raw = pricing.get("internal_reasoning")
    if raw is None:
        return False
    try:
        return float(raw) > 0.0
    except (TypeError, ValueError):
        return False


def compute_task_costs(candidates: list[ModelCandidate], task: TaskProfile) -> None:
    """Compute ``task_cost_multiplier``, ``task_cost_1m``, and ``effective_task_cost_1m`` IN-PLACE.

    Models differ by >10x in real spend per completed task due to reasoning/thinking
    token burn and output verbosity (measured in Vals.ai ``Cost / Test`` and
    ``Tokens / Test``).

    - Non-LM profiles (``embedding``, ``rerank``, ``decision`` with empty
      ``aggregate_sources``) keep ``task_cost_multiplier = 1.0``.
    - LM profiles evaluate each board with ``>= 5`` measured models (computed
      across the full pre-constraint board pool to prevent subset distortion):
      1. **Preferred**: implied spend-weighted volume ``cost_per_test_usd / cost_1m_blended``
         when ``>= 5`` models on the board have both positive USD benchmark cost
         and positive API blended rate (captures weighted output/reasoning spend).
      2. **Fallback**: raw ``tokens_per_test`` normalized against the full-board
         median ``board_median_tokens_per_test`` (or joined pool median if absent).
    - Per-board ratios combine via weighted geometric mean (``2.0x`` for
      specialized boards, ``1.0x`` for general boards), clamped to ``[0.15, 5.0]``.
    - Unmeasured LM models with explicit OpenRouter ``pricing.internal_reasoning``
      receive a conservative ``1.25x`` prior (``task_cost_source="prior:reasoning"``).
    - Exposes BOTH ``task_cost_1m`` (pre-credit = ``cost_1m_blended * multiplier``)
      AND ``effective_task_cost_1m`` (post-credit = ``effective_cash_cost_1m * multiplier``);
      unpriced models (``cost_1m_blended is None``) stay ``None`` on both fields.
    """
    is_lm = bool(task.aggregate_sources)
    spec_set = set(task.specialized_sources)

    cost_vols: dict[str, dict[int, float]] = {}
    tok_vols: dict[str, dict[int, float]] = {}
    full_board_tok_medians: dict[str, float] = {}
    if is_lm:
        for cand in candidates:
            for board, tel in cand.board_telemetry.items():
                cost_test = tel.get("cost_per_test_usd")
                if (
                    cost_test is not None
                    and cost_test > 0
                    and cand.cost_1m_blended is not None
                    and cand.cost_1m_blended > 0
                ):
                    cost_vols.setdefault(board, {})[id(cand)] = cost_test / cand.cost_1m_blended
                tok = tel.get("tokens_per_test")
                if tok is not None and tok > 0:
                    tok_vols.setdefault(board, {})[id(cand)] = tok
                bmed = tel.get("board_median_tokens_per_test")
                if bmed is not None and bmed > 0:
                    full_board_tok_medians[board] = bmed

    # Per-board canonical volume + median (never mixing units within a board).
    board_vols: dict[str, dict[int, float]] = {}
    board_medians: dict[str, float] = {}
    all_boards = set(cost_vols) | set(tok_vols)
    for board in all_boards:
        c_map = cost_vols.get(board) or {}
        if len(c_map) >= _TASK_COST_MIN_MODELS:
            board_vols[board] = c_map
            board_medians[board] = statistics.median(c_map.values())
            continue
        t_map = tok_vols.get(board) or {}
        if board in full_board_tok_medians and t_map:
            board_vols[board] = t_map
            board_medians[board] = full_board_tok_medians[board]
        elif len(t_map) >= _TASK_COST_MIN_MODELS:
            board_vols[board] = t_map
            board_medians[board] = statistics.median(t_map.values())

    for cand in candidates:
        list_cost = cand.cost_1m_blended
        base_cash = cand.effective_cash_cost_1m if cand.effective_cash_cost_1m is not None else list_cost
        if not is_lm:
            cand.task_cost_multiplier = 1.0
            cand.task_cost_source = None
            cand.task_cost_1m = list_cost
            cand.effective_task_cost_1m = base_cash
            continue

        log_sum = 0.0
        w_sum = 0.0
        used_boards: list[str] = []
        for board, med in board_medians.items():
            vol = board_vols[board].get(id(cand))
            use_med = med
            if vol is None and board in tok_vols and id(cand) in tok_vols[board]:
                # Zero-cost promo route (e.g. $0 Neon promo sibling): cannot divide by
                # cost_1m_blended == 0, so fall back cleanly to its measured token ratio.
                tok_med = full_board_tok_medians.get(board)
                if tok_med is None and len(tok_vols[board]) >= _TASK_COST_MIN_MODELS:
                    tok_med = statistics.median(tok_vols[board].values())
                if tok_med and tok_med > 0:
                    vol = tok_vols[board][id(cand)]
                    use_med = tok_med
            if vol is None or use_med <= 0:
                continue
            ratio = max(vol / use_med, 0.05)
            w = 2.0 if board in spec_set else 1.0
            log_sum += w * math.log(ratio)
            w_sum += w
            used_boards.append(board)

        if w_sum > 0:
            mult = min(max(math.exp(log_sum / w_sum), _TASK_COST_CLAMP_LOW), _TASK_COST_CLAMP_HIGH)
            cand.task_cost_multiplier = round(mult, 4)
            cand.task_cost_source = "measured:" + ",".join(sorted(used_boards))
        elif _has_reasoning_pricing_prior(cand):
            cand.task_cost_multiplier = _REASONING_PRIOR_MULTIPLIER
            cand.task_cost_source = "prior:reasoning"
        else:
            cand.task_cost_multiplier = 1.0
            cand.task_cost_source = None

        cand.task_cost_1m = None if list_cost is None else list_cost * cand.task_cost_multiplier
        cand.effective_task_cost_1m = None if base_cash is None else base_cash * cand.task_cost_multiplier


def passes_constraints(cand: ModelCandidate, constraints: Constraints) -> bool:
    """Hard prefilter before pareto. ZDR fail-closed (unknown = drop); uptime
    only filters when data exists (before ``enrich_uptime`` nothing drops)."""
    if cand.context < constraints.min_context:
        return False
    if constraints.required_input_modality and constraints.required_input_modality not in cand.modalities:
        return False
    params = set(cand.supported_parameters)
    if constraints.require_tools and "tools" not in params:
        return False
    if constraints.require_structured_outputs and "structured_outputs" not in params:
        return False
    if constraints.require_zdr and cand.zdr_available is not True:
        return False
    if constraints.min_any_raw_score and not any(
        cand.raw_scores.get(board, -math.inf) >= minimum for board, minimum in constraints.min_any_raw_score
    ):
        return False
    if any(
        board in cand.raw_scores and cand.raw_scores[board] < minimum
        for board, minimum in constraints.veto_raw_score_below
    ):
        return False
    if (
        constraints.min_uptime_1d is not None
        and cand.uptime_1d is not None
        and cand.uptime_1d < constraints.min_uptime_1d
    ):
        return False
    if constraints.max_cost_1m is None:
        return True
    cost = cand.effective_cash_cost_1m if cand.effective_cash_cost_1m is not None else cand.cost_1m_blended
    return cost is not None and cost <= constraints.max_cost_1m


def effective_cost(cand: ModelCandidate) -> float:
    """Sort/compare helper: prefers ``effective_task_cost_1m`` -> ``effective_cash_cost_1m`` ->
    ``cost_1m_blended``; ``None`` behaves as +inf."""
    if cand.effective_task_cost_1m is not None:
        return cand.effective_task_cost_1m
    cost = cand.effective_cash_cost_1m if cand.effective_cash_cost_1m is not None else cand.cost_1m_blended
    return cost if cost is not None else _COST_UNKNOWN
