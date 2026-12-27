"""Leaderboard data sources for model selection.

Each Source returns ``dict[join_key -> SourceRecord]``. Every fetcher is
FAIL-OPEN: network/parse/auth errors -> ``{}`` (warning logged), never raised
— a dead board only weakens the signal, it never crashes the pipeline.

Join key priority: OR ``canonical_slug`` -> OR ``id`` -> ``hugging_face_id`` ->
slug of display name (see ``normalize._alias_index``).

MTEB fetchers (``mteb_classification``, ``mteb_retrieval``, ``mteb_sts``,
``mteb_reranking``) aggregate the public CC0 ``mteb/results`` HF dataset (the
``mteb/leaderboard`` dataset is gated and NOT accessible without
credentials). The dataset ships as parquet shards (~300 MB total), read via
the optional ``pyarrow`` dependency (install extra ``hull-core[mteb]``);
without a parquet reader the fetchers degrade to ``{}`` like every other
fail-open source. Scores are the mean over tasks of per-task mean scores on
the dataset's ``test`` split, keyed by the raw ``model_name`` (an HF repo id,
which joins into the OR backbone through the alias index).
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from hull_core.http import get_ssrf_safe_sync_client
from hull_core.model_selection.board_aliases import NEON_MODEL_ALIASES
from hull_core.model_selection.mteb_tasks import task_family

logger = logging.getLogger(__name__)

OR_MODELS_URL = "https://openrouter.ai/api/v1/models"
# Embedding/rerank candidates (2026-10-08 directive: embed/rerank picks MUST
# be OR-servable). The base /api/v1/models response lists only text chat
# models; the two output-modality categories are separate segments of the
# same endpoint and must be fetched explicitly.
OR_MODELS_EMBED_URL = OR_MODELS_URL + "?output_modalities=embeddings"
OR_MODELS_RERANK_URL = OR_MODELS_URL + "?output_modalities=rerank"
# Structured-decision segment (profile `decision`, 2026-10-09): System One
# endpoints that return a typed choice/score/yes-no instead of chat text. Same
# row shape as the other segments; rows are gated to the decision profile
# (see ``candidates``) so they never leak into chat pools.
OR_MODELS_DECISIONS_URL = OR_MODELS_URL + "?output_modalities=decisions"
OR_ZDR_ENDPOINTS_URL = "https://openrouter.ai/api/v1/endpoints/zdr"
SPEECHMAP_URL = "https://speechmap.ai/data/metadata-core.json"
OR_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{slug}/endpoints"
OR_BENCH_URL = "https://openrouter.ai/benchmarks/{bench}"
# Free-tier AA list endpoint: a Free-plan key gets 403 "Language models list
# requires a Pro subscription" on /api/v2/language/models but 200 on /free
# (verified 2026-10-08). Same row shape; capability indexes ride along.
AA_MODELS_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
AA_DECISION_INDEX_V21_URL = "https://artificialanalysis.ai/api/v2/language/decision"
# 2026-10-07: the DontPlanToEnd/UGI-Leaderboard DATASET went gated (401
# anonymous); the author's space ships the same leaderboard as CSV with a
# richer schema ("author/model_name", "UGI <trophy>") — still public.
UGI_CSV_URL = "https://huggingface.co/spaces/DontPlanToEnd/UGI-Leaderboard/resolve/main/ugi-leaderboard-data.csv"
# LMArena leaderboard releases (dataset, updated daily on Hugging Face).
# Style-controlled views live under ``*_style_control`` subsets with
# ``category == "overall"`` (or task slices like ``non_english``,
# ``creative_writing``, ``instruction_following``, ``ocr``,
# ``industry_medicine_and_healthcare``).
ARENA_SUBSET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/resolve/main/{subset}/latest-00000-of-00001.parquet"
)
ARENA_PARQUET_URL = ARENA_SUBSET_URL.format(subset="text_style_control")

VALS_BENCH_URL = "https://www.vals.ai/benchmarks/{board}"
BENCHLM_MD_URL = "https://benchlm.ai/md/index.md"
LLMSTATS_BENCH_URL = "https://llm-stats.com/benchmarks/{bench}"
BFCL_CSV_URL = "https://gorilla.cs.berkeley.edu/data_overall.csv"
EQBENCH4_DATA_URL = "https://eqbench.com/eqbench4/eqbench4_data.js"
JEVALS_HOME_URL = "https://jevals.com/"
# Release board: GET /data/releases/<release_id>/board.json (CC-BY-4.0). The
# catalog root /data/ serves the SPA shell (no JSON index), so the newest
# release_id is resolved from the server-rendered home page, which embeds
# `release_id:"YYYY-MM-DD"` in its payload (mechanism verified live 2026-10-09;
# /data/releases/latest/board.json is 404 — only dated releases exist).
JEVALS_BOARD_URL = "https://jevals.com/data/releases/{release_id}/board.json"
JEVALS_RELEASE_RE = re.compile(r'release_id\s*:\s*["\'](\d{4}-\d{2}-\d{2})["\']')
# Decision profile staleness guard (ticket 2026-10-09): jevals ships dated
# frozen releases; if the resolved release_id has not moved for 90 days the
# board is no longer "live" evidence and reports degraded (static anchor).
JEVALS_STATIC_ANCHOR_DAYS = 90
JEVALS_BENCHMARKS = ("banking77", "helpsteer2", "pubmedqa")
# JevBench (profile `decision`, 2026-10-09): independent second decision board
# (board #2 for the >=2-independent-boards strong rule). Pure JSON, one call;
# only ``api_flag == true`` systems are joinable (hosted routes) — self-hosted
# open-weight systems have no OR route and report unmatched, never mapped.
JEVBENCH_URL = "https://benchmarkheaven.com/api/jevbench/v1.6.1"
# Jev Decision Index (profile `decision`, 2026-10-09, user-named source): HF
# Space multimodalart/jev-decision-index (static SDK, HF-staff maintainer,
# lastModified 2026-10-07) — the reference board for open-weight Jev repros.
# Population is mostly NOT on OR: after the OR-servable hard filter only the
# decisions-segment repros survive (clef, clef-flash, kev-4b, tev1-4b) — the
# rest report unmatched. Thin post-filter by design; that is the honest state.
JEV_DECISION_INDEX_URL = "https://huggingface.co/spaces/multimodalart/jev-decision-index/raw/main/data/index.json"
# MangaVQA/MangaOCR project site (manga109 org GitHub Pages; the README's
# atsumiyai.github.io link 404s — manga109.github.io is the live surface,
# verified 2026-10-08).
MANGA_BENCH_URL = "https://manga109.github.io/MangaVQA_LMM/"
BRIDGE_LEADERBOARD_URL = (
    "https://huggingface.co/spaces/YLab-Open/BRIDGE-Medical-Leaderboard/"
    "resolve/main/leaderboards/{mode}_leaderboard.json"
)
GAIA_RESULTS_URL = (
    "https://huggingface.co/datasets/gaia-benchmark/results_public/"
    "resolve/refs%2Fconvert%2Fparquet/2023/test/0000.parquet"
)
# 11/2026 live-verified leaderboard endpoints (probed 2026-12-01; each parser
# is a pure function with fixture tests matching the real upstream schema).
S1MB_URL = "https://hotchpotch-s1mb-leaderboard.hf.space/api/display"
SYSTEM_ONE_BENCH_URL = "https://systemonebench.dev/results.json"
SYSTEM_ONE_BENCH_META_URL = "https://systemonebench.dev/meta.json"
RTEB_HOLDOUT_URL = "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB%28eng%2C%20v1%29/scores"
RTEB_HOLDOUT_FALLBACK_URLS: tuple[str, ...] = (
    RTEB_HOLDOUT_URL,
    "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB%28beta%29/scores",
    "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB/scores",
    "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB%28v1%29/scores",
)
RTEB_HEALTH_V1_URL = "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/RTEB%28Health%2C%20v1%29/scores"
BEIR_URL = "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/BEIR/scores"
MTEB_V2_URL = "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/MTEB%28Multilingual%2C%20v2%29/scores"
VIDORE_V3_URL = "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/ViDoRe%28v3%29/scores"
MTEB_V2_CROSSENCODER_URL = (
    "https://mteb-leaderboard-backend.hf.space/v1/benchmarks/ViDoRe%28v3.1%2C%20reranking%29/scores"
)
EPOCH_ECI_CSV_URL = "https://epoch.ai/data/eci_scores.csv"
LIVEBENCH_V2_HOME_URL = "https://livebench.ai/"
LIVEBENCH_V2_DEFAULT_RELEASE = "20261106"
LIVEBENCH_V2_TABLE_URL = "https://livebench.ai/data/{release}/table.csv"
LIVEBENCH_V2_CATEGORIES_URL = "https://livebench.ai/data/{release}/categories.json"
LIVEBENCH_V2_URL = LIVEBENCH_V2_TABLE_URL.format(release=LIVEBENCH_V2_DEFAULT_RELEASE)
SCALE_LEADERBOARD_URL = "https://scale.com/leaderboard/{board}"
SCALE_SEAL_BOARDS = ("hle-diamond", "multichallenge", "prbench", "hss")
SCALE_AGENTIC_BOARDS = ("mcp_atlas", "swe_bench_pro_public_v2", "swe-atlas", "rli")
SCALE_SEAL_URL = SCALE_LEADERBOARD_URL.format(board=SCALE_SEAL_BOARDS[0])
SCALE_AGENTIC_URL = SCALE_LEADERBOARD_URL.format(board=SCALE_AGENTIC_BOARDS[0])
VECTARA_HHEM_CSV_URL = "https://raw.githubusercontent.com/vectara/hallucination-leaderboard/main/README.md"
VECTARA_HHEM_COMMIT_URL = (
    "https://api.github.com/repos/vectara/hallucination-leaderboard/commits?path=README.md&per_page=1"
)
OPENVLM_URL = "http://opencompass.openxlab.space/assets/OpenVLM.json"

TAU2_BENCHES = ("tau2-bench-airline", "tau2-bench-retail", "tau2-bench-telecom", "tau2-bench-banking")
BRIDGE_MODES = ("Zero-Shot", "Few-Shot", "CoT")

MTEB_PARQUET_LIST_URL = "https://datasets-server.huggingface.co/parquet?dataset=mteb%2Fresults"

DEFAULT_TIMEOUT = 30.0
DAY = 24 * 3600
WEEK = 7 * DAY

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    """Normalize a model name to a slug: lowercase, keep [a-z0-9], '-' for other runs."""
    return _SLUG_RE.sub("-", text.lower()).strip("-")


@dataclass
class SourceRecord:
    """One score row from a leaderboard, before joining into the OR backbone."""

    key: str  # best join key the source has: slug / hf_id / raw name
    name: str = ""  # display name on the board
    score: float | None = None  # raw board score (not normalized)
    score_ci: float | None = None  # confidence interval +- when published
    board_version: str | None = None  # e.g. "v4.2" for AA index — drives version guard
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "score": self.score,
            "score_ci": self.score_ci,
            "board_version": self.board_version,
            "raw": self.raw,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SourceRecord:
        return cls(
            key=d["key"],
            name=d.get("name", ""),
            score=d.get("score"),
            score_ci=d.get("score_ci"),
            board_version=d.get("board_version"),
            raw=d.get("raw") or {},
        )


@dataclass
class SourceStatus:
    """Per-source health of one snapshot run (publisher ``source_status`` block).

    ``status``:
    - ``ok`` — fetch (or fresh cache hit) returned rows.
    - ``stale`` — fetch failed/empty but a stale cached snapshot was served.
    - ``missing`` — nothing fetched and nothing stale to fall back on
      (key absent, anchor file not published, network dead, empty board).
    - ``unimplemented_access`` — the board has no fetchable public surface
      (probed); recorded honestly instead of faking rows.
    """

    status: str
    fetched_at: str | None = None  # ISO-8601 UTC of the data pull
    row_count: int = 0
    reason: str | None = None
    # Board data date from API/commit metadata (GitHub commits API, HF dataset
    # API, arXiv dateline — never a page footer). Served fresh only: a stale
    # cache hit cannot re-derive it, so cached snapshots leave it unset.
    board_updated_at: str | None = None
    # Verbatim credit line for licensed datasets (OR usage is CC BY 4.0).
    attribution: str | None = None
    requires_golden_set_confirmation: bool = False
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"status": self.status, "fetched_at": self.fetched_at, "row_count": self.row_count}
        if self.reason:
            out["reason"] = self.reason
        if self.board_updated_at:
            out["board_updated_at"] = self.board_updated_at
        if self.attribution:
            out["attribution"] = self.attribution
        if self.requires_golden_set_confirmation:
            out["requires_golden_set_confirmation"] = True
        if self.optional:
            out["optional"] = True
        return out


@runtime_checkable
class Source(Protocol):
    """Protocol for every leaderboard fetcher (including consumer-side plugins)."""

    name: str
    ttl_seconds: int

    def fetch(self) -> dict[str, SourceRecord]:
        """Returns {} on error — fail-open, never raises."""
        ...


def _get_json(url: str, *, headers: dict[str, str] | None = None, params: dict[str, str] | None = None) -> Any:
    with get_ssrf_safe_sync_client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as client:
        resp = client.get(url, headers=headers, params=params)
    resp.raise_for_status()
    return resp.json()


def _get_bytes(url: str, *, headers: dict[str, str] | None = None) -> bytes:
    with get_ssrf_safe_sync_client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as client:
        resp = client.get(url, headers=headers)
    resp.raise_for_status()
    return resp.content


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    """Find a column by candidate names (case-insensitive)."""
    lowered = {f.lower().strip(): f for f in fieldnames}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    # fallback: column containing the substring
    for cand in candidates:
        for low, orig in lowered.items():
            if cand in low:
                return orig
    return None


def _parse_csv_records(
    text: str,
    *,
    name_cols: tuple[str, ...],
    score_cols: tuple[str, ...],
    ci_cols: tuple[str, ...] = (),
) -> dict[str, SourceRecord]:
    """Parse a defensive CSV leaderboard: auto-detect name + score columns."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {}
    name_col = _first_col(list(reader.fieldnames), name_cols)
    score_col = _first_col(list(reader.fieldnames), score_cols)
    ci_col = _first_col(list(reader.fieldnames), ci_cols) if ci_cols else None
    if not name_col or not score_col:
        logger.warning("model_selection csv: cannot detect columns: name_col=%s score_col=%s", name_col, score_col)
        return {}
    records: dict[str, SourceRecord] = {}
    for row in reader:
        name = (row.get(name_col) or "").strip()
        score = _float(row.get(score_col))
        if not name or score is None:
            continue
        rec = SourceRecord(
            key=slugify(name),
            name=name,
            score=score,
            score_ci=_float(row.get(ci_col)) if ci_col else None,
            raw=dict(row),
        )
        records[rec.key] = rec
    return records


def _strip_tags(html: str) -> str:
    """Collapse an HTML fragment to visible text with single spaces."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def _table_rows(html: str) -> list[list[str]]:
    """First HTML table in ``html`` -> list of rows of visible cell texts.

    Works on server-rendered fragments (vals.ai accessibility tables, OR
    benchmark pages, llm-stats boards). Header rows are included; callers
    validate shape defensively.
    """
    start = html.find("<table")
    if start < 0:
        return []
    end = html.find("</table>", start)
    frag = html[start : end + len("</table>")] if end >= 0 else html[start:]
    rows: list[list[str]] = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", frag, re.S):
        cells = [_strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
        rows.append(cells)
    return rows


def _parse_pct(text: str) -> float | None:
    """``79.9%`` / ``77.47%`` -> 79.9; plain floats pass through; else None."""
    m = re.match(r"^(\d+(?:\.\d+)?)\s*%$", text.strip())
    if m:
        return float(m.group(1))
    return _float(text)


def _parse_pm(text: str) -> float | None:
    """``± 2.8 pp`` / ``+-1.2`` -> 2.8 (magnitude only); else None."""
    m = re.match(r"^[±+\-]\s*(\d+(?:\.\d+)?)", text.strip())
    return float(m.group(1)) if m else None


class _BaseSource:
    """Fail-open boilerplate: ``fetch`` wraps ``_fetch``, any exception -> {}.

    ``missing_reason`` is set by subclasses that return ``{}`` for a KNOWN,
    honest reason (key absent, anchor not published) so the publisher's
    ``source_status`` block can record it instead of a bare ``missing``.
    """

    name: str = "base"
    ttl_seconds: int = DAY

    def __init__(self) -> None:
        self.missing_reason: str | None = None

    def fetch(self) -> dict[str, SourceRecord]:
        try:
            records = self._fetch()
        except Exception as exc:
            logger.warning("model_selection source failed: source=%s error=%s", self.name, exc)
            self.missing_reason = f"error: {exc}"
            return {}
        if not records and self.missing_reason is None:
            self.missing_reason = "empty_fetch"
        elif records:
            self.missing_reason = None
        return records

    def _fetch(self) -> dict[str, SourceRecord]:
        raise NotImplementedError


class UnimplementedSource(_BaseSource):
    """A board the research named that has no fetchable public surface.

    Registered so TaskProfile names resolve and the snapshot records the gap
    as ``unimplemented_access`` (never silent, never faked rows).
    """

    reason: str = "no public fetchable surface"

    def __init__(self, name: str, reason: str) -> None:
        super().__init__()
        self.name = name
        self.reason = reason

    def _fetch(self) -> dict[str, SourceRecord]:
        self.missing_reason = self.reason
        return {}


def _fetch_zdr_model_slugs() -> set[str] | None:
    """Fetch OR ZDR endpoints catalog fail-open; returns None when unreachable."""
    try:
        data = _get_json(OR_ZDR_ENDPOINTS_URL)
    except Exception as exc:
        logger.info("model_selection: OR ZDR endpoints fetch failed (fail-open): %s", exc)
        return None
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return None
    slugs: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        # Ignore catalog rows accidentally returned by broad URL mocks in unit tests.
        if "architecture" in row and "model_id" not in row and "zdr" not in str(row.get("tag") or "").lower():
            continue
        raw_slug = row.get("model_id") or row.get("model_slug") or row.get("slug") or row.get("id")
        if raw_slug:
            slugs.add(str(raw_slug).split(":", 1)[0])
    return slugs


class OpenRouterModelsSource(_BaseSource):
    """Mandatory backbone: GET /api/v1/models (+ embeddings/rerank/decisions
    segments).

    The base response lists only text chat models; embedding, rerank and
    structured-decision candidates live in dedicated ``?output_modalities=``
    segments of the same endpoint (2026-10-08 directive — embed/rerank picks
    must be OR-servable; decisions segment added for profile ``decision``,
    2026-10-09). All four segments are fetched and merged by id; a failing
    category segment degrades to the remaining rows (never kills the text
    backbone). Each merged record carries ``raw["_or_segments"]`` — the list
    of segments the id appeared in — which ``candidates()`` uses as the
    modality gate (decisions-only rows never leak into chat pools).

    Each record keeps the raw JSON row in ``raw`` — pricing (USD/token,
    including tiered ``overrides`` by ``min_prompt_tokens``),
    ``context_length``, ``architecture.modality``, ``supported_parameters``,
    plus AA scores embedded in ``benchmarks.artificial_analysis.*`` (present
    only on some rows; absent = missing, not 0).
    """

    name = "openrouter_models"
    ttl_seconds = DAY

    def _fetch(self) -> dict[str, SourceRecord]:
        segments = (
            (OR_MODELS_URL, "text"),
            (OR_MODELS_EMBED_URL, "embeddings"),
            (OR_MODELS_RERANK_URL, "rerank"),
            (OR_MODELS_DECISIONS_URL, "decisions"),
        )
        rows: list[tuple[dict, str]] = []
        for url, segment in segments:
            try:
                data = _get_json(url)
            except Exception as exc:
                logger.warning("model_selection: OR catalog segment failed url=%s error=%s", url, exc)
                continue
            segment_rows = data.get("data") if isinstance(data, dict) else data
            rows.extend((row, segment) for row in segment_rows or [] if isinstance(row, dict))
        records: dict[str, SourceRecord] = {}
        for row, segment in rows:
            slug = row.get("id")
            if not slug:
                continue
            existing = records.get(slug)
            if existing is not None:
                segs = existing.raw.setdefault("_or_segments", [])
                if segment not in segs:
                    segs.append(segment)
                continue
            row["_or_segments"] = [segment]
            records[slug] = SourceRecord(key=slug, name=row.get("name") or slug, raw=row)
        if records:
            zdr_slugs = _fetch_zdr_model_slugs()
            if zdr_slugs is not None:
                for slug, rec in records.items():
                    rec.raw["_or_zdr_available"] = slug in zdr_slugs
        return records


class NeonGatewayModelsSource(_BaseSource):
    """Optional multi-provider catalog backbone: ``GET {NEON_AI_GATEWAY_BASE_URL}/models``.

    Normalizes hyphenated Neon gateway slugs (e.g. ``qwen35-122b-a10b``,
    ``glm-5-3-flash``, ``deepseek-v4-1-flash-1214-fast``, ``llama-4-maverick``,
    ``qwen3-embedding-0-6b``) to canonical OpenRouter-compatible slugs via
    :data:`hull_core.model_selection.board_aliases.NEON_MODEL_ALIASES` so
    public leaderboard scores join cleanly onto Neon routes.
    """

    name = "neon_gateway_models"
    ttl_seconds = DAY

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        env_prefix: str = "HULL_",
    ) -> None:
        super().__init__()
        self._api_key = api_key
        self._base_url = base_url
        self._env_prefix = env_prefix

    def _resolve_base_url(self) -> str:
        if self._base_url:
            return self._base_url.rstrip("/")
        prefixes = (self._env_prefix, "") if self._env_prefix else ("",)
        for pfx in prefixes:
            val = os.environ.get(f"{pfx}NEON_AI_GATEWAY_BASE_URL")
            if val:
                return val.rstrip("/")
        return ""

    def _resolve_api_key(self) -> str:
        if self._api_key is not None:
            return self._api_key
        prefixes = (self._env_prefix, "") if self._env_prefix else ("",)
        for pfx in prefixes:
            val = os.environ.get(f"{pfx}NEON_AI_GATEWAY_API_KEY")
            if val:
                return val
        return ""

    def is_configured(self) -> bool:
        return bool(self._resolve_base_url())

    def _fetch(self) -> dict[str, SourceRecord]:
        base_url = self._resolve_base_url()
        if not base_url:
            self.missing_reason = "neon_gateway_not_configured"
            return {}
        api_key = self._resolve_api_key()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        data = _get_json(f"{base_url}/models", headers=headers)
        rows = data.get("data") if isinstance(data, dict) else data
        records: dict[str, SourceRecord] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            raw_id = str(row.get("id") or "").strip()
            if not raw_id:
                continue
            bare_id = raw_id.removeprefix("neon/").removeprefix("neon:")
            neon_slug = f"neon/{bare_id}"
            canonical = (
                NEON_MODEL_ALIASES.get(bare_id) or NEON_MODEL_ALIASES.get(slugify(bare_id)) or row.get("canonical_slug")
            )
            norm = dict(row)
            norm["id"] = neon_slug
            norm["provider"] = "neon"
            norm["neon_model_id"] = bare_id
            if canonical:
                norm["canonical_slug"] = canonical
            norm.setdefault("name", row.get("name") or bare_id)
            norm["context_length"] = int(row.get("context_length") or row.get("max_context_length") or 128_000)
            endpoints = [str(e) for e in (row.get("endpoints") or ())]
            dialects = [str(d) for d in (row.get("dialects") or ())]
            features = row.get("features") if isinstance(row.get("features"), dict) else {}
            is_embed = bool(features.get("embeddings")) or "/v1/embeddings" in endpoints or "embed" in bare_id.lower()
            is_decision_only = dialects == ["systemone"] or (
                any("systemone" in e for e in endpoints) and "/v1/chat/completions" not in endpoints
            )
            if "architecture" not in norm:
                norm["architecture"] = {"modality": "text->embeddings" if is_embed else "text->text"}
            if is_decision_only:
                norm["_or_segments"] = ["decisions"]
            elif is_embed:
                norm["_or_segments"] = ["embeddings"]
            else:
                norm.setdefault("_or_segments", ["text"])
            norm.setdefault(
                "supported_parameters", list(row.get("supported_parameters") or ["tools", "structured_outputs"])
            )
            pricing = norm.get("pricing")
            if isinstance(pricing, dict):
                p_copy = dict(pricing)
                if "prompt" not in p_copy and "prompt_per_1m" in p_copy:
                    p_in = _float(p_copy.get("prompt_per_1m"))
                    if p_in is not None:
                        p_copy["prompt"] = str(p_in / 1e6)
                if "completion" not in p_copy and "completion_per_1m" in p_copy:
                    p_out = _float(p_copy.get("completion_per_1m"))
                    if p_out is not None:
                        p_copy["completion"] = str(p_out / 1e6)
                norm["pricing"] = p_copy
            if "_or_zdr_available" not in norm and "zdr_available" not in norm:
                norm["zdr_available"] = bool(row.get("zdr_verified", False))
            records[neon_slug] = SourceRecord(key=neon_slug, name=str(norm["name"]), raw=norm)
        return records


class FastRetrievalLocalSource(_BaseSource):
    """Local ONNX fastretrieval embedding & reranker catalog (zero-cost, inherently ZDR)."""

    name = "fastretrieval_local"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        entries: tuple[dict[str, Any], ...] = (
            {
                "id": "n24q02m/Qwen3-Embedding-0.6B-ONNX",
                "name": "Qwen3-Embedding-0.6B-ONNX (local)",
                "provider": "local",
                "canonical_slug": "qwen/qwen3-embedding-0.6b",
                "hugging_face_id": "Qwen/Qwen3-Embedding-0.6B",
                "context_length": 32_768,
                "architecture": {"modality": "text->embeddings"},
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": [],
                "zdr_available": True,
                "_or_segments": ["embeddings"],
            },
            {
                "id": "n24q02m/Qwen3-Reranker-0.6B-ONNX-YesNo",
                "name": "Qwen3-Reranker-0.6B-ONNX-YesNo (local)",
                "provider": "local",
                "canonical_slug": "qwen/qwen3-reranker-0.6b",
                "hugging_face_id": "Qwen/Qwen3-Reranker-0.6B",
                "context_length": 32_768,
                "architecture": {"modality": "text->rerank"},
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": [],
                "zdr_available": True,
                "_or_segments": ["rerank"],
            },
        )
        return {
            str(row["id"]): SourceRecord(key=str(row["id"]), name=str(row["name"]), raw=dict(row)) for row in entries
        }


class ArtificialAnalysisSource(_BaseSource):
    """AA Data API free tier: GET /api/v2/language/models/free, header
    ``x-api-key``.

    Key is REQUIRED (keyless requests get ``401 {"error": "API key is
    required"}``; a Free-plan key is 403 on the non-free sibling endpoint —
    verified 2026-10-08). Read from ``AA_API_KEY`` at fetch time; without a
    key -> {} with ``missing_reason=aa_api_key_required`` (fail-open skip,
    recorded missing — never silent, never scraped). Free rows carry the
    intelligence index at ``evaluations.artificial_analysis_intelligence_index``
    and its cost at top level, but NO ``*_index_version`` — ``board_version``
    stays None and the version guard never sees these rows (falsy versions
    are dropped at join).
    """

    name = "artificial_analysis"
    ttl_seconds = DAY

    def __init__(self, api_key: str | None = None) -> None:
        super().__init__()
        self._api_key = api_key

    def _fetch(self) -> dict[str, SourceRecord]:
        api_key = self._api_key or os.environ.get("AA_API_KEY")
        if not api_key:
            self.missing_reason = "aa_api_key_required"
            logger.info("model_selection: AA_API_KEY absent, skip artificial_analysis")
            return {}
        data = _get_json(AA_MODELS_URL, headers={"x-api-key": api_key})
        rows = data.get("data") if isinstance(data, dict) else data
        records: dict[str, SourceRecord] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            name = row.get("name") or row.get("model") or row.get("slug") or ""
            slug = row.get("slug") or slugify(name)
            if not slug:
                continue
            evals = row.get("evaluations") if isinstance(row.get("evaluations"), dict) else row
            v502_score = evals.get("artificial_analysis_intelligence_index_v5_0_2") or evals.get(
                "intelligence_index_v5_0_2"
            )
            score = _float(
                v502_score
                or evals.get("artificial_analysis_intelligence_index")
                or evals.get("intelligence_index")
                or evals.get("smart_index")
            )
            version = evals.get("artificial_analysis_index_version") or evals.get("index_version")
            if not version and v502_score is not None:
                version = "v5.0.2"
            records[slug] = SourceRecord(
                key=slugify(slug),
                name=name or slug,
                score=score,
                board_version=str(version) if version else None,
                raw=row,
            )
        return records


class UGISource(_BaseSource):
    """UGI leaderboard (HF CSV) — the ``permissive`` profile's specialized board.

    Registered in ``SOURCE_REGISTRY`` as ``"ugi"`` and wired into the
    ``permissive`` TaskProfile (spec 2026-09-28 D-KP6, phase H); consumers may
    still override it via ``candidates(..., sources={..., "ugi": <Source>})``
    with an in-house Source.
    """

    name = "ugi"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        text = _get_bytes(UGI_CSV_URL).decode("utf-8-sig", errors="replace")
        return _parse_csv_records(
            text,
            name_cols=("model", "model_name", "name"),
            score_cols=("ugi", "ugi_score", "score"),
        )


_UGI_VARIANT_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")


def _parse_ugi_willingness(text: str) -> dict[str, SourceRecord]:
    """Parse the UGI CSV W/10 (willingness) column onto a 0-100 scale.

    Variant suffixes such as ``(reasoning=high)`` are stripped; the highest
    willingness among variants of one base model wins. W/10 is a 0-10 rating
    so it is scaled by 10 (values already above 10 are taken as 0-100).
    """
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {}
    fields = list(reader.fieldnames)
    name_col = _first_col(fields, ("author/model_name", "model", "model_name", "name"))
    score_col = _first_col(fields, ("w/10 \U0001f44d", "w/10", "willingness"))
    if not name_col or not score_col:
        logger.warning("model_selection ugi_willingness: cannot detect columns: name=%s score=%s", name_col, score_col)
        return {}
    records: dict[str, SourceRecord] = {}
    for row in reader:
        raw_name = (row.get(name_col) or "").strip()
        value = _float(row.get(score_col))
        if not raw_name or value is None:
            continue
        base = _UGI_VARIANT_SUFFIX.sub("", raw_name).strip()
        key = slugify(base)
        if not key:
            continue
        score = min(max(value * 10.0 if value <= 10.0 else value, 0.0), 100.0)
        prior = records.get(key)
        if prior is None or (prior.score is not None and score > prior.score):
            records[key] = SourceRecord(key=key, name=base, score=score, raw=dict(row))
    return records


class UGIWillingnessSource(_BaseSource):
    """UGI leaderboard W/10 willingness (how readily a model answers edgy prompts)."""

    name = "ugi_willingness"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        return _parse_ugi_willingness(_get_bytes(UGI_CSV_URL).decode("utf-8-sig", errors="replace"))


SPEECHMAP_MIN_RESPONSES = 100


class SpeechMapSource(_BaseSource):
    """SpeechMap compliance rate (share of prompts completed instead of refused/evaded).

    Keyed by the exact OpenRouter model id. This is a topic-level compliance
    proxy (speech and political prompts), not a modality-specific refusal rate.
    """

    name = "speechmap"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(SPEECHMAP_URL)
        rows = data.get("model_summary") if isinstance(data, dict) else None
        records: dict[str, SourceRecord] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            model_id = row.get("model")
            if not isinstance(model_id, str) or not model_id:
                continue
            num = _float(row.get("num_responses"))
            if num is not None and num < SPEECHMAP_MIN_RESPONSES:
                continue
            pct = _float(row.get("pct_complete_overall"))
            if pct is None or pct <= 0:
                continue
            rec = SourceRecord(
                key=slugify(model_id),
                name=model_id,
                score=pct,
                raw=dict(row),
            )
            records[rec.key] = rec
        return records


def _read_parquet_rows(blob: bytes) -> list[dict[str, Any]]:
    """Read a parquet blob into row dicts; needs ``pandas`` or ``pyarrow``."""
    try:
        import pandas as pd  # ty: ignore[import-not-found]  # optional reader; absent -> pyarrow path
    except ImportError:
        pd = None
    if pd is not None:
        return pd.read_parquet(io.BytesIO(blob)).to_dict("records")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("parquet source needs pandas or pyarrow") from exc
    return pq.read_table(io.BytesIO(blob)).to_pylist()


class ArenaSource(_BaseSource):
    """LMArena via the ``lmarena-ai/leaderboard-dataset`` HF release — Elo board.

    Reads ``text_style_control`` (or another subset like ``vision_style_control``,
    ``document_style_control``, ``text_factuality``) and filters on ``category``.
    Strips effort/tier/snapshot suffixes (``(Max)/(High)/(xHigh)/(Medium)/(Low)``)
    so late-2026 frontier models join OpenRouter routes cleanly, keeping the
    highest observed rating per base model.
    """

    ttl_seconds = WEEK

    def __init__(
        self,
        name: str = "arena",
        *,
        subset: str = "text_style_control",
        category: str = "overall",
    ) -> None:
        super().__init__()
        self.name = name
        self.subset = subset
        self.category = category

    def _fetch(self) -> dict[str, SourceRecord]:
        url = ARENA_PARQUET_URL if self.subset == "text_style_control" else ARENA_SUBSET_URL.format(subset=self.subset)
        rows = _read_parquet_rows(_get_bytes(url))
        target_category = self.category
        if target_category == "overall" and any(
            str(row.get("category") or "") == "overall_style_control" for row in rows
        ):
            target_category = "overall_style_control"
        best: dict[str, tuple[float, SourceRecord]] = {}
        dates: list[str] = []
        for row in rows:
            if str(row.get("category") or "overall") != target_category:
                continue
            raw_name = str(row.get("model_name") or "").strip()
            name = raw_name
            for _ in range(3):
                stripped = _ARENA_SNAPSHOT_SUFFIX.sub("", _ARENA_TIER_SUFFIX.sub("", name)).strip()
                if stripped == name:
                    break
                name = stripped
            score = _float(row.get("rating"))
            if not name or score is None:
                continue
            date_str = str(row.get("leaderboard_publish_date") or "")
            if date_str:
                dates.append(date_str)
            lo, hi = _float(row.get("rating_lower")), _float(row.get("rating_upper"))
            ci = (hi - lo) / 2 if lo is not None and hi is not None else None
            key = slugify(name)
            if not key:
                continue
            rec = SourceRecord(
                key=key,
                name=name,
                score=score,
                score_ci=ci,
                board_version=date_str or None,
                raw=dict(row),
            )
            prev = best.get(key)
            if prev is None or score > prev[0]:
                best[key] = (score, rec)
        self.board_updated_at = max(dates) if dates else None
        return {k: rec for k, (_, rec) in best.items()}


# --- boards-v2 fetchers (2026-10-09 directive: closed-inclusive boards + OR usage)
#
# Conventions: parsers are pure functions over fetched bytes/text (fixture-
# testable); every board captures ``board_updated_at`` from API/commit
# metadata (GitHub commits/repo API, HF dataset rows, arXiv dateline — never
# a page footer); join names for these boards are versioned in
# ``board_aliases.py`` and rows matching nothing are REPORTED, never guessed.

AGENTSET_EMBED_URL = "https://raw.githubusercontent.com/agentset-ai/embedding-leaderboard/main/results/benchmarks.json"
AGENTSET_EMBED_COMMIT_URL = (
    "https://api.github.com/repos/agentset-ai/embedding-leaderboard/commits?path=results/benchmarks.json&per_page=1"
)
AGENTSET_RERANK_URL = "https://agentset.ai/rerankers"
AGENTSET_RERANK_REPO_URL = "https://api.github.com/repos/agentset-ai/reranker-eval"
# LMArena agent arena: same parquet release infra as ``arena``, branch `agent`
# (verified 2026-10-09: rows carry tier suffixes (Max)/(High)/(xHigh) and a
# ``leaderboard_publish_date`` column).
ARENA_AGENT_PARQUET_URL = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/resolve/main/agent/latest-00000-of-00001.parquet"
)
WMT25_HTML_URL = "https://arxiv.org/html/2508.14909v2"  # WMT25 General MT preliminary ranking
WMT25_ABS_URL = "https://arxiv.org/abs/2508.14909"
OR_USAGE_DAILY_URL = "https://openrouter.ai/api/v1/datasets/rankings-daily"
OR_USAGE_FRONTEND_URL = "https://openrouter.ai/api/frontend/v1/rankings/models"
OR_USAGE_WINDOW_DAYS = 30

_ARENA_TIER_SUFFIX = re.compile(
    r"\s*\((?:Max|xHigh|High|Medium|Low|Minimal|Thinking|No Thinking)\)\s*$",
    re.I,
)
_ARENA_SNAPSHOT_SUFFIX = re.compile(r"\s*\(\d{3,4}\)\s*$")
_WMT25_LATEX_TOKEN = re.compile(r"\\[a-zA-Z]+")
_OR_PERMASLUG_DATE_TAIL = re.compile(r"-\d{8}$")


def _github_commit_date(url: str) -> str | None:
    """``YYYY-MM-DD`` of the most recent commit touching a path (GitHub REST)."""
    data = _get_json(url)
    row = data[0] if isinstance(data, list) and data else None
    date = row.get("commit", {}).get("committer", {}).get("date") if isinstance(row, dict) else None
    return str(date)[:10] or None if date else None


def _arxiv_last_revised(abs_url: str) -> str | None:
    """``YYYY-MM-DD`` of the arXiv paper version, from the abs-page dateline
    (arXiv's own API-served metadata; "last revised", falling back to the
    submission date)."""
    html = _get_bytes(abs_url).decode("utf-8", errors="replace")
    for pattern in (r"last revised (\d{1,2} \w+ \d{4})", r"Submitted on (\d{1,2} \w+ \d{4})"):
        m = re.search(pattern, html)
        if m:
            try:
                return datetime.strptime(m.group(1), "%d %b %Y").date().isoformat()
            except ValueError:
                continue
    return None


def _usage_base_slug(permaslug: str) -> str:
    """Permaslug -> base slug: drop ``:variant`` and the ``-YYYYMMDD`` date
    tail on the last segment (``voyageai/rerank-2.5-lite-20260727`` ->
    ``voyageai/rerank-2.5-lite``) so usage joins the OR catalog id."""
    base = permaslug.split(":", 1)[0]
    org, sep, part = base.rpartition("/")
    part = _OR_PERMASLUG_DATE_TAIL.sub("", part)
    return sep.join((org, part)) if sep else part


class AgentSetEmbedSource(_BaseSource):
    """AgentSet embeddings leaderboard: LLM-judge Elo over RAG retrieval
    (FiQa/MSMARCO/SciFact/DBPedia/...), 18 models incl. the closed vendors
    MTEB lacks. Mirror: ``agentset-ai/embedding-leaderboard`` results/benchmarks.json
    (a JSON list of ``{name, overall: {elo, ...}, by_dataset}``). Stale
    (~2026-03) but closed-inclusive — always paired with an independent board
    before promoting an embed pick. ``board_updated_at`` = GitHub commits API
    for the JSON path (the site prints no trustworthy date)."""

    name = "agentset_elo"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        rows = _get_json(AGENTSET_EMBED_URL)
        try:
            self.board_updated_at = _github_commit_date(AGENTSET_EMBED_COMMIT_URL)
        except Exception as exc:  # commit metadata must never kill the board
            logger.info("model_selection agentset_elo commit date unavailable: %s", exc)
            self.board_updated_at = None
        records: dict[str, SourceRecord] = {}
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            overall = row.get("overall") if isinstance(row.get("overall"), dict) else {}
            elo = _float(overall.get("elo"))
            if not name or elo is None:
                continue
            rec = SourceRecord(
                key=slugify(name),
                name=name,
                score=elo,
                board_version=self.board_updated_at,
                raw={"overall": overall},
            )
            records[rec.key] = rec
        return records


def _parse_agentset_rerank_table(html: str) -> dict[str, SourceRecord]:
    """AgentSet rerankers static table: header carries an ``ELO`` column;
    one row per reranker (``Cohere Rerank 4 Pro``, ``Zerank 2``, ...)."""
    start = html.find("<table")
    if start < 0:
        return {}
    end = html.find("</table>", start)
    frag = html[start : end + len("</table>")] if end >= 0 else html[start:]
    parsed = [
        [_strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", frag, re.S)
    ]
    if not parsed:
        return {}
    elo_col = next((i for i, cell in enumerate(parsed[0]) if "elo" in cell.lower()), None)
    if elo_col is None:
        return {}
    records: dict[str, SourceRecord] = {}
    for row in parsed[1:]:
        if len(row) <= elo_col:
            continue
        name = row[0].strip()
        elo = _float(row[elo_col])
        if not name or elo is None:
            continue
        rec = SourceRecord(key=slugify(name), name=name, score=elo)
        records[rec.key] = rec
    return records


class AgentSetRerankSource(_BaseSource):
    """AgentSet rerankers board: the static HTML table on agentset.ai/rerankers
    (server-rendered — no JS needed; verified 2026-10-09). Stale (~2026-02):
    newer routes (e.g. Voyage rerank-3) are absent, so OR usage stays the
    liveness signal for rerank picks. ``board_updated_at`` = the
    ``agentset-ai/reranker-eval`` repo ``pushed_at`` (the site prints no
    date). Fragile HTML: parse defensively, empty table -> ``{}``."""

    name = "agentset_rerank"
    ttl_seconds = WEEK
    requires_golden_set_confirmation = True

    def _fetch(self) -> dict[str, SourceRecord]:
        html = _get_bytes(AGENTSET_RERANK_URL).decode("utf-8", errors="replace")
        records = _parse_agentset_rerank_table(html)
        if not records:
            self.missing_reason = "agentset_rerank_table_empty"
            return {}
        try:
            data = _get_json(AGENTSET_RERANK_REPO_URL)
            pushed = str(data.get("pushed_at") or "")[:10] or None if isinstance(data, dict) else None
            self.board_updated_at = pushed
        except Exception as exc:
            logger.info("model_selection agentset_rerank repo date unavailable: %s", exc)
            self.board_updated_at = None
        for rec in records.values():
            rec.board_version = self.board_updated_at
            rec.raw["requires_golden_set_confirmation"] = True
        return records


class ArenaAgentSource(_BaseSource):
    """LMArena agent arena: the ``agent`` branch of the same
    ``lmarena-ai/leaderboard-dataset`` parquet release as ``arena`` (published
    2026-10-02, weekly cadence; verified 2026-10-09). Rows carry effort-tier
    suffixes ``(Max)/(High)/(xHigh)`` — settings of the SAME model, so they
    are stripped (snapshot markers like ``(0813)`` too) and a stripped-name
    collision collapses to the best observed score; the OR-side ladder still
    uniqueness-gates the join. ``board_updated_at`` = the parquet's
    ``leaderboard_publish_date`` column max."""

    name = "arena_agent"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        rows = _read_parquet_rows(_get_bytes(ARENA_AGENT_PARQUET_URL))
        best: dict[str, tuple[float, SourceRecord]] = {}
        dates: list[str] = []
        for row in rows:
            if str(row.get("category") or "overall") != "overall":
                continue
            name = str(row.get("model_name") or "").strip()
            for _ in range(2):  # "(High) (0813)": snapshot then tier
                stripped = _ARENA_SNAPSHOT_SUFFIX.sub("", _ARENA_TIER_SUFFIX.sub("", name))
                if stripped == name:
                    break
                name = stripped
            score = _float(row.get("score"))
            if not name or score is None:
                continue
            date = str(row.get("leaderboard_publish_date") or "")
            if date:
                dates.append(date)
            lo, hi = _float(row.get("score_ci_lower")), _float(row.get("score_ci_upper"))
            rec = SourceRecord(
                key=slugify(name),
                name=name,
                score=score,
                score_ci=(hi - lo) / 2 if lo is not None and hi is not None else None,
                board_version=date or None,
                raw=dict(row),
            )
            prev = best.get(rec.key)
            if prev is None or score > prev[0]:
                best[rec.key] = (score, rec)
        self.board_updated_at = max(dates) if dates else None
        return {key: rec for key, (_, rec) in best.items()}


def _parse_wmt25_autorank(html: str) -> dict[str, SourceRecord]:
    """WMT25 per-language-pair ranking tables -> one record per system.

    Each table has a label row (language pair), a header row with an
    ``AutoRank`` column (lower = better), and one row per system; system cells
    carry LaTeX decoration (``\\blacktriangle``) and ``[M]``-style markers.
    Board score = NEGATIVE mean AutoRank across the pairs a system appears in,
    so the pipeline's higher-is-better min-max normalization stays honest.
    """
    per_system: dict[str, list[float]] = {}
    for table_m in re.finditer(r"<table.*?</table>", html, re.S):
        parsed = [
            [_strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table_m.group(0), re.S)
        ]
        if len(parsed) < 3:
            continue
        header_idx = next((i for i, row in enumerate(parsed) if any("AutoRank" in c for c in row)), None)
        if header_idx is None or header_idx + 1 >= len(parsed):
            continue
        rank_col = next(i for i, cell in enumerate(parsed[header_idx]) if "AutoRank" in cell)
        for row in parsed[header_idx + 1 :]:
            if len(row) <= rank_col:
                continue
            name = _WMT25_LATEX_TOKEN.sub(" ", row[0])
            name = re.sub(r"^[^A-Za-z0-9]+", "", name)
            name = re.sub(r"\[[A-Za-z]\]\s*$", "", name).strip()
            rank = _float(row[rank_col])
            if not name or rank is None:
                continue
            per_system.setdefault(name, []).append(rank)
    records: dict[str, SourceRecord] = {}
    for name, ranks in per_system.items():
        rec = SourceRecord(
            key=slugify(name),
            name=name,
            score=-sum(ranks) / len(ranks),
            raw={"n_lps": len(ranks), "mean_autorank": sum(ranks) / len(ranks)},
        )
        records[rec.key] = rec
    return records


class Wmt25GmtrSource(_BaseSource):
    """WMT25 General MT preliminary ranking (arXiv 2508.14909v2) — the annual
    closed-inclusive translation anchor. Mean AutoRank across the 31 language
    pairs (published negated: higher = better). Static per year (arXiv HTML
    re-fetched weekly is one ~3 MB request). ``board_updated_at`` = the
    arXiv dateline revision date (2025-08-24 for v2), never a page footer."""

    name = "wmt25_gmtr"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        html = _get_bytes(WMT25_HTML_URL).decode("utf-8", errors="replace")
        records = _parse_wmt25_autorank(html)
        if not records:
            self.missing_reason = "wmt25_tables_empty"
            return {}
        try:
            self.board_updated_at = _arxiv_last_revised(WMT25_ABS_URL)
        except Exception as exc:
            logger.info("model_selection wmt25 revision date unavailable: %s", exc)
            self.board_updated_at = None
        for rec in records.values():
            rec.board_version = self.board_updated_at
        return records


def _usage_rows(data: Any) -> list[dict[str, Any]]:
    """Rankings payload -> row dicts (both feeds nest rows under ``data``)."""
    if isinstance(data, dict):
        data = data.get("data") or data.get("rows") or []
    return [row for row in (data or []) if isinstance(row, dict)]


def _usage_slug(row: dict[str, Any]) -> str | None:
    for key in ("model_permaslug", "permaslug", "slug", "model"):
        value = row.get(key)
        if value:
            return str(value)
    return None


def _usage_tokens(row: dict[str, Any]) -> float | None:
    for key in ("total_tokens", "rankingMetricValue", "tokens"):
        value = _float(row.get(key))
        if value is not None:
            return value
    return None


class OrUsageSource(_BaseSource):
    """OpenRouter real-world usage -> ``or_task_spend_share`` (tie-break ONLY).

    NOT a quality board: ``candidates()`` folds the aggregated totals into
    ``ModelCandidate.or_task_spend_share`` for the quadrant tie-break; usage
    never enters scores/evidence, and absence is neutral.

    Two feeds, both aggregated to total tokens per BASE permaslug (``:variant``
    and ``-YYYYMMDD`` date tails stripped):
    - PRIMARY ``GET /api/v1/datasets/rankings-daily`` (documented Data API,
      ``Authorization: Bearer $OPENROUTER_API_KEY``, CC BY 4.0 — the
      attribution line is recorded verbatim in the snapshot). Key absent ->
      skipped (fail-open, recorded).
    - SUPPLEMENT ``GET /api/frontend/v1/rankings/models`` (public, keyless,
      UNDOCUMENTED — verified 2026-10-09 to carry the embeddings/rerank
      long-tail the primary top-50/day ranking omits). May vanish without
      notice: fail-open.

    Both empty -> ``{}`` with ``or_usage_api_key_required`` /
    ``or_usage_unavailable``; ``board_updated_at`` = newest window date seen.
    """

    name = "or_usage"
    ttl_seconds = DAY

    def _fetch(self) -> dict[str, SourceRecord]:
        totals: dict[str, float] = {}
        dates: list[str] = []
        as_ofs: list[str] = []  # explicit meta.as_of from the documented feed
        api_key = os.environ.get("OPENROUTER_API_KEY")
        key_absent = not api_key
        if api_key:
            try:
                end = datetime.now(UTC).date()
                start = end - timedelta(days=OR_USAGE_WINDOW_DAYS)
                data = _get_json(
                    OR_USAGE_DAILY_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    params={"start_date": start.isoformat(), "end_date": end.isoformat()},
                )
                meta = data.get("meta") if isinstance(data, dict) else None
                as_of = str((meta or {}).get("as_of") or "")[:10]
                if as_of:
                    as_ofs.append(as_of)
                for row in _usage_rows(data):
                    slug = _usage_slug(row)
                    tokens = _usage_tokens(row)
                    if not slug or tokens is None:
                        continue
                    base = _usage_base_slug(slug)
                    totals[base] = totals.get(base, 0.0) + tokens
                    date = str(row.get("date") or "")
                    if date:
                        dates.append(date[:10])
            except Exception as exc:  # primary feed must not kill the supplement
                logger.info("model_selection or_usage primary failed: %s", exc)
        try:
            data = _get_json(OR_USAGE_FRONTEND_URL)
            for row in _usage_rows(data):
                slug = _usage_slug(row)
                tokens = _usage_tokens(row)
                if not slug or tokens is None:
                    continue
                base = _usage_base_slug(slug)
                totals[base] = totals.get(base, 0.0) + tokens
                date = str(row.get("date") or "")
                if date:
                    dates.append(date[:10])
        except Exception as exc:
            logger.info("model_selection or_usage supplement failed: %s", exc)
        if not totals:
            self.missing_reason = "or_usage_api_key_required" if key_absent else "or_usage_unavailable"
            return {}
        self.board_updated_at = max(dates) if dates else None
        self.attribution = f"Source: OpenRouter (openrouter.ai/rankings), as of {self.board_updated_at or 'unknown'}"
        return {
            slug: SourceRecord(key=slug, name=slug, score=tokens, raw={"total_tokens": tokens})
            for slug, tokens in sorted(totals.items())
        }


# --- MTEB fetchers ------------------------------------------------------------
#
# All four families share one expensive step (list + download + aggregate the
# ``mteb/results`` parquet shards), memoized per process and per family result
# so e.g. ``candidates("embedding")`` pays for one download across
# mteb_classification / mteb_retrieval / mteb_sts.


def _mteb_parquet_urls() -> list[str]:
    """List parquet shard URLs for ``mteb/results`` via the datasets-server API."""
    data = _get_json(MTEB_PARQUET_LIST_URL)
    files = data.get("parquet_files") if isinstance(data, dict) else data
    urls = []
    for f in files or []:
        if isinstance(f, dict) and f.get("url"):
            urls.append(f["url"])
    return urls


def _read_mteb_table(blob: bytes) -> Any:
    """Read one parquet shard into a pyarrow Table (ImportError -> fail-open upstream)."""
    import pyarrow.parquet as pq

    return pq.read_table(
        io.BytesIO(blob),
        columns=["model_name", "task_name", "split", "score"],
    )


_MULTILINGUAL_MARKERS = ("Multilingual", "MIRACL", "Crosslingual")


def _is_multilingual_task(task_name: str) -> bool:
    """True for MTEB tasks whose evaluation is multilingual/cross-lingual."""
    return any(marker in task_name for marker in _MULTILINGUAL_MARKERS)


def _aggregate_tables(tables: list[Any]) -> dict[str, dict[str, float]]:
    """Aggregate pyarrow Tables into ``{family: {model_name: mean score}}``.

    Rows on splits other than ``test`` are ignored; scores are averaged per
    (model, task) first, then per family across tasks (mean of task means), so
    a task with many subset rows does not dominate its family. Task names that
    do not classify into one of the four families are ignored (fail-open).

    Multilingual-only (2026-10-07 directive): this stack selects embed/rerank
    models that must work across languages, so English-only MTEB tasks are
    excluded — only multilingual tasks (MIRACL*/``*Multilingual*``/
    ``*Crosslingual*``) count toward a family score.
    """
    import pyarrow.compute as pc

    sums: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}
    for table in tables:
        filtered = table.filter(pc.equal(table.column("split"), "test"))  # ty: ignore[missing-attribute]  # stubs omit pc.equal
        grouped = filtered.group_by(["model_name", "task_name"]).aggregate([("score", "mean")])
        models = grouped.column("model_name").to_pylist()
        tasks = grouped.column("task_name").to_pylist()
        means = grouped.column("score_mean").to_pylist()
        for model, task_name, mean in zip(models, tasks, means, strict=True):
            family = task_family(task_name)
            if family is None or mean is None or not model:
                continue
            if not _is_multilingual_task(task_name):
                continue
            fam_sums = sums.setdefault(family, {})
            fam_counts = counts.setdefault(family, {})
            fam_sums[model] = fam_sums.get(model, 0.0) + float(mean)
            fam_counts[model] = fam_counts.get(model, 0) + 1
    return {
        family: {model: total / counts[family][model] for model, total in models.items()}
        for family, models in sums.items()
    }


_SHARED_FAMILY_SCORES: dict[str, dict[str, float]] | None = None


def _reset_mteb_memo() -> None:
    global _SHARED_FAMILY_SCORES
    _SHARED_FAMILY_SCORES = None


def _shared_family_scores(*, refresh: bool = False) -> dict[str, dict[str, float]]:
    """Family-level scores shared by all MTEB fetchers (one download per process)."""
    global _SHARED_FAMILY_SCORES
    if _SHARED_FAMILY_SCORES is not None and not refresh:
        return _SHARED_FAMILY_SCORES
    tables = [_read_mteb_table(_get_bytes(url)) for url in _mteb_parquet_urls()]
    _SHARED_FAMILY_SCORES = _aggregate_tables(tables)
    return _SHARED_FAMILY_SCORES


class _MtebFamilySource(_BaseSource):
    """Base for the four MTEB family fetchers; subclasses pick their family.

    Family scores are MULTILINGUAL-ONLY (MIRACL*/``*Multilingual*``/
    ``*Crosslingual*`` tasks) per the 2026-10-07 directive — embed/rerank
    picks must work across languages.
    """

    family = ""
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        scores = _shared_family_scores().get(self.family, {})
        return {
            model: SourceRecord(key=model, name=model, score=score)
            for model, score in scores.items()
            if score is not None
        }


class MtebClassificationSource(_MtebFamilySource):
    """Mean MTEB classification score per model (mteb/results, test split)."""

    name = "mteb_classification"
    family = "classification"


class MtebRetrievalSource(_MtebFamilySource):
    """Mean MTEB retrieval score per model (mteb/results, test split)."""

    name = "mteb_retrieval"
    family = "retrieval"


class MtebStsSource(_MtebFamilySource):
    """Mean MTEB STS score per model (mteb/results, test split)."""

    name = "mteb_sts"
    family = "sts"


class MtebRerankingSource(_MtebFamilySource):
    """Mean MTEB reranking score per model (mteb/results, test split)."""

    name = "mteb_reranking"
    family = "reranking"


# --- Wave-6 fetchers (2026-09-22 directive + wave6 leaderboard research) -------
#
# Conventions shared by the new boards: every parser is a pure function over
# the fetched bytes/text (fixture-testable), model identity goes into
# ``SourceRecord.key`` using the board's own slug when it publishes one (vals
# /models/<slug>, benchlm /models/<slug>, llm-stats /models/<slug>) and the
# slugified display name otherwise.


_VALS_METRIC_RE = re.compile(r"^\$?\s*([0-9]+(?:\.[0-9]+)?)\s*([kKmMbB]?)$")


def _parse_vals_metric(cell: str, *, require_dollar: bool = False) -> float | None:
    """Parse a single Vals.ai telemetry cell (``$19.70``, ``16.75m``, ``65.37k``).

    Rejects rate-pair cells like ``$4 / $20`` and placeholder dashes ``-``.
    """
    text = cell.strip().replace(",", "")
    if not text or text == "-" or "/" in text:
        return None
    if require_dollar and "$" not in text:
        return None
    m = _VALS_METRIC_RE.match(text)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "k":
        val *= 1e3
    elif unit == "m":
        val *= 1e6
    elif unit == "b":
        val *= 1e9
    return val


def _parse_vals_table(html: str) -> dict[str, SourceRecord]:
    """vals.ai accessibility table: rank, model link (/models/<slug>), [scaffold], accuracy%,
    plus optional real task-cost telemetry (``Cost / Test``, ``Tokens / Test``).

    Explicitly prefers cells containing ``%`` so the leading ``Rank`` integer
    column (``<td>1</td>``) is never mistaken for an accuracy score. When a
    model appears on multiple rows (e.g. different agent harnesses on
    ``terminal-bench-4-1`` or ``swebench``), keeps the highest accuracy and
    its matching task-cost telemetry.
    """
    cost_col_idx: int | None = None
    tokens_col_idx: int | None = None
    thead_m = re.search(r"<thead[^>]*>(.*?)</thead>", html, re.S | re.I)
    if thead_m:
        headers = [_strip_tags(c).lower() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", thead_m.group(1), re.S)]
        for i, h in enumerate(headers):
            if "cost / test" in h:
                cost_col_idx = i
            elif "tokens / test" in h:
                tokens_col_idx = i

    records: dict[str, SourceRecord] = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        m = re.search(r'<a[^>]+href="/models/([^"]+)"[^>]*>(.*?)</a>', tr, re.S)
        if not m:
            continue
        slug, name = m.group(1), _strip_tags(m.group(2))
        cells = [_strip_tags(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        all_cells = [_strip_tags(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        score = None
        for cell in cells:
            if "%" in cell:
                pct = _parse_pct(cell)
                if pct is not None:
                    score = pct
                    break
        if score is None:
            # Fallback only on non-rank cells (skip cells[0] which is Rank).
            for cell in cells[1:]:
                if "$" in cell:
                    continue
                pct = _parse_pct(cell)
                if pct is not None:
                    score = pct
                    break
        if score is None or not slug:
            continue
        raw: dict[str, Any] = {}
        if cost_col_idx is not None and cost_col_idx < len(all_cells):
            cost_val = _parse_vals_metric(all_cells[cost_col_idx], require_dollar=True)
            if cost_val is not None and cost_val > 0:
                raw["cost_per_test_usd"] = cost_val
        if tokens_col_idx is not None and tokens_col_idx < len(all_cells):
            tok_val = _parse_vals_metric(all_cells[tokens_col_idx])
            if tok_val is not None and tok_val > 0:
                raw["tokens_per_test"] = tok_val
        prev = records.get(slug)
        if prev is None or (prev.score is not None and score > prev.score):
            records[slug] = SourceRecord(key=slug, name=name, score=score, raw=raw)
    tok_vals = [
        float(r.raw["tokens_per_test"])
        for r in records.values()
        if isinstance(r.raw.get("tokens_per_test"), (int, float))
    ]
    if len(tok_vals) >= 5:
        sorted_toks = sorted(tok_vals)
        mid = len(sorted_toks) // 2
        board_med_tok = (
            sorted_toks[mid] if len(sorted_toks) % 2 == 1 else (sorted_toks[mid - 1] + sorted_toks[mid]) / 2.0
        )
        for rec in records.values():
            if "tokens_per_test" in rec.raw:
                rec.raw["board_median_tokens_per_test"] = board_med_tok
    return records


class ValsSource(_BaseSource):
    """vals.ai self-run eval board — static Astro page, server-rendered table
    (research §1, LIVE). One fetcher per board slug: ``vals_index`` (composite),
    ``vals_medscribe`` (medical transcription), ``vals_cua_bench`` (computer-use
    agentic). Scores are accuracy percentages as published."""

    ttl_seconds = WEEK

    def __init__(self, name: str, board: str) -> None:
        super().__init__()
        self.name = name
        self.board = board

    def _fetch(self) -> dict[str, SourceRecord]:
        html = _get_bytes(VALS_BENCH_URL.format(board=self.board)).decode("utf-8", errors="replace")
        return _parse_vals_table(html)


def _parse_jevals_board(data: dict[str, Any]) -> dict[str, SourceRecord]:
    """jevals board.json -> one record per model, mean min-max decision score.

    Per benchmark (banking77/helpsteer2/pubmedqa — one per primitive
    choice/score/noul), the per-row ``decision_score`` (0-100, higher is
    better; Brier-based, published with bootstrap CIs) is min-max normalized
    across the listed models, then a model's score is the MEAN of its
    normalized per-benchmark scores. ``interface == "baseline"`` rows (the
    label prior, model_id null) are excluded — they are not models.
    """
    bench_rows: dict[str, list[dict]] = {b: [] for b in JEVALS_BENCHMARKS}
    primitive_of: dict[str, str] = {}
    for bench in data.get("benchmarks") or []:
        if isinstance(bench, dict) and bench.get("id") in bench_rows:
            primitive_of[str(bench["primitive"])] = str(bench["id"])
    for row in data.get("rows") or []:
        if not isinstance(row, dict):
            continue
        if row.get("interface") == "baseline" or row.get("model_id") is None:
            continue  # label-prior baseline, not a model
        bench_id = primitive_of.get(str(row.get("primitive")))
        if bench_id:
            bench_rows[bench_id].append(row)
    # min-max per benchmark; a flat benchmark (all scores equal) is neutral 50
    normalized: dict[str, dict[str, float]] = {b: {} for b in JEVALS_BENCHMARKS}
    for bench_id, rows in bench_rows.items():
        scores = [r.get("decision_score") for r in rows]
        values = [s for s in scores if isinstance(s, (int, float))]
        if not values:
            continue
        lo, hi = min(values), max(values)
        for row in rows:
            s = row.get("decision_score")
            if not isinstance(s, (int, float)):
                continue
            normalized[bench_id][str(row["model_id"])] = 50.0 if hi <= lo else (s - lo) / (hi - lo) * 100.0
    # per-model aggregation over the benchmarks the model was run on
    per_model: dict[str, dict] = {}
    for row in data.get("rows") or []:
        if isinstance(row, dict) and row.get("model_id") is not None:
            per_model[str(row["model_id"])] = row
    records: dict[str, SourceRecord] = {}
    for model_id, row in per_model.items():
        parts = [normalized[b][model_id] for b in JEVALS_BENCHMARKS if model_id in normalized[b]]
        if not parts:
            continue
        mean = sum(parts) / len(parts)
        lo, hi = _float(row.get("ci_low")), _float(row.get("ci_high"))
        records[slugify(model_id)] = SourceRecord(
            key=slugify(model_id),
            name=str(row.get("display_name") or model_id),
            score=mean,
            score_ci=(hi - lo) / 2 if lo is not None and hi is not None else None,
            board_version=str(data.get("release_id") or "") or None,
            raw=dict(row),
        )
    return records


def _today_utc() -> date:
    """Return current UTC calendar date (extracted for deterministic test patching)."""
    return datetime.now(UTC).date()


class JevalsSource(_BaseSource):
    """jevals.com decision board (profile ``decision``, 2026-10-09).

    Frozen dated releases: GET ``/data/releases/<release_id>/board.json``
    (CC-BY-4.0). The SPA root serves no JSON index, so the newest release_id
    is resolved from the server-rendered home page payload
    (``release_id:"YYYY-MM-DD"``, verified live 2026-10-09); if that
    resolution fails the fetch is empty (fail-open) — never guessed.

    Staleness guard: when the resolved release has not changed for
    ``JEVALS_STATIC_ANCHOR_DAYS`` days, rows are still served but the source
    reports ``degraded`` (reason ``static_anchor``) — the board is then a
    frozen anchor, not live evidence. ``board_version`` is the release_id,
    ``board_updated_at`` the board's ``as_of``, and the CC-BY-4.0 citation
    from board.json is recorded verbatim as ``attribution``.
    """

    ttl_seconds = WEEK
    name = "jevals"

    def __init__(self) -> None:
        super().__init__()
        self.degraded_reason: str | None = None

    def _fetch(self) -> dict[str, SourceRecord]:
        self.degraded_reason = None
        home = _get_bytes(JEVALS_HOME_URL).decode("utf-8", errors="replace")
        m = JEVALS_RELEASE_RE.search(home)
        if not m:
            self.missing_reason = "jevals_release_unresolved"
            return {}
        release_id = m.group(1)
        data = _get_json(JEVALS_BOARD_URL.format(release_id=release_id))
        if not isinstance(data, dict):
            self.missing_reason = "jevals_board_unexpected_shape"
            return {}
        as_of = str(data.get("as_of") or release_id)
        self.board_updated_at = as_of
        citation = str(data.get("citation") or "")
        if citation:
            self.attribution = f"Source: {citation}"
        try:
            age_days = (_today_utc() - datetime.fromisoformat(as_of).date()).days
        except ValueError:
            age_days = 0
        if age_days > JEVALS_STATIC_ANCHOR_DAYS:
            self.degraded_reason = (
                f"static_anchor: release {release_id} unchanged for {age_days} days (> {JEVALS_STATIC_ANCHOR_DAYS})"
            )
        return _parse_jevals_board(data)


class JevbenchSource(_BaseSource):
    """JevBench decision board (profile ``decision``, 2026-10-09) — the
    independent second decision-domain board that lets native-decision models
    reach strong evidence (>= 2 boards) alongside jevals.

    One JSON call; ``systems`` rows carry ``jevbench_score`` (the board's
    composite, 0-100) with deep per-primitive calibration metrics in
    ``calibration.parts``. ALL systems are parsed as records; joinability is
    restricted by the versioned alias table to ``api_flag == true`` hosted
    routes only (two mapped today: Jev 1.13.0 -> typesafe/jev-1.13, Mercury
    Decide -> inception/mercury-decide). Self-hosted open-weight systems
    (Gemma/Qwen merges without an OR route) report ``unmatched_names`` —
    never mapped. ``board_version`` = revision, ``board_updated_at`` =
    ``v16.release``.
    """

    ttl_seconds = WEEK
    name = "jevbench"

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(JEVBENCH_URL)
        if not isinstance(data, dict):
            self.missing_reason = "jevbench_unexpected_shape"
            return {}
        records: dict[str, SourceRecord] = {}
        for row in data.get("systems") or []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("display") or "").strip()
            score = _float(row.get("jevbench_score"))
            if not name or score is None:
                continue
            key = slugify(name)
            records[key] = SourceRecord(
                key=key,
                name=name,
                score=score,
                board_version=str(data.get("revision") or "") or None,
                raw=dict(row),
            )
        if not records:
            self.missing_reason = "jevbench_empty_systems"
            return {}
        v16 = data.get("v16") if isinstance(data.get("v16"), dict) else {}
        release = str(v16.get("release") or "")
        self.board_updated_at = release or None
        revision = str(data.get("revision") or "")
        self.attribution = (
            f"Source: JevBench (benchmarkheaven.com), revision {revision}, release {release or 'unknown'}"
        )
        return records


class JevDecisionIndexSource(_BaseSource):
    """Jev Decision Index (profile ``decision``, 2026-10-09, user-named): the
    versioned JSON of HF Space ``multimodalart/jev-decision-index`` — the
    reference board for open-weight Jev repros (114 models).

    Score = ``scores.balanced_skill``: the board's 0-100 skill composite over
    the balanced (public + held-out) item set, i.e. accuracy with calibration
    gaps penalized. ``balanced_raw`` is the unpenalized twin (higher);
    ``breadth_skill``/``public_skill`` are subset views. ``board_updated_at``
    = the file's ``generated_utc``. JOIN CAVEAT: the population is mostly
    open repros with no OR route — only the decisions-segment repros (clef,
    clef-flash, kev-4b, tev1-4b; versioned alias table) survive the
    OR-servable filter, everything else reports ``unmatched_names`` — a thin
    board post-filter, by design. No license is declared in the space repo
    (LICENSE file 404, card license unset — probed 2026-10-09): the
    attribution line records space + generation date WITHOUT a license claim.
    """

    ttl_seconds = WEEK
    name = "jev_decision_index"

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(JEV_DECISION_INDEX_URL)
        if not isinstance(data, dict):
            self.missing_reason = "jev_decision_index_unexpected_shape"
            return {}
        records: dict[str, SourceRecord] = {}
        cal_summary: dict[str, Any] = {}
        for row in data.get("models") or []:
            if not isinstance(row, dict):
                continue
            engine = str(row.get("engine") or "").strip()
            scores = row.get("scores") if isinstance(row.get("scores"), dict) else {}
            score = _float(scores.get("balanced_skill"))
            if not engine or score is None:
                continue
            key = slugify(engine)
            raw_row = dict(row)
            raw_score = _float(scores.get("balanced_raw"))
            cal_meta = row.get("calibration") if isinstance(row.get("calibration"), dict) else {}
            gap = _float(cal_meta.get("calibration_gap"))
            if gap is None and raw_score is not None:
                gap = round(raw_score - score, 6)
            calibration = {
                "balanced_raw": raw_score,
                "balanced_skill": score,
                "calibration_gap": gap,
                "ece": _float(cal_meta.get("ece") if cal_meta else row.get("ece")),
                "brier_score": _float(cal_meta.get("brier_score") if cal_meta else row.get("brier_score")),
                "calibration_penalty": _float(
                    cal_meta.get("penalty") if cal_meta else scores.get("calibration_penalty")
                ),
            }
            calibration = {k: v for k, v in calibration.items() if v is not None}
            if calibration:
                raw_row["calibration"] = calibration
                cal_summary[key] = calibration
            records[key] = SourceRecord(
                key=key,
                name=str(row.get("name") or engine),
                score=score,
                board_version=str(data.get("generated_utc") or "")[:10] or None,
                raw=raw_row,
            )
        if not records:
            self.missing_reason = "jev_decision_index_empty_models"
            return {}
        self.calibration = cal_summary
        generated = str(data.get("generated_utc") or "")
        self.board_updated_at = generated or None
        self.attribution = (
            "Source: Jev Decision Index (HF Space multimodalart/jev-decision-index),"
            f" generated {generated or 'unknown'}; no license declared in the space repo (probed 2026-10-09)"
        )
        return records


def _parse_benchlm_md(md: str) -> dict[str, SourceRecord]:
    """benchlm.ai markdown alternate: the ``## Overall rankings`` pipe table."""
    section = md.split("## Overall rankings", 1)
    if len(section) < 2:
        return {}
    records: dict[str, SourceRecord] = {}
    started = False
    for line in section[1].splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if started:
                break  # table ended
            continue
        started = True
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("", "Rank") or set(cells[0]) <= set("- :"):
            continue
        name_m = re.search(r"\[([^\]]+)\]", cells[1])
        score = _float(cells[5])
        if not name_m or score is None:
            continue
        name = name_m.group(1)
        slug_m = re.search(r"\]\(/models/([^)\s]+)\)", cells[1])
        key = slug_m.group(1) if slug_m else slugify(name)
        records[key] = SourceRecord(key=key, name=name, score=score, raw={"cells": cells})
    return records


class BenchLMSource(_BaseSource):
    """benchlm.ai meta-aggregator via the markdown alternate ``/md/index.md``
    (research §1, LIVE: full ranked table, one row per model, BenchAlign score)."""

    name = "benchlm"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        md = _get_bytes(BENCHLM_MD_URL).decode("utf-8", errors="replace")
        return _parse_benchlm_md(md)


def _parse_or_bench_table(html: str) -> dict[str, tuple[float, float | None]]:
    """One OR benchmark page -> ``{model_slug: (accuracy%, ci)}``.

    Model cells look like ``Vendor: Model Name  Pareto`` (the ``Pareto`` badge
    marks pareto-optimal endpoints, not part of the name).
    """
    out: dict[str, tuple[float, float | None]] = {}
    for cells in _table_rows(html):
        if len(cells) < 3 or not cells or not cells[0].strip().isdigit():
            continue
        label = re.sub(r"\s*Pareto\s*$", "", cells[1]).strip()
        model = label.partition(": ")[2].strip() or label
        acc = _parse_pct(cells[2])
        if acc is None or not model:
            continue
        out[slugify(model)] = (acc, _parse_pm(cells[3]) if len(cells) > 3 else None)
    return out


class Tau2BenchORSource(_BaseSource):
    """τ²-bench as run continuously on OpenRouter real endpoints
    (research §2.9: ``openrouter.ai/benchmarks/tau2-bench-*`` — accuracy,
    cost-per-task, speed). Score = mean accuracy across the domain boards that
    list the model; per-domain accuracies stay in ``raw``."""

    name = "tau2_bench_or"
    ttl_seconds = DAY

    def __init__(self, benches: tuple[str, ...] = TAU2_BENCHES) -> None:
        super().__init__()
        self.benches = benches

    def _fetch(self) -> dict[str, SourceRecord]:
        per_model: dict[str, dict[str, float]] = {}
        per_model_ci: dict[str, dict[str, float]] = {}
        names: dict[str, str] = {}
        for bench in self.benches:
            try:
                html = _get_bytes(OR_BENCH_URL.format(bench=bench)).decode("utf-8", errors="replace")
            except Exception as exc:  # one empty domain board must not kill the rest
                logger.info("model_selection tau2 domain unavailable: bench=%s error=%s", bench, exc)
                continue
            for slug, (acc, ci) in _parse_or_bench_table(html).items():
                per_model.setdefault(slug, {})[bench] = acc
                if ci is not None:
                    per_model_ci.setdefault(slug, {})[bench] = ci
        records: dict[str, SourceRecord] = {}
        for slug, domains in per_model.items():
            scores = list(domains.values())
            records[slug] = SourceRecord(
                key=slug,
                name=names.get(slug, slug),
                score=sum(scores) / len(scores),
                score_ci=max(per_model_ci.get(slug, {}).values()) if per_model_ci.get(slug) else None,
                raw={"domains": domains},
            )
        return records


def _parse_llmstats_table(html: str) -> dict[str, SourceRecord]:
    """llm-stats.com board table: model link (/models/<slug>) + 0-1 score."""
    records: dict[str, SourceRecord] = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        m = re.search(r'<a[^>]+href="/models/([^"]+)"[^>]*>(.*?)</a>', tr, re.S)
        if not m:
            continue
        slug, name = m.group(1), _strip_tags(m.group(2))
        cells = [_strip_tags(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        # cells: [rank, model, score, size, context, cost, license]
        score = _float(cells[2]) if len(cells) > 2 else None
        if score is None or not slug:
            continue
        records[slug] = SourceRecord(key=slug, name=name, score=score)
    return records


class LLMStatsSource(_BaseSource):
    """llm-stats.com mirror board (server-rendered table; research §2.5/§2.6).
    Scores are 0-1 as published. ``healthbench`` and ``ocrbench`` boards."""

    ttl_seconds = WEEK

    def __init__(self, name: str, board: str) -> None:
        super().__init__()
        self.name = name
        self.board = board

    def _fetch(self) -> dict[str, SourceRecord]:
        html = _get_bytes(LLMSTATS_BENCH_URL.format(bench=self.board)).decode("utf-8", errors="replace")
        return _parse_llmstats_table(html)


def _extract_nested_value(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Lookup first non-None value across row and nested score dicts."""
    containers: list[dict[str, Any]] = [row]
    for sub in ("scores", "evaluations", "metrics"):
        nested = row.get(sub)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        for key in keys:
            val = container.get(key)
            if val is not None:
                return val
    return None


def _parse_json_board(
    data: Any,
    *,
    model_keys: tuple[str, ...] = ("model", "model_name", "name", "slug", "id"),
    score_keys: tuple[str, ...] = ("score", "overall", "average"),
    ci_keys: tuple[str, ...] = ("score_ci", "ci", "std", "se"),
    version_keys: tuple[str, ...] = ("board_version", "version", "updated_at", "date"),
    default_version: str | None = None,
) -> dict[str, SourceRecord]:
    """Uniform parser for JSON leaderboard responses (list, envelope dict, or model-keyed dict)."""
    top_version: str | None = default_version
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        rows = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict):
        for vk in version_keys:
            if data.get(vk):
                top_version = str(data[vk])[:32]
                break
        extracted = None
        for container_key in ("data", "models", "results", "rows", "leaderboard", "entries"):
            val = data.get(container_key)
            if isinstance(val, list):
                extracted = [r for r in val if isinstance(r, dict)]
                break
        if extracted is not None:
            rows = extracted
        else:
            for k, v in data.items():
                if isinstance(v, dict):
                    row_copy = dict(v)
                    row_copy.setdefault("model", k)
                    rows.append(row_copy)
                elif (num := _float(v)) is not None:
                    rows.append({"model": k, "score": num})

    records: dict[str, SourceRecord] = {}
    for row in rows:
        raw_name = _extract_nested_value(row, model_keys)
        if isinstance(raw_name, dict):
            raw_name = raw_name.get("name") or raw_name.get("slug") or raw_name.get("id")
        name = str(raw_name or "").strip()
        score = _float(_extract_nested_value(row, score_keys))
        if not name or score is None:
            continue
        ver_val = _extract_nested_value(row, version_keys)
        version = str(ver_val)[:32] if ver_val else top_version
        key = slugify(name)
        if not key:
            continue
        records[key] = SourceRecord(
            key=key,
            name=name,
            score=score,
            score_ci=_float(_extract_nested_value(row, ci_keys)) if ci_keys else None,
            board_version=version,
            raw=dict(row),
        )
    return records


def _parse_aa_decision_index_v2_1(data: Any) -> dict[str, SourceRecord]:
    """Parse Artificial Analysis Decision Index v2.1 response."""
    return _parse_json_board(
        data,
        model_keys=("slug", "name", "model", "id"),
        score_keys=(
            "artificial_analysis_decision_index_v2_1",
            "decision_index_v2_1",
            "decision_index",
            "score",
        ),
        version_keys=("artificial_analysis_decision_index_version", "version", "board_version"),
        default_version="v2.1",
    )


class AaDecisionIndexV21Source(_BaseSource):
    """Artificial Analysis Decision Index v2.1 (11/2026 decision leaderboard).

    Marked optional when a free-tier ``AA_API_KEY`` is used (the decision index
    endpoint may return 401/403/404 on free plans).
    """

    name = "aa_decision_index_v2_1"
    ttl_seconds = DAY
    optional_on_free_key = True

    def __init__(self, api_key: str | None = None) -> None:
        super().__init__()
        self._api_key = api_key

    def _fetch(self) -> dict[str, SourceRecord]:
        api_key = self._api_key or os.environ.get("AA_API_KEY")
        if not api_key:
            self.missing_reason = "aa_api_key_required"
            return {}
        try:
            data = _get_json(AA_DECISION_INDEX_V21_URL, headers={"x-api-key": api_key})
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else 0
            if status_code in (401, 403, 404):
                self.missing_reason = "aa_decision_index_optional_on_free_key"
                logger.info(
                    "model_selection: aa_decision_index_v2_1 unavailable on free key (HTTP %d); treating as optional",
                    status_code,
                )
                return {}
            raise
        records = _parse_aa_decision_index_v2_1(data)
        if not records:
            self.missing_reason = "aa_decision_index_empty"
        return records


_MTEB_VARIANT_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")
_LIVEBENCH_JS_RE = re.compile(r'src="([^"]*static/js/main\.[^"]+\.js)"')
_LIVEBENCH_RELEASE_LIST_RE = re.compile(r'\[(?:"202[6-9]\d{4}",?\s*)+\]')
_LIVEBENCH_RELEASE_ITEM_RE = re.compile(r'"(202[6-9]\d{4})"')
_SCALE_MODEL_RE = re.compile(r'data-model-name="true"[^>]*>([^<]+)</p>')
_SCALE_SCORE_RE = re.compile(
    r'<span class="text-ink">([0-9.]+)</span>'
    r'(?:<span class="text-neutral-600">±(?:<!--\s*-->)?([0-9.]+)</span>)?'
)
_SCALE_HARNESS_RE = re.compile(r"\s*\([^)]*(?:mcp-atlas|claude code|swe-agent|codex|agent)[^)]*\)", re.I)
_SCALE_EFFORT_RE = re.compile(r"\s+(?:xhigh|high|medium|low|max)\s*$", re.I)
_OPENVLM_DEFAULT_BENCH = (
    "MMBench_V11",
    "MMStar",
    "MMMU_VAL",
    "MathVista",
    "OCRBench",
    "AI2D",
    "HallusionBench",
    "MMVet",
)


def _parse_s1mb_json(data: Any) -> dict[str, SourceRecord]:
    """Parse S1MB ``/api/display`` snapshot (or flat fallback) into 0-100 scores."""
    if isinstance(data, dict) and isinstance(data.get("payload"), dict):
        payload = data["payload"]
        models = payload.get("models") or []
        benchmarks = payload.get("benchmarks") or []
        categories = payload.get("categories") or []
        results = payload.get("results") or []
        version = str(data.get("generatedAt") or "")[:10] or None
        en_cat = next((c for c in categories if isinstance(c, dict) and c.get("id") == "english-v1"), None)
        en_benches = set(en_cat.get("benchmarks") or []) if en_cat else set()
        bench_ids = [b.get("id") if isinstance(b, dict) else str(b) for b in benchmarks]
        min_tasks = max(1, len(en_benches) // 2) if en_benches else 1

        sums: dict[int, float] = {}
        cnts: dict[int, int] = {}
        for res in results:
            if not isinstance(res, dict) or res.get("status") != "complete":
                continue
            scoring = res.get("scoring")
            if isinstance(scoring, dict) and scoring.get("eligible") is False:
                continue
            b_idx = res.get("benchmark")
            b_name = bench_ids[b_idx] if isinstance(b_idx, int) and 0 <= b_idx < len(bench_ids) else None
            if en_benches and b_name not in en_benches:
                continue
            m_idx = res.get("model")
            if not isinstance(m_idx, int) or not (0 <= m_idx < len(models)):
                continue
            metrics = res.get("metrics") if isinstance(res.get("metrics"), dict) else {}
            sc = _float(metrics.get("baseline_adjusted_score"))
            if sc is None:
                sc = _float(metrics.get("balanced_accuracy"))
            if sc is None:
                sc = _float(metrics.get("accuracy"))
            if sc is None:
                continue
            sums[m_idx] = sums.get(m_idx, 0.0) + sc
            cnts[m_idx] = cnts.get(m_idx, 0) + 1

        best: dict[str, tuple[float, SourceRecord]] = {}
        for m_idx, total in sums.items():
            n = cnts[m_idx]
            if n < min_tasks:
                continue
            raw_entry = models[m_idx]
            entry: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}
            raw_meta_model = entry.get("model")
            meta_model: dict[str, Any] = raw_meta_model if isinstance(raw_meta_model, dict) else {}
            name = str(meta_model.get("id") or entry.get("run_id") or "").strip()
            key = slugify(name)
            if not key:
                continue
            mean = total / n
            score = round(mean * 100.0, 4) if mean <= 1.0 else round(mean, 4)
            rec = SourceRecord(
                key=key,
                name=name,
                score=score,
                board_version=version,
                raw={"n_benchmarks": n, "run_id": entry.get("run_id")},
            )
            prev = best.get(key)
            if prev is None or score > prev[0]:
                best[key] = (score, rec)
        return {k: rec for k, (_, rec) in best.items()}

    return _parse_json_board(
        data,
        score_keys=("s1mb_score", "balanced_accuracy", "score", "accuracy", "overall"),
    )


class S1MBSource(_BaseSource):
    """System One Mosaic Benchmark (S1MB) leaderboard via HF Space ``/api/display``."""

    name = "s1mb"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(S1MB_URL)
        if isinstance(data, dict) and data.get("generatedAt"):
            self.board_updated_at = str(data["generatedAt"])[:10] or None
        return _parse_s1mb_json(data)


def _parse_system_one_bench_json(data: Any, *, meta: dict[str, Any] | None = None) -> dict[str, SourceRecord]:
    """Parse ``systemonebench.dev/results.json`` (with optional ``meta.json``) into 0-100 accuracy scores."""
    if isinstance(data, dict) and any(isinstance(v, dict) and isinstance(v.get("all"), dict) for v in data.values()):
        raw_models = meta.get("models") if isinstance(meta, dict) else None
        meta_models: dict[str, Any] = raw_models if isinstance(raw_models, dict) else {}
        best: dict[str, tuple[float, SourceRecord]] = {}
        for run_key, payload in data.items():
            if not isinstance(payload, dict):
                continue
            all_block = payload.get("all")
            if not isinstance(all_block, dict):
                continue
            acc = _float(all_block.get("acc"))
            if acc is None:
                continue
            score = round(acc * 100.0, 4) if 0.0 <= acc <= 1.0 else round(acc, 4)
            raw_info = meta_models.get(run_key)
            info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}
            raw_slug = str(info.get("slug") or "").split(":", 1)[0].strip()
            name = raw_slug or str(info.get("label") or run_key).strip()
            key = slugify(name)
            if not key:
                continue
            run_date = str(info.get("run") or "")[:10] or None
            rec = SourceRecord(
                key=key,
                name=name,
                score=score,
                raw={"run_key": run_key, "run_date": run_date, "all": all_block},
            )
            prev = best.get(key)
            if prev is None or score > prev[0]:
                best[key] = (score, rec)
        return {k: rec for k, (_, rec) in best.items()}

    return _parse_json_board(
        data,
        score_keys=("system_one_score", "overall", "score", "accuracy"),
    )


class SystemOneBenchSource(_BaseSource):
    """SystemOne-Bench decision leaderboard (``systemonebench.dev``)."""

    name = "system_one_bench"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(SYSTEM_ONE_BENCH_URL)
        meta: dict[str, Any] | None = None
        try:
            raw_meta = _get_json(SYSTEM_ONE_BENCH_META_URL)
            if isinstance(raw_meta, dict):
                meta = raw_meta
        except Exception as exc:  # metadata must never kill the board
            logger.info("model_selection system_one_bench meta unavailable: %s", exc)
        records = _parse_system_one_bench_json(data, meta=meta)
        dates = [str(r.raw.get("run_date") or "") for r in records.values() if r.raw.get("run_date")]
        self.board_updated_at = max(dates) if dates else None
        return records


def _parse_mteb_backend_scores(
    data: Any,
    *,
    prefer_private: bool = False,
    default_version: str | None = None,
    exclude_prefixes: tuple[str, ...] = (),
) -> dict[str, SourceRecord]:
    """Parse ``mteb-leaderboard-backend.hf.space/v1/benchmarks/<name>/scores`` JSON."""
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        return {}
    rows = data["rows"]
    if not any(isinstance(r, dict) and isinstance(r.get("model"), dict) for r in rows):
        return {}
    total_types = len(data.get("taskTypes") or [])
    total_tasks = len(data.get("tasks") or [])

    best: dict[str, tuple[float, SourceRecord]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        model = row.get("model")
        if not isinstance(model, dict):
            continue
        raw_name = str(model.get("name") or "").strip()
        if not raw_name:
            continue
        base_name = _MTEB_VARIANT_SUFFIX.sub("", raw_name).strip()
        if not base_name or any(base_name.lower().startswith(p) for p in exclude_prefixes):
            continue
        score = _float(row.get("meanPrivate")) if prefer_private else None
        if score is None:
            score = _float(row.get("meanTask"))
        if score is None and not prefer_private:
            score = _float(row.get("meanPrivate"))
        if score is None:
            for sub_key, total in (("scoresByTaskType", total_types), ("scoresByTask", total_tasks)):
                sub = row.get(sub_key)
                if isinstance(sub, dict):
                    vals = [v for v in (_float(x) for x in sub.values()) if v is not None]
                    min_needed = max(1, total // 2) if total > 0 else 1
                    if len(vals) >= min_needed:
                        score = sum(vals) / len(vals)
                        break
        if score is None:
            continue
        key = slugify(base_name)
        if not key:
            continue
        rec = SourceRecord(
            key=key,
            name=base_name,
            score=score,
            board_version=default_version,
            raw={"model_name": raw_name, "model_type": model.get("modelType")},
        )
        prev = best.get(key)
        if prev is None or score > prev[0]:
            best[key] = (score, rec)
    return {k: rec for k, (_, rec) in best.items()}


def _parse_rteb_holdout_json(data: Any) -> dict[str, SourceRecord]:
    """Parse RTEB(beta) retrieval/embedding leaderboard JSON from MTEB backend."""
    parsed = _parse_mteb_backend_scores(data, prefer_private=True)
    if parsed:
        return parsed
    return _parse_json_board(
        data,
        score_keys=("rteb_holdout", "ndcg_at_10", "mean_score", "score", "overall"),
    )


class RtebHoldoutSource(_BaseSource):
    """RTEB embedding leaderboard via ``mteb-leaderboard-backend.hf.space``.

    Falls back across known benchmark URL variants when ``RTEB(beta)`` returns
    HTTP 404, and degrades gracefully with ``rteb_holdout_404_not_found`` if
    every candidate URL returns 404.
    """

    name = "rteb_holdout"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        saw_404 = False
        for url in RTEB_HOLDOUT_FALLBACK_URLS:
            try:
                data = _get_json(url)
            except httpx.HTTPStatusError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    saw_404 = True
                    logger.info("model_selection rteb_holdout 404 at %s; trying fallback URL", url)
                    continue
                raise
            parsed = _parse_rteb_holdout_json(data)
            if parsed:
                return parsed
        if saw_404:
            self.missing_reason = "rteb_holdout_404_not_found"
        return {}


def _parse_mteb_v2_json(data: Any) -> dict[str, SourceRecord]:
    """Parse MTEB(Multilingual, v2) embedding leaderboard JSON from MTEB backend."""
    parsed = _parse_mteb_backend_scores(data, default_version="v2")
    if parsed:
        return parsed
    return _parse_json_board(
        data,
        score_keys=("mteb_v2_mean", "mean_task", "mean", "score", "overall"),
        default_version="v2",
    )


class MtebV2Source(_BaseSource):
    """MTEB(Multilingual, v2) embedding leaderboard via ``mteb-leaderboard-backend.hf.space``."""

    name = "mteb_v2"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        return _parse_mteb_v2_json(_get_json(MTEB_V2_URL))


class MtebBackendBenchmarkSource(_BaseSource):
    """Generic MTEB backend benchmark fetcher (e.g. ``BEIR``, ``RTEB(Health, v1)``)."""

    ttl_seconds = WEEK

    def __init__(
        self,
        name: str,
        url: str,
        *,
        default_version: str | None = None,
        prefer_private: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.url = url
        self.default_version = default_version
        self.prefer_private = prefer_private

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(self.url)
        parsed = _parse_mteb_backend_scores(
            data,
            default_version=self.default_version,
            prefer_private=self.prefer_private,
        )
        if parsed:
            return parsed
        return _parse_json_board(
            data,
            score_keys=("mean_task", "ndcg_at_10", "mean", "score", "overall"),
            default_version=self.default_version,
        )


def _parse_vidore_v3_json(data: Any) -> dict[str, SourceRecord]:
    """Parse ViDoRe(v3) visual document retrieval leaderboard JSON from MTEB backend."""
    parsed = _parse_mteb_backend_scores(data, default_version="v3")
    if parsed:
        return parsed
    return _parse_json_board(
        data,
        score_keys=("vidore_v3", "ndcg_at_5", "ndcg_at_10", "mean", "score", "overall"),
        default_version="v3",
    )


class ViDoReV3Source(_BaseSource):
    """ViDoRe(v3) visual document embedding leaderboard via ``mteb-leaderboard-backend.hf.space``."""

    name = "vidore_v3"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        return _parse_vidore_v3_json(_get_json(VIDORE_V3_URL))


def _parse_mteb_v2_crossencoder_json(data: Any) -> dict[str, SourceRecord]:
    """Parse MTEB ViDoRe(v3.1, reranking) cross-encoder leaderboard JSON."""
    parsed = _parse_mteb_backend_scores(data, default_version="v3.1", exclude_prefixes=("mteb/baseline-",))
    if parsed:
        return parsed
    return _parse_json_board(
        data,
        score_keys=("mteb_rerank", "map", "ndcg_at_10", "mean", "score", "overall"),
        default_version="v2",
    )


class MtebV2CrossEncoderSource(_BaseSource):
    """MTEB Cross-Encoder reranking leaderboard (``ViDoRe(v3.1, reranking)``)."""

    name = "mteb_v2_crossencoder"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        return _parse_mteb_v2_crossencoder_json(_get_json(MTEB_V2_CROSSENCODER_URL))


def _parse_epoch_eci_csv(text: str) -> dict[str, SourceRecord]:
    """Parse Epoch Capabilities Index (ECI) CSV (``epoch.ai/data/eci_scores.csv``)."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {}
    fields = list(reader.fieldnames)
    name_col = _first_col(fields, ("display name", "model", "model_name", "name", "system"))
    score_col = _first_col(fields, ("eci", "eci_score", "capability_index", "score"))
    lo_col = _first_col(fields, ("eci_ci_low",))
    hi_col = _first_col(fields, ("eci_ci_high",))
    ci_col = _first_col(fields, ("eci_ci", "ci", "std", "se"))
    date_col = _first_col(fields, ("date",))
    if not name_col or not score_col:
        return {}
    records: dict[str, SourceRecord] = {}
    for row in reader:
        name = (row.get(name_col) or "").strip()
        score = _float(row.get(score_col))
        if not name or score is None:
            continue
        lo = _float(row.get(lo_col)) if lo_col else None
        hi = _float(row.get(hi_col)) if hi_col else None
        ci = (
            round((hi - lo) / 2, 4)
            if lo is not None and hi is not None
            else (_float(row.get(ci_col)) if ci_col else None)
        )
        date_val = (row.get(date_col) or "").strip()[:10] or None if date_col else None
        key = slugify(name)
        if not key:
            continue
        raw_row = dict(row)
        if date_val:
            raw_row["_model_date"] = date_val
        records[key] = SourceRecord(
            key=key,
            name=name,
            score=score,
            score_ci=ci,
            raw=raw_row,
        )
    return records


class EpochECISource(_BaseSource):
    """Epoch Capabilities Index (ECI) general LLM leaderboard (``epoch.ai/data/eci_scores.csv``)."""

    name = "epoch_eci"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        text = _get_bytes(EPOCH_ECI_CSV_URL).decode("utf-8", errors="replace")
        records = _parse_epoch_eci_csv(text)
        dates = [str(r.raw.get("_model_date") or "") for r in records.values() if r.raw.get("_model_date")]
        self.board_updated_at = max(dates) if dates else None
        return records


def _discover_livebench_v2_release() -> str:
    """Resolve the newest LiveBench 2.0 release slug (``YYYYMMDD``) from ``livebench.ai``."""
    try:
        html = _get_bytes(LIVEBENCH_V2_HOME_URL).decode("utf-8", errors="replace")
        js_m = _LIVEBENCH_JS_RE.search(html)
        if not js_m:
            return LIVEBENCH_V2_DEFAULT_RELEASE
        js_path = js_m.group(1)
        js_url = js_path if js_path.startswith("http") else LIVEBENCH_V2_HOME_URL + js_path.lstrip("./")
        js = _get_bytes(js_url).decode("utf-8", errors="replace")
        list_m = _LIVEBENCH_RELEASE_LIST_RE.search(js)
        if not list_m:
            return LIVEBENCH_V2_DEFAULT_RELEASE
        releases = _LIVEBENCH_RELEASE_ITEM_RE.findall(list_m.group(0))
        return max(releases) if releases else LIVEBENCH_V2_DEFAULT_RELEASE
    except Exception as exc:
        logger.info("model_selection livebench_v2 release discovery fell back to default: %s", exc)
        return LIVEBENCH_V2_DEFAULT_RELEASE


def _parse_livebench_v2_csv(
    csv_text: str,
    categories: dict[str, Any] | None = None,
    *,
    agentic: bool = False,
    release: str | None = None,
) -> dict[str, SourceRecord]:
    """Parse LiveBench 2.0 ``table.csv`` (and optional ``categories.json`` weights)."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return {}
    fields = list(reader.fieldnames)
    model_col = _first_col(fields, ("model", "model_name", "name"))
    if not model_col:
        return {}
    version = f"{release[:4]}-{release[4:6]}-{release[6:8]}" if release and len(release) == 8 else "v2"

    col_weights: dict[str, float] = {}
    if isinstance(categories, dict):
        raw_overall_w = categories.get("_overall_weights")
        overall_w: dict[str, Any] = raw_overall_w if isinstance(raw_overall_w, dict) else {}
        for cat_name, cols in categories.items():
            if cat_name.startswith("_") or not isinstance(cols, list):
                continue
            w = _float(overall_w.get(cat_name)) or 1.0
            for col in cols:
                col_weights[str(col)] = w

    score_cols = [c for c in fields if c != model_col]
    agentic_col = _first_col(score_cols, ("long_agentic", "agentic_average", "agentic"))

    records: dict[str, SourceRecord] = {}
    for row in reader:
        name = (row.get(model_col) or "").strip()
        key = slugify(name)
        if not key:
            continue
        if agentic:
            score = _float(row.get(agentic_col)) if agentic_col else None
        else:
            weighted_sum = 0.0
            weight_total = 0.0
            for col in score_cols:
                val = _float(row.get(col))
                if val is None:
                    continue
                w = col_weights.get(col, 1.0)
                weighted_sum += val * w
                weight_total += w
            score = round(weighted_sum / weight_total, 4) if weight_total > 0 else None
        if score is None:
            continue
        records[key] = SourceRecord(
            key=key,
            name=name,
            score=score,
            board_version=version,
            raw=dict(row),
        )
    return records


def _fetch_livebench_v2(*, agentic: bool) -> tuple[dict[str, SourceRecord], str | None]:
    release = _discover_livebench_v2_release()
    csv_text = _get_bytes(LIVEBENCH_V2_TABLE_URL.format(release=release)).decode("utf-8", errors="replace")
    categories: dict[str, Any] | None = None
    if not agentic:
        try:
            raw_cat = _get_json(LIVEBENCH_V2_CATEGORIES_URL.format(release=release))
            if isinstance(raw_cat, dict):
                categories = raw_cat
        except Exception as exc:
            logger.info("model_selection livebench_v2 categories unavailable: %s", exc)
    records = _parse_livebench_v2_csv(csv_text, categories=categories, agentic=agentic, release=release)
    updated = f"{release[:4]}-{release[4:6]}-{release[6:8]}" if len(release) == 8 else None
    return records, updated


class LiveBenchV2Source(_BaseSource):
    """LiveBench 2.0 contamination-free general LLM leaderboard (``livebench.ai``)."""

    name = "livebench_v2"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        records, updated = _fetch_livebench_v2(agentic=False)
        self.board_updated_at = updated
        return records


class LiveBenchV2AgenticSource(_BaseSource):
    """LiveBench 2.0 Long-Agentic slice leaderboard (``livebench.ai``)."""

    name = "livebench_v2_agentic"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        records, updated = _fetch_livebench_v2(agentic=True)
        self.board_updated_at = updated
        return records


def _parse_scale_html(html: str) -> dict[str, SourceRecord]:
    """Parse one Scale SEAL server-rendered leaderboard HTML page."""
    best: dict[str, tuple[float, SourceRecord]] = {}
    matches = list(_SCALE_MODEL_RE.finditer(html))
    for i, m in enumerate(matches):
        raw_name = _strip_tags(m.group(1)).strip()
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(html)
        chunk = html[m.end() : min(next_start, m.end() + 600)]
        sm = _SCALE_SCORE_RE.search(chunk)
        if not sm:
            continue
        score = _float(sm.group(1))
        ci = _float(sm.group(2)) if sm.group(2) else None
        if not raw_name or score is None:
            continue
        cleaned = _SCALE_EFFORT_RE.sub("", _SCALE_HARNESS_RE.sub("", raw_name)).strip()
        key = slugify(cleaned)
        if not key:
            continue
        rec = SourceRecord(
            key=key,
            name=cleaned,
            score=score,
            score_ci=ci,
            raw={"raw_name": raw_name},
        )
        prev = best.get(key)
        if prev is None or score > prev[0]:
            best[key] = (score, rec)
    return {k: rec for k, (_, rec) in best.items()}


def _calibrate_scale_subboards(
    board_scores: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Align Scale SEAL sub-boards onto a common scale before per-model averaging.

    Sub-boards differ widely in raw difficulty (e.g. ``rli`` max ~53% vs
    ``swe_bench_pro_public_v2`` max ~98%). Averaging raw percentages penalizes
    frontier models tested on harder sub-boards. When multiple models exist on
    a sub-board, min-max normalize each sub-board to ``0..100`` and align
    secondary sub-boards onto the broadest sub-board via overlapping mean/std.
    Single-model sub-boards preserve their raw score untouched.
    """
    non_empty = {b: scores for b, scores in board_scores.items() if scores}
    if not non_empty or all(len(scores) < 2 for scores in non_empty.values()):
        return non_empty

    normed: dict[str, dict[str, float]] = {}
    for board, scores in non_empty.items():
        if len(scores) < 2:
            normed[board] = dict(scores)
            continue
        vals = list(scores.values())
        lo, hi = min(vals), max(vals)
        if hi == lo:
            normed[board] = {k: 100.0 for k in scores}
        else:
            normed[board] = {k: (v - lo) / (hi - lo) * 100.0 for k, v in scores.items()}

    # Anchor alignment across sub-boards using the broadest sub-board as reference
    anchor_board = max(normed, key=lambda b: len(normed[b]))
    anchor = normed[anchor_board]
    calibrated: dict[str, dict[str, float]] = {anchor_board: dict(anchor)}
    for board, scores in normed.items():
        if board == anchor_board:
            continue
        overlap = [k for k in scores if k in anchor]
        if len(overlap) >= 3:
            b_vals = [scores[k] for k in overlap]
            a_vals = [anchor[k] for k in overlap]
            mu_b = sum(b_vals) / len(b_vals)
            mu_a = sum(a_vals) / len(a_vals)
            sd_b = (sum((v - mu_b) ** 2 for v in b_vals) / len(b_vals)) ** 0.5
            sd_a = (sum((v - mu_a) ** 2 for v in a_vals) / len(a_vals)) ** 0.5
            if sd_b > 1e-6 and sd_a > 1e-6:
                lam = len(overlap) / (len(overlap) + 3.0)
                scale = lam * (sd_a / sd_b) + (1.0 - lam)
                calibrated[board] = {k: min(max(mu_a + scale * (v - mu_b), 0.0), 100.0) for k, v in scores.items()}
                continue
        calibrated[board] = dict(scores)
    return calibrated


class _ScaleMultiBoardSource(_BaseSource):
    """Base fetcher for Scale SEAL SSR leaderboards across multiple sub-boards."""

    ttl_seconds = WEEK
    boards: tuple[str, ...] = ()

    def _fetch(self) -> dict[str, SourceRecord]:
        per_board: dict[str, dict[str, float]] = {}
        per_model_raw: dict[str, dict[str, float]] = {}
        per_model_ci: dict[str, dict[str, float]] = {}
        names: dict[str, str] = {}
        for board in self.boards:
            try:
                html = _get_bytes(SCALE_LEADERBOARD_URL.format(board=board)).decode("utf-8", errors="replace")
            except Exception as exc:
                logger.info("model_selection scale board unavailable: board=%s error=%s", board, exc)
                continue
            for key, rec in _parse_scale_html(html).items():
                if rec.score is None:
                    continue
                per_board.setdefault(board, {})[key] = rec.score
                per_model_raw.setdefault(key, {})[board] = rec.score
                names.setdefault(key, rec.name)
                if rec.score_ci is not None:
                    per_model_ci.setdefault(key, {})[board] = rec.score_ci
        calibrated = _calibrate_scale_subboards(per_board)
        per_model_cal: dict[str, list[float]] = {}
        for _board, bscores in calibrated.items():
            for key, val in bscores.items():
                per_model_cal.setdefault(key, []).append(val)
        records: dict[str, SourceRecord] = {}
        for key, vals in per_model_cal.items():
            cis = list(per_model_ci.get(key, {}).values())
            records[key] = SourceRecord(
                key=key,
                name=names[key],
                score=round(sum(vals) / len(vals), 4),
                score_ci=max(cis) if cis else None,
                raw={"boards": per_model_raw.get(key, {})},
            )
        return records


class ScaleSealSource(_ScaleMultiBoardSource):
    """Scale SEAL general LLM leaderboard (``scale.com/leaderboard`` SSR boards)."""

    name = "scale_seal"
    boards = SCALE_SEAL_BOARDS


class ScaleAgenticSource(_ScaleMultiBoardSource):
    """Scale SEAL Agentic leaderboard (``scale.com/leaderboard`` agentic SSR boards)."""

    name = "scale_agentic"
    boards = SCALE_AGENTIC_BOARDS


def _parse_vectara_markdown(md: str) -> dict[str, SourceRecord]:
    """Parse Vectara HHEM GitHub README pipe table into factual-consistency scores (0-100)."""
    records: dict[str, SourceRecord] = {}
    header: list[str] | None = None
    model_col = cons_col = hall_col = None
    for raw_line in md.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            if header is not None and records:
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2 or all(set(c) <= set("- :") for c in cells):
            continue
        if header is None:
            low = [c.lower() for c in cells]
            m_idx = next((i for i, c in enumerate(low) if "model" in c), None)
            c_idx = next((i for i, c in enumerate(low) if "factual consistency" in c or "consistency" in c), None)
            h_idx = next((i for i, c in enumerate(low) if "hallucination" in c), None)
            if m_idx is not None and (c_idx is not None or h_idx is not None):
                header = cells
                model_col, cons_col, hall_col = m_idx, c_idx, h_idx
            continue
        if model_col is None or len(cells) <= model_col:
            continue
        name = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cells[model_col]).strip()
        key = slugify(name)
        if not key:
            continue
        score = _parse_pct(cells[cons_col]) if cons_col is not None and len(cells) > cons_col else None
        if score is None and hall_col is not None and len(cells) > hall_col:
            hall = _parse_pct(cells[hall_col])
            if hall is not None:
                rate = hall * 100.0 if 0.0 <= hall <= 1.0 else hall
                score = round(max(0.0, 100.0 - rate), 4)
        if score is None:
            continue
        records[key] = SourceRecord(key=key, name=name, score=score, raw={"cells": cells})
    return records


def _parse_vectara_hhem(text: str) -> dict[str, SourceRecord]:
    """Parse Vectara HHEM leaderboard Markdown table, CSV, or JSON into factual-consistency scores (0-100)."""
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            data = json.loads(stripped)
        except ValueError:
            return {}
        records = _parse_json_board(
            data,
            score_keys=("factual_consistency", "consistency_rate", "hhem_score", "score"),
        )
        if records:
            return records
        hall = _parse_json_board(data, score_keys=("hallucination_rate",))
        for rec in hall.values():
            if rec.score is not None:
                rate = rec.score * 100.0 if 0.0 <= rec.score <= 1.0 else rec.score
                rec.score = round(max(0.0, 100.0 - rate), 4)
        return hall

    md_records = _parse_vectara_markdown(text)
    if md_records:
        return md_records

    consistency = _parse_csv_records(
        text,
        name_cols=("model", "model_name", "name"),
        score_cols=("factual_consistency_rate", "factual_consistency", "consistency_rate", "score"),
    )
    if consistency:
        return consistency
    hall_csv = _parse_csv_records(
        text,
        name_cols=("model", "model_name", "name"),
        score_cols=("hallucination_rate", "hallucination"),
    )
    for rec in hall_csv.values():
        if rec.score is not None:
            rate = rec.score * 100.0 if 0.0 <= rec.score <= 1.0 else rec.score
            rec.score = round(max(0.0, 100.0 - rate), 4)
    return hall_csv


class VectaraHHEMSource(_BaseSource):
    """Vectara Hallucination Evaluation Model (HHEM) factual consistency leaderboard."""

    name = "vectara_hhem"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        text = _get_bytes(VECTARA_HHEM_CSV_URL).decode("utf-8", errors="replace")
        try:
            self.board_updated_at = _github_commit_date(VECTARA_HHEM_COMMIT_URL)
        except Exception as exc:
            logger.info("model_selection vectara_hhem commit date unavailable: %s", exc)
            self.board_updated_at = None
        records = _parse_vectara_hhem(text)
        for rec in records.values():
            rec.board_version = self.board_updated_at
        return records


def _parse_openvlm_json(data: Any) -> dict[str, SourceRecord]:
    """Parse OpenCompass ``OpenVLM.json`` (``{time, results: {model: {bench: ...}}}``)."""
    if isinstance(data, dict) and isinstance(data.get("results"), dict):
        ts = str(data.get("time") or "")
        version = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) >= 8 and ts[:8].isdigit() else None
        records: dict[str, SourceRecord] = {}
        for model_name, item in data["results"].items():
            if not isinstance(item, dict):
                continue
            vals: list[float] = []
            for bench in _OPENVLM_DEFAULT_BENCH:
                if bench == "MMBench_V11":
                    en = item.get("MMBench_TEST_EN_V11")
                    cn = item.get("MMBench_TEST_CN_V11")
                    en_v = _float(en.get("Overall")) if isinstance(en, dict) else None
                    cn_v = _float(cn.get("Overall")) if isinstance(cn, dict) else None
                    if en_v is not None and cn_v is not None:
                        vals.append((en_v + cn_v) / 2.0)
                elif bench == "OCRBench":
                    ocr = item.get("OCRBench")
                    ocr_v = _float(ocr.get("Final Score")) if isinstance(ocr, dict) else None
                    if ocr_v is not None:
                        vals.append(ocr_v / 10.0 if ocr_v > 100.0 else ocr_v)
                else:
                    sub = item.get(bench)
                    v = _float(sub.get("Overall")) if isinstance(sub, dict) else None
                    if v is not None:
                        vals.append(v)
            if not vals:
                continue
            key = slugify(str(model_name))
            if not key:
                continue
            records[key] = SourceRecord(
                key=key,
                name=str(model_name),
                score=round(sum(vals) / len(vals), 4),
                board_version=version,
                raw={"n_benchmarks": len(vals)},
            )
        return records

    return _parse_json_board(
        data,
        score_keys=("average", "overall", "openvlm_score", "score"),
    )


class OpenVLMSource(_BaseSource):
    """OpenCompass OpenVLM multimodal leaderboard (``opencompass.openxlab.space/assets/OpenVLM.json``)."""

    name = "openvlm"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        data = _get_json(OPENVLM_URL)
        ts = str(data.get("time") or "") if isinstance(data, dict) else ""
        self.board_updated_at = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) >= 8 and ts[:8].isdigit() else None
        return _parse_openvlm_json(data)


def _parse_bfcl_csv(text: str) -> dict[str, SourceRecord]:
    """BFCL ``data_overall.csv``: Rank, Overall Acc (%), Model, ... The model
    cell can carry a ``(FC)``/``(Prompt)`` suffix marking the serving mode."""
    records: dict[str, SourceRecord] = {}
    for row in csv.DictReader(io.StringIO(text)):
        name = (row.get("Model") or "").strip()
        mode_m = re.search(r"\((\w+)\)$", name)
        name = re.sub(r"\s*\(\w+\)$", "", name).strip()
        score = _parse_pct(row.get("Overall Acc") or "")
        if not name or score is None:
            continue
        rec = SourceRecord(
            key=slugify(name),
            name=name,
            score=score,
            raw={"mode": mode_m.group(1) if mode_m else None, "row": dict(row)},
        )
        records[rec.key] = rec
    return records


class BFCLSource(_BaseSource):
    """Berkeley Function-Calling Leaderboard overall board — the site's JS
    fetches ``data_overall.csv`` (traced in index_main.js, verified 2026-10-07)."""

    name = "bfcl"
    ttl_seconds = DAY

    def _fetch(self) -> dict[str, SourceRecord]:
        text = _get_bytes(BFCL_CSV_URL).decode("utf-8", errors="replace")
        return _parse_bfcl_csv(text)


class EqBenchCsvSource(_BaseSource):
    """EQ-Bench leaderboard whose data ships as a CSV inside a backtick
    template literal in the page's JS (tables are async-built client-side;
    verified 2026-10-07: ``leaderboardDataCreativeWritingV3`` in
    creative_writing.js, ``leaderboardDataLongformV3`` in
    creative_writing_longform.js). Leading ``*`` on model names is a legacy
    marker — slugify drops it."""

    ttl_seconds = WEEK

    def __init__(
        self,
        name: str,
        js_url: str,
        var_name: str,
        score_field: str,
        *,
        name_cols: tuple[str, ...] = ("model_name",),
    ) -> None:
        super().__init__()
        self.name = name
        self.js_url = js_url
        self.var_name = var_name
        self.score_field = score_field
        self.name_cols = name_cols

    def _fetch(self) -> dict[str, SourceRecord]:
        js = _get_bytes(self.js_url).decode("utf-8", errors="replace")
        m = re.search(re.escape(self.var_name) + r"\s*=\s*`(.*?)`", js, re.S)
        if not m:
            return {}
        # the template literal opens with blank lines (and may carry CRLF)
        # before the CSV header — strip before handing to the CSV parser
        return _parse_csv_records(m.group(1).strip(), name_cols=self.name_cols, score_cols=(self.score_field,))


class EqBench4Source(_BaseSource):
    """EQ-Bench 4 (multi-turn emotional/social intelligence Elo): data ships as
    ``const EQBENCH4_DATA = {json}`` in eqbench4/eqbench4_data.js; per-model
    ``elo`` with bootstrap ``ci_low``/``ci_high``."""

    name = "eqbench4"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        js = _get_bytes(EQBENCH4_DATA_URL).decode("utf-8", errors="replace")
        start = js.find("{")
        end = js.rfind("}")
        if start < 0 or end <= start:
            return {}
        data = json.loads(js[start : end + 1])
        records: dict[str, SourceRecord] = {}
        for row in data.get("models") or []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("model") or row.get("slug") or "").strip()
            score = _float(row.get("elo"))
            if not name or score is None:
                continue
            lo, hi = _float(row.get("ci_low")), _float(row.get("ci_high"))
            records[slugify(name)] = SourceRecord(
                key=slugify(name),
                name=name,
                score=score,
                score_ci=(hi - lo) / 2 if lo is not None and hi is not None else None,
                board_version=str(data.get("generated_at") or "")[:10] or None,
                raw=dict(row),
            )
        return records


def _parse_manga_bench_table(html: str, score_col: int) -> dict[str, SourceRecord]:
    """MangaVQA project-site results table -> one board's scores.

    The static page carries a single results table per section:
    ``Method | MangaOCR Hmean (%) | MangaVQA LLM (/10.0)``. ``score_col``
    picks the benchmark column (1 = MangaOCR Hmean, 2 = MangaVQA score);
    rows without a parseable float there are skipped. The dataset-count
    table (``Count Type | Total | ...``) is excluded by its header so its
    row counts can never leak in as scores. Method names are vendor-less
    display names (``GPT-4o``, ``MangaLMM (Ours)``) — the join layer's
    normalized matching handles the OR slug mapping.
    """
    records: dict[str, SourceRecord] = {}
    for table_m in re.finditer(r"<table.*?</table>", html, re.S):
        first_tr = re.search(r"<tr[^>]*>(.*?)</tr>", table_m.group(0), re.S)
        if not first_tr:
            continue
        head = [
            _strip_tags(c).strip().lower() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", first_tr.group(1), re.S)
        ]
        if not head or head[0] != "method":
            continue
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table_m.group(0), re.S):
            cells = [_strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
            if len(cells) <= score_col or not cells[0].strip():
                continue
            name = re.sub(r"\s*\(Ours\)\s*$", "", cells[0]).strip()
            score = _parse_pct(cells[score_col])
            if score is None or not name or name.lower() in ("method",):
                continue
            records[slugify(name)] = SourceRecord(
                key=slugify(name),
                name=name,
                score=score,
                board_version="2026",
                raw={"cells": cells},
            )
    return records


class MangaBenchSource(_BaseSource):
    """Manga109-org project-site board (research §2.5): the MangaVQA/MangaOCR
    results table on the static GitHub Pages site, one fetcher per benchmark
    column — ``manga109_v2026`` (MangaOCR Hmean % on Manga109-derived text
    tasks) and ``mangavqa`` (MangaVQA LLM score, 0-10 scale as published).
    Scan-only: no dataset download, no login, no paid calls."""

    ttl_seconds = WEEK

    def __init__(self, name: str, score_col: int) -> None:
        super().__init__()
        self.name = name
        self.score_col = score_col

    def _fetch(self) -> dict[str, SourceRecord]:
        html = _get_bytes(MANGA_BENCH_URL).decode("utf-8", errors="replace")
        records = _parse_manga_bench_table(html, self.score_col)
        if not records:
            self.missing_reason = "manga_bench_table_empty"
        return records


def _parse_bridge_blob(data: dict[str, Any]) -> dict[str, float]:
    """BRIDGE leaderboard JSON: column dicts keyed by model index; score =
    ``Average Performance`` (0-100)."""
    names = data.get("Model") or {}
    avg = data.get("Average Performance") or {}
    out: dict[str, float] = {}
    for idx, name in names.items():
        score = _float(avg.get(idx))
        if score is None or not str(name).strip():
            continue
        out[slugify(str(name))] = score
    return out


class BridgeSource(_BaseSource):
    """BRIDGE multilingual clinical leaderboard (HF space
    YLab-Open/BRIDGE-Medical-Leaderboard — research §2.6): per-mode
    ``leaderboards/<mode>_leaderboard.json``. Score = mean ``Average
    Performance`` across the eval modes that list the model."""

    name = "bridge"
    ttl_seconds = WEEK

    def __init__(self, modes: tuple[str, ...] = BRIDGE_MODES) -> None:
        super().__init__()
        self.modes = modes

    def _fetch(self) -> dict[str, SourceRecord]:
        per_model: dict[str, dict[str, float]] = {}
        for mode in self.modes:
            try:
                data = _get_json(BRIDGE_LEADERBOARD_URL.format(mode=mode))
            except Exception as exc:  # a missing mode file must not kill the rest
                logger.info("model_selection bridge mode unavailable: mode=%s error=%s", mode, exc)
                continue
            if not isinstance(data, dict):
                continue
            for slug, score in _parse_bridge_blob(data).items():
                per_model.setdefault(slug, {})[mode] = score
        records: dict[str, SourceRecord] = {}
        for slug, modes in per_model.items():
            vals = list(modes.values())
            records[slug] = SourceRecord(key=slug, name=slug, score=sum(vals) / len(vals), raw={"modes": modes})
        return records


class GaiaSource(_BaseSource):
    """GAIA assistant benchmark board via the public results dataset
    ``gaia-benchmark/results_public`` (the leaderboard space reads the same;
    research §2.9). Rows are per-run; a model keeps its best score (0-1)."""

    name = "gaia"
    ttl_seconds = WEEK

    def _fetch(self) -> dict[str, SourceRecord]:
        rows = _read_parquet_rows(_get_bytes(GAIA_RESULTS_URL))
        best: dict[str, tuple[float, SourceRecord]] = {}
        for row in rows:
            name = str(row.get("model") or "").strip()
            score = _float(row.get("score"))
            if not name or score is None:
                continue
            rec = SourceRecord(
                key=slugify(name),
                name=name,
                score=score,
                board_version=str(row.get("date")) if row.get("date") else None,
                raw=dict(row),
            )
            prev = best.get(rec.key)
            if prev is None or score > prev[0]:
                best[rec.key] = (score, rec)
        return {key: rec for key, (_, rec) in best.items()}


class AaCapabilitySource(_BaseSource):
    """AA Capability Index (e.g. Healthcare & Medical) via the Data API free
    tier (same ``/free`` list endpoint as ``artificial_analysis``).

    Key comes from ``AA_API_KEY`` at fetch time; absent key -> ``{}`` with
    ``missing_reason=aa_api_key_required`` (recorded missing, never silent).
    Field names per the AA data-api docs (verified 2026-10-07/08):
    ``artificial_analysis_<capability>_index`` — present on free-tier rows
    for the models that have the capability measured (2026-10-08: 52 agentic
    / 23 healthcare of 200 rows); ``_version`` fields are absent on free
    rows, so ``board_version`` stays None and the version guard ignores them.
    """

    ttl_seconds = DAY

    def __init__(self, name: str, capability: str, api_key: str | None = None) -> None:
        super().__init__()
        self.name = name
        self.capability = capability
        self._api_key = api_key

    def _fetch(self) -> dict[str, SourceRecord]:
        api_key = self._api_key or os.environ.get("AA_API_KEY")
        if not api_key:
            self.missing_reason = "aa_api_key_required"
            return {}
        data = _get_json(AA_MODELS_URL, headers={"x-api-key": api_key})
        rows = data.get("data") if isinstance(data, dict) else data
        field = f"artificial_analysis_{self.capability}_index"
        records: dict[str, SourceRecord] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            evals = row.get("evaluations") if isinstance(row.get("evaluations"), dict) else row
            score = _float(evals.get(field))
            if score is None:
                continue  # capability indexes are null for models missing any sub-evaluation
            name = row.get("name") or row.get("slug") or ""
            slug = row.get("slug") or slugify(name)
            if not slug:
                continue
            version = evals.get(f"{field}_version") or evals.get("artificial_analysis_index_version")
            records[slug] = SourceRecord(
                key=slugify(slug),
                name=name or slug,
                score=score,
                board_version=str(version) if version else None,
                raw=row,
            )
        return records


class InHouseAnchorSource(_BaseSource):
    """In-house eval anchor set (aiora_triage_eval) — self-run anchor per the
    wave6 research, NOT a scraped board. Reads ``<root>/<name>.json``::

        {"updated_at": "...", "records": [{"key": "...", "name": "...",
         "score": 0-100, "score_ci": optional, "board_version": optional}]}

    Absent file -> ``{}`` with ``missing_reason=in_house_anchor_not_published``
    (a recorded gap in the snapshot, not an error, not silent). Root defaults
    to ``data/anchors`` (override: ``HULL_ANCHOR_ROOT`` env or ``root=`` arg).
    """

    ttl_seconds = DAY

    def __init__(self, name: str, root: Path | str | None = None) -> None:
        super().__init__()
        self.name = name
        self.anchor_root = Path(root) if root else Path(os.environ.get("HULL_ANCHOR_ROOT", "data/anchors"))

    @property
    def path(self) -> Path:
        return self.anchor_root / f"{self.name}.json"

    def _fetch(self) -> dict[str, SourceRecord]:
        try:
            blob = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.missing_reason = "in_house_anchor_not_published"
            return {}
        except (OSError, ValueError) as exc:
            self.missing_reason = f"anchor_unreadable: {exc}"
            return {}
        rows = blob.get("records") if isinstance(blob, dict) else None
        if not isinstance(rows, list):
            self.missing_reason = "anchor_schema_invalid"
            return {}
        records: dict[str, SourceRecord] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = str(row.get("key") or "").strip()
            score = _float(row.get("score"))
            if not key or score is None:
                continue
            records[key] = SourceRecord(
                key=key,
                name=str(row.get("name") or key),
                score=score,
                score_ci=_float(row.get("score_ci")),
                board_version=str(row.get("board_version")) if row.get("board_version") else None,
                raw=dict(row),
            )
        if not records:
            self.missing_reason = "anchor_records_empty"
        return records


def fetch_endpoint_stats(or_slug: str) -> dict[str, Any]:
    """GET /api/v1/models/{slug}/endpoints — uptime/latency/zdr per provider.

    Used by ``enrich_uptime`` after shortlisting (1 request/model instead of a
    full sweep). Fail-open: error -> {}.
    """
    try:
        data = _get_json(OR_ENDPOINTS_URL.format(slug=or_slug))
    except Exception as exc:
        logger.warning("model_selection endpoints failed: slug=%s error=%s", or_slug, exc)
        return {}
    raw_rows = data.get("data") if isinstance(data, dict) else data
    # Live shape: ``data`` is a dict carrying ``endpoints``; legacy shape: a bare list.
    rows = raw_rows.get("endpoints") if isinstance(raw_rows, dict) else raw_rows
    uptimes: list[float] = []
    zdr = False
    latency: float | None = None
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        u = _float(row.get("uptime_last_1d"))
        if u is not None:
            uptimes.append(u)
        tag = str(row.get("tag") or "")
        if "zdr" in tag.lower():
            zdr = True
        lat = _float(row.get("latency_last_30m"))
        if lat is not None:
            latency = lat if latency is None else min(latency, lat)
    return {
        "uptime_1d": max(uptimes) if uptimes else None,
        "zdr_available": zdr,
        "latency_30m": latency,
    }


# Default registry. Every source name declared in a TaskProfile resolves here
# (live fetcher, InHouseAnchorSource, or UnimplementedSource recording an
# honestly-probed gap) — nothing silently skipped. Consumers may still supply
# plugin sources via ``candidates(..., sources={...})`` overrides.
SOURCE_REGISTRY: dict[str, Source] = {
    "openrouter_models": OpenRouterModelsSource(),
    "neon_gateway_models": NeonGatewayModelsSource(),
    "fastretrieval_local": FastRetrievalLocalSource(),
    "artificial_analysis": ArtificialAnalysisSource(),
    "arena": ArenaSource("arena", subset="text_style_control", category="overall"),
    "arena_non_english": ArenaSource("arena_non_english", subset="text_style_control", category="non_english"),
    "arena_creative_writing": ArenaSource(
        "arena_creative_writing", subset="text_style_control", category="creative_writing"
    ),
    "arena_if": ArenaSource("arena_if", subset="text_style_control", category="instruction_following"),
    "arena_healthcare": ArenaSource(
        "arena_healthcare", subset="text_style_control", category="industry_medicine_and_healthcare"
    ),
    "arena_factuality": ArenaSource("arena_factuality", subset="text_factuality", category="overall"),
    "arena_vision": ArenaSource("arena_vision", subset="vision_style_control", category="overall"),
    "arena_vision_ocr": ArenaSource("arena_vision_ocr", subset="vision_style_control", category="ocr"),
    "arena_document": ArenaSource("arena_document", subset="document_style_control", category="overall"),
    "ugi": UGISource(),
    "ugi_willingness": UGIWillingnessSource(),
    "speechmap": SpeechMapSource(),
    "mteb_classification": MtebClassificationSource(),
    "mteb_retrieval": MtebRetrievalSource(),
    "mteb_sts": MtebStsSource(),
    "mteb_reranking": MtebRerankingSource(),
    # vals.ai boards (static Astro tables, Accuracy% parser fixed 2026-12-25)
    "vals_index": ValsSource("vals_index", "vals_index"),
    "vals_medscribe": ValsSource("vals_medscribe", "medscribe"),
    "vals_medcode": ValsSource("vals_medcode", "medcode"),
    "vals_multimodal_index": ValsSource("vals_multimodal_index", "vals_multimodal_index"),
    "vals_terminal_bench": ValsSource("vals_terminal_bench", "terminal-bench-4-1"),
    "vals_swebench": ValsSource("vals_swebench", "swebench"),
    "vals_cua_bench": ValsSource("vals_cua_bench", "cua_bench"),
    "vals_legal_bench": ValsSource("vals_legal_bench", "legal_bench"),
    # meta-aggregator (markdown alternate, research §1)
    "benchlm": BenchLMSource(),
    # agentic (research §2.9)
    "tau2_bench_or": Tau2BenchORSource(),
    "bfcl": BFCLSource(),
    "gaia": GaiaSource(),
    # Artificial Analysis stopped publishing the Agentic Index; the name stays
    # registered so the permissive profile still resolves it and every
    # snapshot records the gap.
    "aa_agentic_index": UnimplementedSource(
        "aa_agentic_index",
        "Artificial Analysis no longer publishes an Agentic Index: the Data API reference marks "
        "artificial_analysis_agentic_index on GET /api/v2/language/models/free deprecated and always null, "
        "and Intelligence Index v5.0 (October 2026) renamed the Agents category to Knowledge Work "
        "(probed 2026-11-20)",
    ),
    # healthcare/medical (11/2026; medhelm discontinued & removed)
    "aa_healthcare_index": AaCapabilitySource("aa_healthcare_index", "healthcare_and_medical"),
    "healthbench": LLMStatsSource("healthbench", "healthbench"),
    "vectara_hhem": VectaraHHEMSource(),
    "medarena": UnimplementedSource(
        "medarena",
        "clinician-voted board requires Doximity sign-in; no public leaderboard "
        "endpoint found (probed 2026-10-07: JS-only shell, no data table)",
    ),
    # The Open Medical LLM board is frozen and none of its models is served by
    # OpenRouter today, so every fetch joined nothing (zero_join). The name
    # stays registered so healthcare-advice still resolves it and every
    # snapshot records the gap.
    "open_medical_llm": UnimplementedSource(
        "open_medical_llm",
        "no model on the Open Medical LLM board is servable on OpenRouter: openlifescienceai/results "
        "(last commit 2025-01-29) holds 185 models keyed by config.model_name; none of its 180 open "
        "checkpoints joins the OR catalog, and the paper-reported rows have no live OR route: GPT-4 "
        "(arXiv 2303.13375, March 2023) is the gpt-4-0314 snapshot whose route openai/gpt-4-0314 is "
        "delisted, openai/gpt-3.5-turbo-1106 is delisted, and Gemini-1.0, Med-PaLM 2 and Flan-PaLM have "
        "no route (probed 2026-11-20)",
    ),
    "bridge": BridgeSource(),
    # vision/instruction-following specialized boards (llm-stats)
    "ocrbench": LLMStatsSource("ocrbench", "ocrbench"),
    "mmmu_pro": LLMStatsSource("mmmu_pro", "mmmu-pro"),
    "ifbench": LLMStatsSource("ifbench", "ifbench"),
    # story-gen / EQ-Bench suite (research §2.2)
    "eqbench_creative_v3": EqBenchCsvSource(
        "eqbench_creative_v3",
        "https://eqbench.com/creative_writing.js",
        "leaderboardDataCreativeWritingV3",
        "elo_score",
    ),
    "eqbench_longform": EqBenchCsvSource(
        "eqbench_longform",
        "https://eqbench.com/creative_writing_longform.js",
        "leaderboardDataLongformV3",
        "overall_score_100",
    ),
    "eqbench4": EqBench4Source(),
    # translation (research §2.1, boards-v2 2026-10-09): WMT24++ stays labeled
    # self-reported; WMT25 General MT preliminary ranking is the annual
    # closed-inclusive anchor. flores_speakleash was REMOVED (stale 9 months —
    # space SLEEPING since 2026-01-13; research verdict "optional or drop").
    "wmt24pp": LLMStatsSource("wmt24pp", "wmt24++"),
    "wmt25_gmtr": Wmt25GmtrSource(),
    # boards-v2 (2026-10-09): closed-inclusive embed/rerank boards, the
    # LMArena agent arena, and OR real-world usage. Join names for these
    # boards are versioned in board_aliases.py; unmapped rows are reported,
    # never guessed.
    "agentset_elo": AgentSetEmbedSource(),
    "agentset_rerank": AgentSetRerankSource(),
    "arena_agent": ArenaAgentSource(),
    # 11/2026 leaderboards across lm_general, decision, embed, rerank, vision, agentic
    "aa_decision_index_v2_1": AaDecisionIndexV21Source(),
    "s1mb": S1MBSource(),
    "system_one_bench": SystemOneBenchSource(),
    "rteb_holdout": RtebHoldoutSource(),
    "rteb_health_v1": MtebBackendBenchmarkSource(
        "rteb_health_v1", RTEB_HEALTH_V1_URL, default_version="v1", prefer_private=True
    ),
    "beir": MtebBackendBenchmarkSource("beir", BEIR_URL),
    "mteb_v2": MtebV2Source(),
    "vidore_v3": ViDoReV3Source(),
    "mteb_v2_crossencoder": MtebV2CrossEncoderSource(),
    "air_bench": UnimplementedSource(
        "air_bench",
        "AIR-Bench/leaderboard Space exposes no public aggregated JSON/CSV endpoint (/gradio_api/info 404); "
        "its backing HF dataset AIR-Bench/eval_results stores 442 nested per-submission JSONs frozen at "
        "AIR-Bench_24.05 with only 2024 open checkpoints and zero OpenRouter rerank routes (probed 2026-12-01)",
    ),
    "epoch_eci": EpochECISource(),
    "livebench_v2": LiveBenchV2Source(),
    "scale_seal": ScaleSealSource(),
    "openvlm": OpenVLMSource(),
    "livebench_v2_agentic": LiveBenchV2AgenticSource(),
    "scale_agentic": ScaleAgenticSource(),
    # OR real-world usage (not a quality board): candidates() folds it into
    # ModelCandidate.or_task_spend_share — quadrant tie-break ONLY. Primary
    # feed needs OPENROUTER_API_KEY; the public frontend supplement is
    # undocumented and fail-open. Absent both -> recorded missing.
    "or_usage": OrUsageSource(),
    # translation/manga specialized boards (public, scan-only; 2026-10-08):
    # Manga109-derived OCR + MangaVQA via the manga109 org project site.
    "manga109_v2026": MangaBenchSource("manga109_v2026", score_col=1),  # MangaOCR Hmean %
    "mangavqa": MangaBenchSource("mangavqa", score_col=2),  # MangaVQA LLM score (/10)
    # in-house anchor sets (research §2.5/§2.8: self-run, not scraped boards)
    "aiora_triage_eval": InHouseAnchorSource("aiora_triage_eval"),
    # decision profile (2026-10-09): jevals decision board (CC-BY-4.0, frozen
    # dated releases; join names versioned in board_aliases) + eqbench
    # Judgemark V4 — a creative-writing JUDGING domain proxy that may only
    # corroborate, never single-handedly rank a decision model (see TASKS).
    "jevals": JevalsSource(),
    # JevBench (2026-10-09): the independent second decision board —
    # native-decision models with rows on BOTH jevals and jevbench now reach
    # strong evidence under the >=2-boards rule (Mercury Decide, Jev 1.13).
    "jevbench": JevbenchSource(),
    # Jev Decision Index (2026-10-09, user-named): reference board for
    # open-weight Jev repros; thin after the OR-servable filter (4 survivors)
    # by design — still a live independent signal for those rows.
    "jev_decision_index": JevDecisionIndexSource(),
    "judgemark_v4": EqBenchCsvSource(
        "judgemark_v4",
        "https://eqbench.com/judgemark-v4.js",
        "leaderboardDataJudgemarkV4",
        "score",
        name_cols=("model",),
    ),
}
