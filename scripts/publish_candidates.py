"""Weekly model-candidates snapshot publisher (public boards, scan-only).

Runs hull_core.model_selection.candidates() for every profile in TASKS and
writes data/model-candidates.json (schema_version 1, ``source_status`` added
additively).

Scope guarantees:
- Public leaderboards + the OpenRouter catalog only. No evals, no secrets,
  no paid calls (AA_API_KEY is required for the AA free-tier endpoints;
  absent key -> the AA sources are recorded ``missing`` with
  ``aa_api_key_required``, never silent, never faked).
- Embedding/rerank picks are OR-servable (2026-10-08 directive): the scan
  merges OR's embeddings/rerank catalog segments with the MTEB boards.
  Rerank rows stay weak-evidence (single public board; OR bills reranks per
  request, so no per-token price axis); consumers keep that cell locally
  managed.

Consumer stacks (crg/wet/mnemo model-sync workflows) pull this file's raw
URL and propose per-task model config pins through label-gated PRs / sticky
issues. Model defaults in code stay empty and fail-closed everywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "core-py" / "src"))

from hull_core.model_selection import TASKS, FileCache, candidates, get_task

TOP_N = 10
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "model-candidates.json"
REQUIRED_PRODUCTION_PROFILES: tuple[str, ...] = tuple(sorted(TASKS))
FIELDS = (
    "or_slug",
    "provider",
    "name",
    "openrouter_slug",
    "canonical_slug",
    "quality",
    "quality_ci",
    "cost_1m_blended",
    "effective_cash_cost_1m",
    "task_cost_multiplier",
    "task_cost_source",
    "task_cost_1m",
    "effective_task_cost_1m",
    "context",
    "pareto_rank",
    "rank_distance",
    "scores",
    "evidence",
    "weak_evidence",
    "modalities",
    "supported_parameters",
    "or_task_spend_share",  # boards-v2: OR usage share (quadrant tie-break only)
)


def _row(candidate: object) -> dict:
    data: dict = {}
    for field in FIELDS:
        value = getattr(candidate, field)
        if isinstance(value, tuple):
            value = list(value)
        data[field] = value
    return data


def _fill_unscanned_profiles(
    tasks: dict[str, dict],
    source_status: dict[str, dict],
    now: str,
) -> None:
    """Record sources a profile never attempted because its OR backbone was
    empty (the scan returns before touching sources) — honest bookkeeping
    instead of a silent gap in ``source_status``."""
    for name, block in tasks.items():
        if not block.get("or_backbone_empty"):
            continue
        profile = get_task(name)
        for src in (*profile.specialized_sources, *profile.aggregate_sources, *profile.usage_sources):
            if src not in source_status:
                source_status[src] = {
                    "status": "missing",
                    "fetched_at": now,
                    "row_count": 0,
                    "reason": "or_backbone_empty_profile_not_scanned",
                }


def _active_catalog_backbones(source_status: dict[str, dict[str, Any]]) -> list[str]:
    """Resolve active catalog backbones that must return >0 models under strict health."""
    backbones = ["openrouter_models"]
    neon_configured = bool(
        os.environ.get("HULL_NEON_AI_GATEWAY_BASE_URL") or os.environ.get("NEON_AI_GATEWAY_BASE_URL")
    )
    if neon_configured or "neon_gateway_models" in source_status:
        backbones.append("neon_gateway_models")
    if "fastretrieval_local" in source_status:
        backbones.append("fastretrieval_local")
    return backbones


def check_strict_health(
    tasks: dict[str, dict[str, Any]],
    source_status: dict[str, dict[str, Any]],
    *,
    required_profiles: Sequence[str] | None = None,
    active_backbones: Sequence[str] | None = None,
) -> list[str]:
    """Return human-readable health violations (empty list = healthy).

    Fails loud when:
    1. Any active catalog backbone returned 0 models (or is absent from ``source_status``).
    2. Any required production profile has 0 valid candidates.
    """
    failures: list[str] = []
    backbones = list(active_backbones) if active_backbones is not None else _active_catalog_backbones(source_status)
    for backbone in backbones:
        entry = source_status.get(backbone)
        row_count = int(entry.get("row_count") or 0) if isinstance(entry, dict) else 0
        if entry is None or row_count <= 0:
            status = entry.get("status") if isinstance(entry, dict) else "absent"
            reason = entry.get("reason") if isinstance(entry, dict) else "not_fetched"
            failures.append(
                f"active catalog backbone {backbone!r} returned 0 models (status={status}, reason={reason})"
            )
    profiles = list(required_profiles) if required_profiles is not None else list(REQUIRED_PRODUCTION_PROFILES)
    for profile in profiles:
        block = tasks.get(profile)
        cands = block.get("candidates") if isinstance(block, dict) else None
        if not isinstance(block, dict) or block.get("or_backbone_empty") or not cands:
            failures.append(f"required production profile {profile!r} has 0 valid candidates")
    return failures


def _load_provider_credits(raw_json: str | None) -> dict[str, dict[str, Any]] | None:
    text = raw_json if raw_json is not None else os.environ.get("HULL_PROVIDER_CREDITS_JSON")
    if not text:
        return None
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("provider_credits JSON must be a mapping")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output path (default: data/model-candidates.json; PREVIEW runs point this at a temp dir)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="bypass the per-source file cache and refetch every board",
    )
    parser.add_argument(
        "--strict-health",
        action="store_true",
        help="exit non-zero if any active catalog backbone returns 0 models or any required profile has 0 candidates",
    )
    parser.add_argument(
        "--provider-credits-json",
        type=str,
        default=None,
        help="optional JSON map of provider credit balances (or set HULL_PROVIDER_CREDITS_JSON)",
    )
    parser.add_argument(
        "--include-local",
        action="store_true",
        default=False,
        help="include local ONNX models (fastretrieval_local) alongside cloud catalogs (default: False / cloud mode)",
    )
    args = parser.parse_args(argv)

    provider_credits = _load_provider_credits(args.provider_credits_json)
    tasks: dict[str, dict] = {}
    source_status: dict[str, dict] = {}
    cache = FileCache(Path(os.environ.get("HULL_SNAPSHOT_CACHE", Path.home() / ".cache" / "hull" / "model_selection")))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    for name in sorted(TASKS):
        ranked = candidates(
            name,
            cache=cache,
            refresh=args.refresh,
            status_out=source_status,
            provider_credits=provider_credits,
            include_local=args.include_local,
        )
        tasks[name] = {
            "or_backbone_empty": not ranked,
            "candidates": [_row(c) for c in ranked[:TOP_N]],
        }
    _fill_unscanned_profiles(tasks, source_status, now)

    snapshot = {
        "schema_version": 1,
        "generated_at": now,
        "generator": (
            "hull_core.model_selection.candidates() — public boards + multi-provider "
            "catalog, scan-only (no eval, no paid calls, no human-managed fields)"
        ),
        "top_n": TOP_N,
        # Additive block (schema_version stays 1): per-source health of this run.
        "source_status": dict(sorted(source_status.items())),
        "tasks": tasks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows = sum(t["candidates"].__len__() for t in tasks.values())
    degraded = sorted(
        n for n, s in source_status.items() if s.get("status") not in ("ok", "optional") and not s.get("optional")
    )
    optional_skipped = sorted(n for n, s in source_status.items() if s.get("status") == "optional" or s.get("optional"))
    print(f"wrote {args.out}: {rows} rows across {len(tasks)} task profiles")
    if optional_skipped:
        print(f"OPTIONAL SOURCES SKIPPED ({len(optional_skipped)}):")
        for n in optional_skipped:
            s = source_status[n]
            print(f"  - {n}: {s.get('status')} reason={s.get('reason')}")
    if degraded:
        print(f"DEGRADED SOURCES ({len(degraded)}):")
        for n in degraded:
            s = source_status[n]
            print(f"  - {n}: {s.get('status')} rows={s.get('row_count')} reason={s.get('reason')}")
    else:
        print("all required sources ok")
    if args.strict_health:
        failures = check_strict_health(tasks, source_status)
        if failures:
            print(f"STRICT HEALTH CHECK FAILED ({len(failures)}):", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            return 1
        print("strict health check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
