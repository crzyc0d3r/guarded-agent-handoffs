"""Practical operational use cases built on guarded-agent-handoffs."""

from __future__ import annotations

from typing import Any, Callable

from ._validation import require_non_bool_int
from .hop_bounded_failover_routing import (
    SLUG as FAILOVER_SLUG,
    SUMMARY as FAILOVER_SUMMARY,
    TITLE as FAILOVER_TITLE,
    build_default_failover_scenarios,
    run_hop_bounded_failover_routing,
    run_unguarded_failover_baseline,
    validate_topology_preflight,
)
from .privacy_redacted_escalation import (
    SLUG as ESCALATION_SLUG,
    SUMMARY as ESCALATION_SUMMARY,
    TITLE as ESCALATION_TITLE,
    build_default_tickets,
    run_privacy_redacted_escalation,
    run_unguarded_escalation_baseline,
)
from .transactional_refund_reconciliation import (
    SLUG as REFUND_SLUG,
    SUMMARY as REFUND_SUMMARY,
    TITLE as REFUND_TITLE,
    TransactionalLedger,
    build_default_refund_cases,
    run_transactional_refund_reconciliation,
    run_unreconciled_refund_baseline,
)

USE_CASES: tuple[dict[str, Any], ...] = (
    {
        "slug": ESCALATION_SLUG,
        "title": ESCALATION_TITLE,
        "summary": ESCALATION_SUMMARY,
        "module": f"use_cases/{ESCALATION_SLUG}.py",
        "runner": run_privacy_redacted_escalation,
    },
    {
        "slug": REFUND_SLUG,
        "title": REFUND_TITLE,
        "summary": REFUND_SUMMARY,
        "module": f"use_cases/{REFUND_SLUG}.py",
        "runner": run_transactional_refund_reconciliation,
    },
    {
        "slug": FAILOVER_SLUG,
        "title": FAILOVER_TITLE,
        "summary": FAILOVER_SUMMARY,
        "module": f"use_cases/{FAILOVER_SLUG}.py",
        "runner": run_hop_bounded_failover_routing,
    },
)

USE_CASE_BY_SLUG: dict[str, Callable[..., dict[str, Any]]] = {
    entry["slug"]: entry["runner"] for entry in USE_CASES
}


def run_all_use_cases(seed: int = 42, slug: str | None = None) -> dict[str, Any]:
    """Execute all (or one selected) practical use cases deterministically."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    if slug is not None:
        if not isinstance(slug, str) or slug not in USE_CASE_BY_SLUG:
            valid = ", ".join(USE_CASE_BY_SLUG.keys())
            raise ValueError(f"unknown use case slug {slug!r}; choose from: {valid}")
        return {"use_cases": [USE_CASE_BY_SLUG[slug](seed=seed)]}
    return {"use_cases": [entry["runner"](seed=seed) for entry in USE_CASES]}


__all__ = [
    "TransactionalLedger",
    "USE_CASES",
    "USE_CASE_BY_SLUG",
    "build_default_failover_scenarios",
    "build_default_refund_cases",
    "build_default_tickets",
    "run_all_use_cases",
    "run_hop_bounded_failover_routing",
    "run_privacy_redacted_escalation",
    "run_transactional_refund_reconciliation",
    "run_unguarded_escalation_baseline",
    "run_unguarded_failover_baseline",
    "run_unreconciled_refund_baseline",
    "validate_topology_preflight",
]
