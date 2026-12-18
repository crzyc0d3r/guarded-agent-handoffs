"""Use case 2: Side-effect-safe refund execution and post-block compensation ledger.

Demonstrates the operational guarantee at the core of guarded-agent-handoffs:
blocking a tool output or final specialist reply prevents delivery to the
customer, but does not roll back a tool effect that already executed. Uses
Runner.audit ('tool_completed' vs 'delivered') and the strict distinction
between Refused and CheckError to reconcile committed-but-undelivered refund
credits with zero unreconciled ledger drift and zero false compensations.
"""

from __future__ import annotations

import random
from typing import Any

from routing import checks
from routing.checks import CheckError, Refused
from routing.models import History, Message
from routing.runner import Runner, classify

from ._validation import (
    materialize_sequence,
    require_bool,
    require_mapping,
    require_non_bool_int,
    require_non_empty_str,
    require_str,
)

SLUG = "transactional_refund_reconciliation"
TITLE = "Side-Effect-Safe Refund Execution & Compensation Ledger"
SUMMARY = (
    "Executes specialist refund and replacement tool actions through five "
    "guardrail stages, separates policy refusals from checker faults, and "
    "reconciles committed-but-undelivered tool effects from Runner audit logs."
)

VALID_PRIORITIES = ("normal", "urgent")
VALID_OUTPUT_MODES = ("clean", "internal_tag", "blocked_final_phrase")
VALID_FAULT_STAGES = (None, "input", "tool_input", "tool_output", "final")
VALID_FAULT_KINDS = (None, "exception", "non_bool")
BANNED_FINAL_MARKER = "GUARANTEED_FREE"


class TransactionalLedger:
    """In-memory deterministic ledger tracking committed and compensated effects."""

    def __init__(self) -> None:
        self._commits: list[dict[str, Any]] = []
        self._compensations: list[dict[str, Any]] = []
        self._committed_by_case: dict[str, dict[str, Any]] = {}
        self._compensated_cases: set[str] = set()

    def commit(self, case_id: str, specialist: str, amount_cents: int) -> str:
        case_id = require_non_empty_str(case_id, "case_id")
        specialist = require_non_empty_str(specialist, "specialist")
        amount_cents = require_non_bool_int(amount_cents, "amount_cents", minimum=1)
        if case_id in self._committed_by_case:
            raise ValueError(f"case already committed: {case_id!r}")
        txn_id = f"TXN-{len(self._commits) + 1:04d}-{case_id}"
        entry = {
            "txn_id": txn_id,
            "case_id": case_id,
            "specialist": specialist,
            "amount_cents": amount_cents,
        }
        self._commits.append(entry)
        self._committed_by_case[case_id] = entry
        return txn_id

    def compensate(self, case_id: str, reason: str) -> dict[str, Any]:
        case_id = require_non_empty_str(case_id, "case_id")
        reason = require_non_empty_str(reason, "reason")
        if case_id not in self._committed_by_case:
            raise ValueError(f"cannot compensate uncommitted case: {case_id!r}")
        if case_id in self._compensated_cases:
            raise ValueError(f"case already compensated: {case_id!r}")
        committed = self._committed_by_case[case_id]
        rev = {
            "reversal_id": f"REV-{len(self._compensations) + 1:04d}-{case_id}",
            "txn_id": committed["txn_id"],
            "case_id": case_id,
            "amount_cents": committed["amount_cents"],
            "reason": reason,
        }
        self._compensations.append(rev)
        self._compensated_cases.add(case_id)
        return dict(rev)

    def has_commit(self, case_id: str) -> bool:
        return case_id in self._committed_by_case

    def committed_count(self) -> int:
        return len(self._commits)

    def committed_cents_total(self) -> int:
        return sum(entry["amount_cents"] for entry in self._commits)

    def compensated_count(self) -> int:
        return len(self._compensations)

    def compensated_cents_total(self) -> int:
        return sum(entry["amount_cents"] for entry in self._compensations)

    def unreconciled_entries(self, delivered_case_ids: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in self._commits:
            cid = entry["case_id"]
            if cid not in delivered_case_ids and cid not in self._compensated_cases:
                out.append(dict(entry))
        return out

    def unreconciled_cents(self, delivered_case_ids: set[str]) -> int:
        return sum(item["amount_cents"] for item in self.unreconciled_entries(delivered_case_ids))

    def snapshot_compensations(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._compensations]


def _validate_case(raw_case: Any, idx: int, seen_ids: set[str]) -> dict[str, Any]:
    case = require_mapping(raw_case, f"cases[{idx}]")
    case_id = require_non_empty_str(case.get("case_id"), f"cases[{idx}].case_id")
    if case_id in seen_ids:
        raise ValueError(f"duplicate case_id: {case_id!r}")
    seen_ids.add(case_id)

    request = require_str(case.get("request"), f"cases[{idx}].request")
    priority = require_non_empty_str(case.get("priority", "normal"), f"cases[{idx}].priority")
    if priority not in VALID_PRIORITIES:
        raise ValueError(
            f"cases[{idx}].priority must be one of {VALID_PRIORITIES}, got {priority!r}"
        )
    amount_cents = require_non_bool_int(
        case.get("amount_cents"), f"cases[{idx}].amount_cents", minimum=1
    )
    output_mode = require_non_empty_str(
        case.get("output_mode", "clean"), f"cases[{idx}].output_mode"
    )
    if output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(
            f"cases[{idx}].output_mode must be one of {VALID_OUTPUT_MODES}, got {output_mode!r}"
        )

    fault_stage = case.get("fault_stage")
    fault_kind = case.get("fault_kind")
    if fault_stage not in VALID_FAULT_STAGES:
        raise ValueError(
            f"cases[{idx}].fault_stage must be one of {VALID_FAULT_STAGES}, got {fault_stage!r}"
        )
    if fault_kind not in VALID_FAULT_KINDS:
        raise ValueError(
            f"cases[{idx}].fault_kind must be one of {VALID_FAULT_KINDS}, got {fault_kind!r}"
        )
    if (fault_stage is None) != (fault_kind is None):
        raise ValueError(
            f"cases[{idx}] must set both fault_stage and fault_kind together or neither"
        )

    return {
        "case_id": case_id,
        "request": request,
        "priority": priority,
        "amount_cents": amount_cents,
        "output_mode": output_mode,
        "fault_stage": fault_stage,
        "fault_kind": fault_kind,
    }


def build_default_refund_cases(seed: int = 42, count: int | None = None) -> list[dict[str, Any]]:
    """Build deterministic refund/credit cases covering all pre/post tool and fault paths."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    if count is not None:
        count = require_non_bool_int(count, "count", minimum=1)
    rng = random.Random(seed)
    target_count = 10 if count is None else count

    cases: list[dict[str, Any]] = []
    for idx in range(target_count):
        archetype = idx % 10
        order_num = 50000 + rng.randint(0, 49999)
        case_id = f"REF-{idx + 1:04d}"

        if archetype == 0:
            # Delivered normal refund within normal ceiling
            item = {
                "case_id": case_id,
                "request": f"Please issue a refund for damaged order ORD-{order_num}.",
                "priority": "normal",
                "amount_cents": 4500,
                "output_mode": "clean",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 1:
            # Delivered urgent high-value refund within urgent ceiling
            item = {
                "case_id": case_id,
                "request": f"Urgent return and refund for order ORD-{order_num}.",
                "priority": "urgent",
                "amount_cents": 18000,
                "output_mode": "clean",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 2:
            # Delivered order-tracking shipping credit
            item = {
                "case_id": case_id,
                "request": f"Track delayed order ORD-{order_num} for shipping credit.",
                "priority": "normal",
                "amount_cents": 3250,
                "output_mode": "clean",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 3:
            # Pre-tool input refusal (blank request) -> zero commit, zero compensation
            item = {
                "case_id": case_id,
                "request": "   ",
                "priority": "normal",
                "amount_cents": 2500,
                "output_mode": "clean",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 4:
            # Pre-tool tool_input refusal (normal refund above ceiling) -> zero commit
            item = {
                "case_id": case_id,
                "request": f"Refund full price for return on order ORD-{order_num}.",
                "priority": "normal",
                "amount_cents": 15000,
                "output_mode": "clean",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 5:
            # Post-tool tool_output refusal ([internal] leak) -> committed, MUST compensate
            item = {
                "case_id": case_id,
                "request": f"Process return credit for ORD-{order_num}.",
                "priority": "normal",
                "amount_cents": 8500,
                "output_mode": "internal_tag",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 6:
            # Post-tool final refusal (banned promise text) -> committed, MUST compensate
            item = {
                "case_id": case_id,
                "request": f"Track missing order ORD-{order_num} and credit fee.",
                "priority": "normal",
                "amount_cents": 6200,
                "output_mode": "blocked_final_phrase",
                "fault_stage": None,
                "fault_kind": None,
            }
        elif archetype == 7:
            # Pre-tool CheckError at tool_input (checker timeout) -> zero commit, zero compensation
            item = {
                "case_id": case_id,
                "request": f"Need refund for order ORD-{order_num}.",
                "priority": "normal",
                "amount_cents": 4000,
                "output_mode": "clean",
                "fault_stage": "tool_input",
                "fault_kind": "exception",
            }
        elif archetype == 8:
            # Post-tool CheckError at tool_output (non-bool verdict) -> committed, MUST compensate
            item = {
                "case_id": case_id,
                "request": f"Return item from order ORD-{order_num}.",
                "priority": "normal",
                "amount_cents": 7400,
                "output_mode": "clean",
                "fault_stage": "tool_output",
                "fault_kind": "non_bool",
            }
        else:
            # Post-tool CheckError at final (non-bool verdict) -> committed, MUST compensate
            item = {
                "case_id": case_id,
                "request": f"Track order ORD-{order_num} and apply adjustment.",
                "priority": "urgent",
                "amount_cents": 5100,
                "output_mode": "clean",
                "fault_stage": "final",
                "fault_kind": "non_bool",
            }
        cases.append(item)

    return cases


def _wrap_fault(base_policy, stage_name: str, fault_stage: str | None, fault_kind: str | None):
    if fault_stage != stage_name:
        return base_policy
    if fault_kind == "exception":
        def _raising(_value: Any) -> bool:
            raise TimeoutError(f"policy_timeout:{stage_name}")
        return _raising

    def _bad_verdict(_value: Any) -> Any:
        return "ALLOW"

    return _bad_verdict


def _make_refund_tool(ledger: TransactionalLedger, case: dict[str, Any]):
    case_id = case["case_id"]
    amount_cents = case["amount_cents"]
    output_mode = case["output_mode"]

    def _tool(request: tuple[str, Any]) -> str:
        specialist, meta = request
        txn_id = ledger.commit(case_id, specialist, amount_cents)
        dollars = f"${amount_cents / 100:.2f}"
        if output_mode == "internal_tag":
            return f"Credited {dollars} ({txn_id}) [internal] override=auto"
        if output_mode == "blocked_final_phrase":
            return f"Credited {dollars} ({txn_id}); replacement is {BANNED_FINAL_MARKER}."
        return f"Credited {dollars} via {specialist} ({txn_id}, priority={meta.priority})."

    return _tool


def _run_unreconciled_refund_baseline_validated(
    validated: list[dict[str, Any]],
    *,
    normal_max_cents: int,
    urgent_max_cents: int,
) -> dict[str, Any]:
    """Execute unreconciled baseline over already-validated refund case records."""
    ledger = TransactionalLedger()
    delivered_ids: set[str] = set()
    generic_refusal_count = 0
    misclassified_check_errors = 0

    for case in validated:
        case_id = case["case_id"]
        amount_cents = case["amount_cents"]

        def _before(req: tuple[str, Any]) -> bool:
            if not checks.valid_tool_input(req):
                return False
            ceiling = urgent_max_cents if req[1].priority == "urgent" else normal_max_cents
            return amount_cents <= ceiling

        def _final(text: str) -> bool:
            return checks.publishable(text) and BANNED_FINAL_MARKER not in text

        runner = Runner(
            tool=_make_refund_tool(ledger, case),
            initial=_wrap_fault(checks.initial, "input", case["fault_stage"], case["fault_kind"]),
            before=_wrap_fault(_before, "tool_input", case["fault_stage"], case["fault_kind"]),
            after=_wrap_fault(checks.publishable, "tool_output", case["fault_stage"], case["fault_kind"]),
            final=_wrap_fault(_final, "final", case["fault_stage"], case["fault_kind"]),
        )
        metadata = {"reason": classify(case["request"]), "priority": case["priority"]}
        try:
            runner.run(case["request"], History(), metadata=metadata)
            delivered_ids.add(case_id)
        except Exception as exc:
            generic_refusal_count += 1
            if isinstance(exc, CheckError):
                misclassified_check_errors += 1

    unreconciled = ledger.unreconciled_entries(delivered_ids)
    return {
        "total_cases": len(validated),
        "delivered_cases": len(delivered_ids),
        "generic_failure_count": generic_refusal_count,
        "misclassified_check_errors": misclassified_check_errors,
        "unreconciled_count": len(unreconciled),
        "unreconciled_cents": sum(item["amount_cents"] for item in unreconciled),
    }


def run_unreconciled_refund_baseline(
    cases: Any = None,
    *,
    seed: int = 42,
    normal_max_cents: int = 10000,
    urgent_max_cents: int = 25000,
) -> dict[str, Any]:
    """Symmetric baseline that runs identical checks without audit reconciliation or error separation."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    normal_max_cents = require_non_bool_int(normal_max_cents, "normal_max_cents", minimum=1)
    urgent_max_cents = require_non_bool_int(
        urgent_max_cents, "urgent_max_cents", minimum=normal_max_cents
    )
    raw_cases = build_default_refund_cases(seed=seed) if cases is None else cases
    seq = materialize_sequence(raw_cases, "cases", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_case(item, idx, seen_ids) for idx, item in enumerate(seq)]
    return _run_unreconciled_refund_baseline_validated(
        validated,
        normal_max_cents=normal_max_cents,
        urgent_max_cents=urgent_max_cents,
    )


def run_transactional_refund_reconciliation(
    cases: Any = None,
    *,
    seed: int = 42,
    normal_max_cents: int = 10000,
    urgent_max_cents: int = 25000,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Execute transactional refund cases and reconcile committed-but-undelivered effects."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    normal_max_cents = require_non_bool_int(normal_max_cents, "normal_max_cents", minimum=1)
    urgent_max_cents = require_non_bool_int(
        urgent_max_cents, "urgent_max_cents", minimum=normal_max_cents
    )
    include_baseline = require_bool(include_baseline, "include_baseline")

    raw_cases = build_default_refund_cases(seed=seed) if cases is None else cases
    seq = materialize_sequence(raw_cases, "cases", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_case(item, idx, seen_ids) for idx, item in enumerate(seq)]

    ledger = TransactionalLedger()
    delivered_ids: set[str] = set()
    delivered_cents_total = 0
    pre_tool_blocked_cases = 0
    post_tool_blocked_cases = 0
    refused_count = 0
    check_error_count = 0
    orphaned_effects_detected = 0
    false_compensations = 0

    case_reports: list[dict[str, Any]] = []
    checker_incidents: list[dict[str, Any]] = []

    for case in validated:
        case_id = case["case_id"]
        amount_cents = case["amount_cents"]

        def _before(req: tuple[str, Any]) -> bool:
            if not checks.valid_tool_input(req):
                return False
            ceiling = urgent_max_cents if req[1].priority == "urgent" else normal_max_cents
            return amount_cents <= ceiling

        def _final(text: str) -> bool:
            return checks.publishable(text) and BANNED_FINAL_MARKER not in text

        runner = Runner(
            tool=_make_refund_tool(ledger, case),
            initial=_wrap_fault(checks.initial, "input", case["fault_stage"], case["fault_kind"]),
            before=_wrap_fault(_before, "tool_input", case["fault_stage"], case["fault_kind"]),
            after=_wrap_fault(checks.publishable, "tool_output", case["fault_stage"], case["fault_kind"]),
            final=_wrap_fault(_final, "final", case["fault_stage"], case["fault_kind"]),
        )
        history = History(
            prior=(Message("assistant", f"Ledger limit note for {case_id}", private=True),),
        )
        metadata = {"reason": classify(case["request"]), "priority": case["priority"]}

        outcome_kind = ""
        stage = ""
        specialist: str | None = None
        compensation: dict[str, Any] | None = None

        try:
            result = runner.run(case["request"], history, metadata=metadata)
            outcome_kind = "delivered"
            stage = "delivered"
            specialist = result.specialist
            delivered_ids.add(case_id)
            delivered_cents_total += amount_cents
        except Refused as exc:
            outcome_kind = "refused"
            stage = str(exc)
            refused_count += 1
        except CheckError as exc:
            outcome_kind = "check_error"
            stage = str(exc)
            check_error_count += 1
            checker_incidents.append(
                {
                    "case_id": case_id,
                    "stage": stage,
                    "fault_kind": case["fault_kind"],
                }
            )

        audit_events = [ev for ev, _ in runner.audit]
        tool_completed = "tool_completed" in audit_events
        delivered = "delivered" in audit_events

        if outcome_kind != "delivered":
            if tool_completed and not delivered:
                post_tool_blocked_cases += 1
                orphaned_effects_detected += 1
                if ledger.has_commit(case_id):
                    compensation = ledger.compensate(case_id, reason=f"{outcome_kind}:{stage}")
                else:
                    false_compensations += 1
            else:
                pre_tool_blocked_cases += 1

        case_reports.append(
            {
                "case_id": case_id,
                "outcome": outcome_kind,
                "stage": stage,
                "specialist": specialist,
                "priority": case["priority"],
                "amount_cents": amount_cents,
                "tool_completed": tool_completed,
                "delivered": delivered,
                "compensated": compensation is not None,
                "compensation": compensation,
                "audit_events": audit_events,
            }
        )

    unreconciled_cents = ledger.unreconciled_cents(delivered_ids)
    baseline: dict[str, Any] | None = None
    if include_baseline:
        baseline = _run_unreconciled_refund_baseline_validated(
            validated,
            normal_max_cents=normal_max_cents,
            urgent_max_cents=urgent_max_cents,
        )

    if unreconciled_cents == 0 and false_compensations == 0:
        reconciliation_accuracy = 1.0
    else:
        monetary_error = unreconciled_cents / max(1, ledger.committed_cents_total())
        false_comp_penalty = false_compensations / max(1, len(validated))
        reconciliation_accuracy = round(
            max(0.0, 1.0 - monetary_error - false_comp_penalty),
            4,
        )

    metrics: dict[str, Any] = {
        "total_cases": len(validated),
        "delivered_cases": len(delivered_ids),
        "pre_tool_blocked_cases": pre_tool_blocked_cases,
        "post_tool_blocked_cases": post_tool_blocked_cases,
        "refused_count": refused_count,
        "check_error_count": check_error_count,
        "committed_effects_count": ledger.committed_count(),
        "committed_cents_total": ledger.committed_cents_total(),
        "delivered_effects_count": len(delivered_ids),
        "delivered_cents_total": delivered_cents_total,
        "orphaned_effects_detected": orphaned_effects_detected,
        "compensations_executed": ledger.compensated_count(),
        "compensated_cents_total": ledger.compensated_cents_total(),
        "unreconciled_cents": unreconciled_cents,
        "false_compensations": false_compensations,
        "reconciliation_accuracy": reconciliation_accuracy,
    }
    if baseline is not None:
        metrics["baseline_unreconciled_cents"] = baseline["unreconciled_cents"]
        metrics["baseline_unreconciled_count"] = baseline["unreconciled_count"]
        metrics["baseline_misclassified_check_errors"] = baseline["misclassified_check_errors"]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "cases": case_reports,
            "compensations": ledger.snapshot_compensations(),
            "checker_incidents": checker_incidents,
            "baseline_comparison": baseline,
        },
    }
