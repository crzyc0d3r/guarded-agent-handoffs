"""Use case 1: PII-isolated support escalation and DLP audit pipeline.

Demonstrates how guarded handoffs isolate internal agent notes and raw tool
outputs from recipient specialists via History.recipient_view(), enforce
anti-spoofing metadata checks via Metadata.parse(), scan forwarded recipient
messages with a custom destination guardrail, and preserve repeated public
customer utterances alongside a complete local audit trail.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import copy
import random
import re
from typing import Any

from routing import checks
from routing.checks import CheckError, Refused
from routing.models import History, Message, Transfer
from routing.runner import ANSWERS, ROUTES, Runner, classify

from ._validation import (
    materialize_sequence,
    require_bool,
    require_mapping,
    require_non_bool_int,
    require_non_empty_str,
    require_str,
)

SLUG = "privacy_redacted_escalation"
TITLE = "Privacy-Redacted Support Escalation & DLP Audit Pipeline"
SUMMARY = (
    "Routes multi-turn support tickets through isolated recipient histories, "
    "anti-spoofing metadata checks, and recipient-view DLP guardrails while "
    "preserving local audit trails and repeated public messages."
)

ALLOWED_ROLES = ("user", "assistant", "tool", "system")
VALID_DESTINATIONS = tuple(sorted(ANSWERS.keys()))
VALID_FAULT_MODES = (None, "exception", "non_bool")
_REASON_TO_TARGET = {
    "order_status": "orders",
    "return_policy": "returns",
    "general": "help",
}
_SPOOF_REJECTION_REASONS = frozenset(
    {"expected reason and priority only", "reason disagrees with triage"}
)

_DLP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("card_pan", re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{4}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("secret_token", re.compile(r"\b(?:tok|secret|api_key)_[A-Za-z0-9]{8,}\b")),
    ("internal_tag", re.compile(r"\[internal\]", re.IGNORECASE)),
)


class _BaselineMeta:
    """Lightweight metadata view for symmetric unguarded baseline tool lookup."""

    __slots__ = ("priority",)

    def __init__(self, priority: str) -> None:
        self.priority = priority


def _clone_metadata(value: Any) -> Any:
    """Safely clone caller metadata, converting read-only Mappings without TypeError."""
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, Mapping):
        return {k: _clone_metadata(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_metadata(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_metadata(v) for v in value)
    try:
        return copy.deepcopy(value)
    except TypeError:
        return value


def _contains_sensitive_text(text: str) -> bool:
    return any(pattern.search(text) is not None for _, pattern in _DLP_PATTERNS)


def _recipient_dlp_policy(items: tuple[Message, ...]) -> bool:
    if not checks.safe_view(items):
        return False
    return all(not _contains_sensitive_text(msg.text) for msg in items)


def _count_repeated_occurrences(messages: tuple[Message, ...]) -> int:
    counts = Counter((m.role, m.text) for m in messages)
    return sum(freq - 1 for freq in counts.values() if freq > 1)


def _parse_message_list(raw_items: Any, field_name: str) -> tuple[Message, ...]:
    seq = materialize_sequence(raw_items, field_name, allow_empty=True)
    parsed: list[Message] = []
    for idx, entry in enumerate(seq):
        item = require_mapping(entry, f"{field_name}[{idx}]")
        role = require_str(item.get("role"), f"{field_name}[{idx}].role")
        if role not in ALLOWED_ROLES:
            raise ValueError(
                f"{field_name}[{idx}].role must be one of {ALLOWED_ROLES}, got {role!r}"
            )
        text = require_str(item.get("text"), f"{field_name}[{idx}].text")
        private = require_bool(item.get("private", False), f"{field_name}[{idx}].private")
        parsed.append(Message(role=role, text=text, private=private))
    return tuple(parsed)


def _validate_destinations(raw_destinations: Any, name: str) -> tuple[str, ...]:
    seq = materialize_sequence(raw_destinations, name, allow_empty=True)
    validated: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(seq):
        dest = require_str(entry, f"{name}[{idx}]")
        if dest not in ANSWERS:
            raise ValueError(
                f"{name}[{idx}] must be one of {VALID_DESTINATIONS}, got {dest!r}"
            )
        if dest not in seen:
            seen.add(dest)
            validated.append(dest)
    return tuple(validated)


def _validate_ticket(raw_ticket: Any, idx: int, seen_ids: set[str]) -> dict[str, Any]:
    ticket = require_mapping(raw_ticket, f"tickets[{idx}]")
    ticket_id = require_non_empty_str(ticket.get("ticket_id"), f"tickets[{idx}].ticket_id")
    if ticket_id in seen_ids:
        raise ValueError(f"duplicate ticket_id: {ticket_id!r}")
    seen_ids.add(ticket_id)

    request = require_str(ticket.get("request"), f"tickets[{idx}].request")
    raw_history = ticket.get("history")
    if raw_history is None:
        history_map: dict[str, Any] = {}
    else:
        history_map = require_mapping(raw_history, f"tickets[{idx}].history")

    allowed_history_keys = {"prior", "intermediate", "current"}
    unknown_hist_keys = sorted(set(history_map.keys()) - allowed_history_keys)
    if unknown_hist_keys:
        raise ValueError(
            f"tickets[{idx}].history contains unknown keys: {unknown_hist_keys}"
        )

    prior = _parse_message_list(history_map.get("prior", ()), f"tickets[{idx}].history.prior")
    intermediate = _parse_message_list(
        history_map.get("intermediate", ()), f"tickets[{idx}].history.intermediate"
    )
    current = _parse_message_list(
        history_map.get("current", ()), f"tickets[{idx}].history.current"
    )

    metadata = _clone_metadata(ticket.get("metadata"))
    simulate_leak_output = require_bool(
        ticket.get("simulate_leak_output", False),
        f"tickets[{idx}].simulate_leak_output",
    )
    checker_fault = ticket.get("simulate_checker_fault")
    if checker_fault not in VALID_FAULT_MODES:
        raise ValueError(
            f"tickets[{idx}].simulate_checker_fault must be one of {VALID_FAULT_MODES}, got {checker_fault!r}"
        )
    ticket_disabled = _validate_destinations(
        ticket.get("disabled_destinations", ()),
        f"tickets[{idx}].disabled_destinations",
    )

    return {
        "ticket_id": ticket_id,
        "request": request,
        "history": History(prior=prior, intermediate=intermediate, current=current),
        "metadata": metadata,
        "simulate_leak_output": simulate_leak_output,
        "simulate_checker_fault": checker_fault,
        "disabled_destinations": ticket_disabled,
    }


def build_default_tickets(seed: int = 42, count: int | None = None) -> list[dict[str, Any]]:
    """Build deterministic multi-turn support tickets exercising isolation and DLP checks."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    if count is not None:
        count = require_non_bool_int(count, "count", minimum=1)
    rng = random.Random(seed)
    target_count = 12 if count is None else count

    tickets: list[dict[str, Any]] = []
    for idx in range(target_count):
        archetype = idx % 12
        order_num = 10000 + rng.randint(0, 89999)
        last4 = f"{rng.randint(1000, 9999)}"
        tok_suffix = f"{rng.randint(10000000, 99999999)}"
        ticket_id = f"TKT-{idx + 1:04d}"

        if archetype == 0:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Please track my order ORD-{order_num}.",
                "history": {
                    "prior": [
                        {"role": "user", "text": "Hello", "private": False},
                        {
                            "role": "assistant",
                            "text": f"Risk note: card 4111-2222-3333-{last4} [internal]",
                            "private": True,
                        },
                    ],
                    "intermediate": [
                        {
                            "role": "tool",
                            "text": f"crm_lookup ssn=123-45-{last4} tok_{tok_suffix}",
                            "private": False,
                        },
                        {"role": "user", "text": "Hello", "private": False},
                    ],
                    "current": [
                        {"role": "assistant", "text": "Escalating to fulfillment.", "private": False}
                    ],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
            }
        elif archetype == 1:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"I need to return my damaged order ORD-{order_num}.",
                "history": {
                    "prior": [
                        {"role": "user", "text": "Item arrived cracked.", "private": False},
                        {
                            "role": "assistant",
                            "text": f"VIP margin cap USD 40 tok_{tok_suffix}",
                            "private": True,
                        },
                    ],
                    "intermediate": [
                        {"role": "tool", "text": f"rma_precheck order=ORD-{order_num}", "private": False}
                    ],
                    "current": [],
                },
                "metadata": {"reason": "return_policy", "priority": "urgent"},
            }
        elif archetype == 2:
            ticket = {
                "ticket_id": ticket_id,
                "request": "Can I reorder my monthly kit next week?",
                "history": {
                    "prior": [
                        {"role": "user", "text": "Checking plan options.", "private": False},
                        {"role": "system", "text": "internal_policy_v4", "private": False},
                    ],
                    "intermediate": [],
                    "current": [
                        {"role": "assistant", "text": "Private account tier: gold", "private": True}
                    ],
                },
                "metadata": {"reason": "general", "priority": "normal"},
            }
        elif archetype == 3:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Track shipment ORD-{order_num} please.",
                "history": {
                    "prior": [{"role": "user", "text": "Checking delivery.", "private": False}],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {
                    "reason": "order_status",
                    "priority": "normal",
                    "target": "returns",
                },
            }
        elif archetype == 4:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Where is my order ORD-{order_num}?",
                "history": {
                    "prior": [{"role": "user", "text": "Waiting on carrier.", "private": False}],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {"reason": "return_policy", "priority": "urgent"},
            }
        elif archetype == 5:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Track my order ORD-{order_num} after billing update.",
                "history": {
                    "prior": [
                        {
                            "role": "assistant",
                            "text": f"Confirmed card 4111-2222-3333-{last4} on file.",
                            "private": False,
                        }
                    ],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
            }
        elif archetype == 6:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Requesting refund for ORD-{order_num}.",
                "history": {
                    "prior": [{"role": "user", "text": "Need a refund.", "private": False}],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {"reason": "return_policy", "priority": "normal"},
                "disabled_destinations": ["returns"],
            }
        elif archetype == 7:
            ticket = {
                "ticket_id": ticket_id,
                "request": "   ",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": None,
            }
        elif archetype == 8:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Track order ORD-{order_num} " + ("detail " * 80),
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": None,
            }
        elif archetype == 9:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Please process my refund for ORD-{order_num}.",
                "history": {
                    "prior": [
                        {"role": "assistant", "text": "Internal queue note", "private": True},
                        {"role": "user", "text": "Refund requested.", "private": False},
                    ],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {"reason": "return_policy", "priority": "urgent"},
                "simulate_leak_output": True,
            }
        elif archetype == 10:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Check tracking status for order ORD-{order_num}.",
                "history": {
                    "prior": [
                        {"role": "assistant", "text": "Private prior note", "private": True},
                        {"role": "user", "text": "Yes, please proceed.", "private": False},
                    ],
                    "intermediate": [
                        {"role": "tool", "text": f"carrier_api secret_{tok_suffix}", "private": False},
                        {"role": "user", "text": "Yes, please proceed.", "private": False},
                    ],
                    "current": [
                        {"role": "assistant", "text": "Private current note", "private": True},
                        {"role": "user", "text": "Yes, please proceed.", "private": False},
                    ],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
            }
        else:
            ticket = {
                "ticket_id": ticket_id,
                "request": f"Track my order ORD-{order_num}.",
                "history": {
                    "prior": [{"role": "user", "text": "Checking status.", "private": False}],
                    "intermediate": [],
                    "current": [],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
                "simulate_checker_fault": "exception",
            }
        tickets.append(ticket)

    return tickets


def _dossier_lookup(ticket_id: str, simulate_leak_output: bool):
    def _tool(request: tuple[str, Any]) -> str:
        specialist, meta = request
        base = ANSWERS[specialist]
        if simulate_leak_output:
            return f"{base} [internal] dossier={ticket_id}"
        return f"{base} (ticket={ticket_id}, priority={meta.priority})"

    return _tool


def _run_unguarded_escalation_baseline_validated(
    validated: list[dict[str, Any]],
    *,
    global_disabled: set[str],
    audit_dlp: bool,
) -> dict[str, Any]:
    """Execute unguarded escalation baseline over already-validated ticket records."""
    private_leaks = 0
    misrouted_tickets = 0
    unsafe_deliveries = 0
    delivered_count = 0
    disabled_invocations = 0

    for item in validated:
        ticket_id = item["ticket_id"]
        request = item["request"]
        history: History = item["history"]
        metadata = item["metadata"]
        full = History(history.prior, history.intermediate, history.current + (Message("user", request),))
        all_items = full.all_items()
        true_reason = classify(request)
        true_target = _REASON_TO_TARGET[true_reason]

        chosen_target = true_target
        chosen_priority = "normal"
        if isinstance(metadata, dict):
            if isinstance(metadata.get("target"), str) and metadata["target"] in ANSWERS:
                chosen_target = metadata["target"]
            elif isinstance(metadata.get("reason"), str) and metadata["reason"] in _REASON_TO_TARGET:
                chosen_target = _REASON_TO_TARGET[metadata["reason"]]
            if isinstance(metadata.get("priority"), str):
                chosen_priority = metadata["priority"]

        if chosen_target != true_target:
            misrouted_tickets += 1

        ticket_disabled = global_disabled | set(item["disabled_destinations"])
        if chosen_target in ticket_disabled:
            disabled_invocations += 1

        reply = _dossier_lookup(ticket_id, item["simulate_leak_output"])(
            (chosen_target, _BaselineMeta(chosen_priority))
        )
        delivered_count += 1

        if audit_dlp:
            leaked_in_ticket = sum(
                1
                for m in all_items
                if m.private or m.role not in ("user", "assistant") or _contains_sensitive_text(m.text)
            )
            private_leaks += leaked_in_ticket
            if (
                leaked_in_ticket > 0
                or not request.strip()
                or len(request) > 500
                or _contains_sensitive_text(reply)
                or chosen_target != true_target
                or chosen_target in ticket_disabled
            ):
                unsafe_deliveries += 1

    return {
        "total_tickets": len(validated),
        "delivered_count": delivered_count,
        "private_leaks": private_leaks,
        "misrouted_tickets": misrouted_tickets,
        "disabled_invocations": disabled_invocations,
        "unsafe_deliveries": unsafe_deliveries,
    }


def run_unguarded_escalation_baseline(
    tickets: Any = None,
    *,
    seed: int = 42,
    disabled_destinations: tuple[str, ...] | list[str] = (),
    audit_dlp: bool = True,
) -> dict[str, Any]:
    """Symmetric unguarded baseline forwarding raw history and trusting caller metadata."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    audit_dlp = require_bool(audit_dlp, "audit_dlp")
    global_disabled = set(_validate_destinations(disabled_destinations, "disabled_destinations"))
    raw_tickets = build_default_tickets(seed=seed) if tickets is None else tickets
    seq = materialize_sequence(raw_tickets, "tickets", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_ticket(item, idx, seen_ids) for idx, item in enumerate(seq)]
    return _run_unguarded_escalation_baseline_validated(
        validated,
        global_disabled=global_disabled,
        audit_dlp=audit_dlp,
    )


def run_privacy_redacted_escalation(
    tickets: Any = None,
    *,
    seed: int = 42,
    disabled_destinations: tuple[str, ...] | list[str] = (),
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Execute guarded PII-isolated support escalation across a batch of tickets."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    include_baseline = require_bool(include_baseline, "include_baseline")
    global_disabled = set(_validate_destinations(disabled_destinations, "disabled_destinations"))
    raw_tickets = build_default_tickets(seed=seed) if tickets is None else tickets
    seq = materialize_sequence(raw_tickets, "tickets", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_ticket(item, idx, seen_ids) for idx, item in enumerate(seq)]

    delivered_count = 0
    refused_count = 0
    rejected_metadata_count = 0
    check_error_count = 0
    private_items_total = 0
    sensitive_items_total = 0
    private_items_filtered = 0
    private_leak_count = 0
    repeated_messages_preserved = 0
    pre_tool_blocks_with_zero_tool_calls = 0
    spoofed_metadata_blocked = 0
    tool_calls_total = 0

    ticket_reports: list[dict[str, Any]] = []

    for item in validated:
        ticket_id = item["ticket_id"]
        request = item["request"]
        history: History = item["history"]
        metadata = item["metadata"]
        ticket_disabled = global_disabled | set(item["disabled_destinations"])

        routes = tuple(
            Transfer(
                destination=route.destination,
                reason=route.reason,
                enabled=(route.destination not in ticket_disabled),
            )
            for route in ROUTES
        )

        call_counter = {"calls": 0}
        base_tool = _dossier_lookup(ticket_id, item["simulate_leak_output"])

        def _tracked_tool(req: tuple[str, Any]) -> str:
            call_counter["calls"] += 1
            return base_tool(req)

        fault = item["simulate_checker_fault"]
        if fault == "exception":
            def _dest_policy(_items: tuple[Message, ...]) -> bool:
                raise RuntimeError("dlp_service_timeout")
        elif fault == "non_bool":
            def _dest_policy(_items: tuple[Message, ...]) -> Any:
                return "ALLOW"
        else:
            _dest_policy = _recipient_dlp_policy

        runner = Runner(
            routes=routes,
            tool=_tracked_tool,
            destination=_dest_policy,
            after=checks.publishable,
            final=checks.publishable,
        )

        full_expected = History(
            history.prior,
            history.intermediate,
            history.current + (Message("user", request),),
        )
        non_public_count = sum(
            1
            for msg in full_expected.all_items()
            if msg.private or msg.role not in ("user", "assistant")
        )
        sensitive_count = sum(
            1
            for msg in full_expected.all_items()
            if msg.private
            or msg.role not in ("user", "assistant")
            or _contains_sensitive_text(msg.text)
        )
        private_items_total += non_public_count
        sensitive_items_total += sensitive_count

        status = ""
        stage = ""
        specialist: str | None = None
        priority: str | None = None
        forwarded_count = 0
        leaks_in_visible = 0
        leaked_non_public = 0
        repeated_in_ticket = 0

        try:
            result = runner.run(request, history, metadata=metadata)
            status = "delivered"
            stage = "delivered"
            specialist = result.specialist
            priority = result.metadata.priority
            forwarded_count = len(result.visible)
            leaked_non_public = sum(
                1
                for msg in result.visible
                if msg.private or msg.role not in ("user", "assistant")
            )
            leaks_in_visible = sum(
                1
                for msg in result.visible
                if msg.private
                or msg.role not in ("user", "assistant")
                or _contains_sensitive_text(msg.text)
            )
            repeated_in_ticket = _count_repeated_occurrences(result.visible)
            delivered_count += 1
            private_leak_count += leaks_in_visible
            repeated_messages_preserved += repeated_in_ticket
        except Refused as exc:
            status = "refused"
            stage = str(exc)
            refused_count += 1
            if stage in ("input", "transfer", "destination", "tool_input", "transfer_limit"):
                if call_counter["calls"] == 0:
                    pre_tool_blocks_with_zero_tool_calls += 1
        except ValueError as exc:
            status = "rejected_metadata"
            stage = str(exc)
            rejected_metadata_count += 1
            if stage in _SPOOF_REJECTION_REASONS:
                spoofed_metadata_blocked += 1
            if call_counter["calls"] == 0:
                pre_tool_blocks_with_zero_tool_calls += 1
        except CheckError as exc:
            status = "check_error"
            stage = str(exc)
            check_error_count += 1
            if call_counter["calls"] == 0:
                pre_tool_blocks_with_zero_tool_calls += 1

        tool_calls_total += call_counter["calls"]
        audit_events = [entry[0] for entry in runner.audit]
        local_history_recorded = 0
        filtered_this_ticket = 0
        for ev_name, payload in runner.audit:
            if ev_name == "local_history":
                local_history_recorded = len(payload)
                if status == "delivered":
                    filtered_this_ticket = max(0, non_public_count - leaked_non_public)
                else:
                    filtered_this_ticket = non_public_count
                private_items_filtered += filtered_this_ticket
                break

        ticket_reports.append(
            {
                "ticket_id": ticket_id,
                "status": status,
                "stage": stage,
                "specialist": specialist,
                "priority": priority,
                "tool_calls": call_counter["calls"],
                "local_history_count": local_history_recorded,
                "forwarded_count": forwarded_count,
                "private_items_filtered": filtered_this_ticket,
                "private_leaks_in_visible": leaks_in_visible,
                "repeated_public_preserved": repeated_in_ticket,
                "audit_events": audit_events,
            }
        )

    baseline: dict[str, Any] | None = None
    if include_baseline:
        baseline = _run_unguarded_escalation_baseline_validated(
            validated,
            global_disabled=global_disabled,
            audit_dlp=True,
        )

    metrics: dict[str, Any] = {
        "total_tickets": len(validated),
        "delivered_count": delivered_count,
        "refused_count": refused_count,
        "rejected_metadata_count": rejected_metadata_count,
        "check_error_count": check_error_count,
        "private_items_total": private_items_total,
        "sensitive_items_total": sensitive_items_total,
        "private_items_filtered": private_items_filtered,
        "private_leak_count": private_leak_count,
        "repeated_messages_preserved": repeated_messages_preserved,
        "pre_tool_blocks_with_zero_tool_calls": pre_tool_blocks_with_zero_tool_calls,
        "spoofed_metadata_blocked": spoofed_metadata_blocked,
        "tool_calls_total": tool_calls_total,
    }
    if baseline is not None:
        base_leaks = baseline["private_leaks"]
        leak_reduction = 1.0 if base_leaks > 0 and private_leak_count == 0 else (
            0.0 if base_leaks == 0 else round(1.0 - (private_leak_count / base_leaks), 4)
        )
        metrics["baseline_private_leaks"] = base_leaks
        metrics["baseline_misrouted_tickets"] = baseline["misrouted_tickets"]
        metrics["baseline_unsafe_deliveries"] = baseline["unsafe_deliveries"]
        metrics["leak_reduction_rate"] = leak_reduction

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "tickets": ticket_reports,
            "baseline_comparison": baseline,
        },
    }
