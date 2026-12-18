"""Use case 3: Hop-bounded multi-queue failover routing and topology preflight.

Demonstrates Runner's trusted routing graph, per-destination enabled circuit
breakers, multi-hop forwarding, hop-limit loop termination, tokenization
precedence rules, and pre-deployment validation of candidate routing tables.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any

from routing.checks import Refused
from routing.models import History, Transfer
from routing.runner import ANSWERS, Runner, classify

from ._validation import (
    materialize_sequence,
    require_bool,
    require_mapping,
    require_non_bool_int,
    require_non_empty_str,
    require_str,
)

SLUG = "hop_bounded_failover_routing"
TITLE = "Hop-Bounded Multi-Queue Failover Routing & Topology Preflight"
SUMMARY = (
    "Validates candidate routing tables before deployment and dispatches "
    "support traffic across multi-hop failover chains, disabled-queue circuit "
    "breakers, and cycle-bounded forwarding graphs."
)

CANARY_PROBES: tuple[tuple[str, str], ...] = (
    ("order_status", "Track my order status"),
    ("return_policy", "Return this order"),
    ("general", "General help question"),
)
_RETURN_TOKENS = frozenset({"return", "returns", "refund"})
_ORDER_TOKENS = frozenset({"order", "track", "tracking"})


def _build_preflight_candidates() -> list[dict[str, Any]]:
    """Return 1 valid failover candidate and 4 malformed candidates for preflight checks."""
    return [
        {
            "config_id": "valid_overflow_failover",
            "routes": [
                {"destination": "orders", "reason": "order_status", "enabled": True},
                {"destination": "returns", "reason": "return_policy", "enabled": True},
                {"destination": "help", "reason": "general", "enabled": True},
            ],
            "forward": {"help": "orders"},
            "hop_limit": 3,
        },
        {
            "config_id": "dup_destination",
            "routes": [
                {"destination": "orders", "reason": "order_status", "enabled": True},
                {"destination": "orders", "reason": "general", "enabled": True},
            ],
            "forward": {},
            "hop_limit": 3,
        },
        {
            "config_id": "dup_reason",
            "routes": [
                {"destination": "orders", "reason": "order_status", "enabled": True},
                {"destination": "help", "reason": "order_status", "enabled": True},
            ],
            "forward": {},
            "hop_limit": 3,
        },
        {
            "config_id": "unknown_destination",
            "routes": [
                {"destination": "billing", "reason": "general", "enabled": True},
            ],
            "forward": {},
            "hop_limit": 3,
        },
        {
            "config_id": "non_bool_enabled",
            "routes": [
                {"destination": "orders", "reason": "order_status", "enabled": "yes"},
            ],
            "forward": {},
            "hop_limit": 3,
        },
    ]


def validate_topology_preflight(
    routes_spec: Any,
    forward_map: Any = None,
    *,
    hop_limit: int = 4,
) -> dict[str, Any]:
    """Validate a candidate routing configuration via Runner construction and canary probes."""
    raw_routes = materialize_sequence(routes_spec, "routes_spec", allow_empty=True)
    if forward_map is None:
        fwd: dict[str, str] = {}
    else:
        raw_fwd = require_mapping(forward_map, "forward_map")
        fwd = {}
        for k, v in raw_fwd.items():
            src = require_str(k, "forward_map key")
            dst = require_str(v, f"forward_map[{k!r}]")
            if not src.strip() or src != src.strip() or not dst.strip() or dst != dst.strip():
                raise ValueError("forward_map entries must be non-empty strings without padding")
            fwd[src] = dst

    transfers: list[Transfer] = []
    for idx, entry in enumerate(raw_routes):
        rec = require_mapping(entry, f"routes_spec[{idx}]")
        dest = rec.get("destination")
        reason = rec.get("reason")
        if not isinstance(dest, str) or not isinstance(reason, str):
            return {
                "valid_config": False,
                "error": "invalid transfer",
                "canaries": {},
            }
        transfers.append(
            Transfer(
                destination=dest,
                reason=reason,
                enabled=rec.get("enabled", True),
            )
        )

    try:
        Runner(tuple(transfers), forward=fwd, limit=hop_limit)
    except ValueError as exc:
        return {
            "valid_config": False,
            "error": str(exc),
            "canaries": {},
        }

    canaries: dict[str, dict[str, Any]] = {}
    for reason_name, prompt in CANARY_PROBES:
        probe_calls = {"calls": 0}

        def _probe_tool(req: tuple[str, Any]) -> str:
            probe_calls["calls"] += 1
            return ANSWERS[req[0]]

        runner = Runner(tuple(transfers), forward=fwd, limit=hop_limit, tool=_probe_tool)
        try:
            res = runner.run(prompt, History())
            hops = [dest for ev, dest in runner.audit if ev == "transfer"]
            canaries[reason_name] = {
                "status": "delivered",
                "terminal_specialist": res.specialist,
                "hops": hops,
                "hop_count": len(hops),
                "tool_calls": probe_calls["calls"],
            }
        except Refused as exc:
            hops = [dest for ev, dest in runner.audit if ev == "transfer"]
            canaries[reason_name] = {
                "status": f"refused_{exc}",
                "terminal_specialist": None,
                "hops": hops,
                "hop_count": len(hops),
                "tool_calls": probe_calls["calls"],
            }

    return {
        "valid_config": True,
        "error": None,
        "canaries": canaries,
    }


def _validate_scenario(raw_scenario: Any, idx: int, seen_ids: set[str]) -> dict[str, Any]:
    sc = require_mapping(raw_scenario, f"scenarios[{idx}]")
    scenario_id = require_non_empty_str(sc.get("scenario_id"), f"scenarios[{idx}].scenario_id")
    if scenario_id in seen_ids:
        raise ValueError(f"duplicate scenario_id: {scenario_id!r}")
    seen_ids.add(scenario_id)

    hop_limit = require_non_bool_int(sc.get("hop_limit"), f"scenarios[{idx}].hop_limit", minimum=1)
    raw_routes = materialize_sequence(sc.get("routes"), f"scenarios[{idx}].routes", allow_empty=False)
    transfers: list[Transfer] = []
    seen_dests: set[str] = set()
    seen_reasons: set[str] = set()
    for r_idx, raw_route in enumerate(raw_routes):
        rmap = require_mapping(raw_route, f"scenarios[{idx}].routes[{r_idx}]")
        dest = require_str(
            rmap.get("destination"), f"scenarios[{idx}].routes[{r_idx}].destination"
        )
        reason = require_str(
            rmap.get("reason"), f"scenarios[{idx}].routes[{r_idx}].reason"
        )
        if not reason or reason != reason.strip():
            raise ValueError(
                f"scenarios[{idx}].routes[{r_idx}].reason must be a non-empty string without padding"
            )
        enabled = require_bool(
            rmap.get("enabled", True), f"scenarios[{idx}].routes[{r_idx}].enabled"
        )
        if dest not in ANSWERS:
            raise ValueError(
                f"scenarios[{idx}].routes[{r_idx}].destination invalid: {dest!r}"
            )
        if dest in seen_dests or reason in seen_reasons:
            raise ValueError(
                f"scenarios[{idx}] contains ambiguous route destination or reason"
            )
        seen_dests.add(dest)
        seen_reasons.add(reason)
        transfers.append(Transfer(destination=dest, reason=reason, enabled=enabled))

    raw_fwd = sc.get("forward", {})
    fwd_map = require_mapping(raw_fwd, f"scenarios[{idx}].forward")
    forward: dict[str, str] = {}
    for src, dst in fwd_map.items():
        src_str = require_str(src, f"scenarios[{idx}].forward key")
        dst_str = require_str(dst, f"scenarios[{idx}].forward[{src!r}]")
        if not src_str or src_str != src_str.strip() or not dst_str or dst_str != dst_str.strip():
            raise ValueError(
                f"scenarios[{idx}].forward keys and values must be non-empty strings without padding"
            )
        forward[src_str] = dst_str

    raw_requests = materialize_sequence(
        sc.get("requests"), f"scenarios[{idx}].requests", allow_empty=False
    )
    requests = [
        require_str(req, f"scenarios[{idx}].requests[{r_idx}]")
        for r_idx, req in enumerate(raw_requests)
    ]

    return {
        "scenario_id": scenario_id,
        "routes": tuple(transfers),
        "forward": forward,
        "hop_limit": hop_limit,
        "requests": requests,
    }


def build_default_failover_scenarios(seed: int = 42, scale: int = 1) -> list[dict[str, Any]]:
    """Build 5 failover topology scenarios with deterministic traffic scaled by `scale`."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    scale = require_non_bool_int(scale, "scale", minimum=1)
    rng = random.Random(seed)

    def _expand(templates: list[str]) -> list[str]:
        out: list[str] = []
        for s_idx in range(scale):
            for tmpl in templates:
                ref_id = 1000 + rng.randint(0, 8999)
                out.append(tmpl.format(ref=ref_id, batch=s_idx + 1))
        return out

    all_enabled = [
        {"destination": "orders", "reason": "order_status", "enabled": True},
        {"destination": "returns", "reason": "return_policy", "enabled": True},
        {"destination": "help", "reason": "general", "enabled": True},
    ]
    returns_disabled = [
        {"destination": "orders", "reason": "order_status", "enabled": True},
        {"destination": "returns", "reason": "return_policy", "enabled": False},
        {"destination": "help", "reason": "general", "enabled": True},
    ]

    return [
        {
            "scenario_id": "steady_direct_dispatch",
            "routes": copy.deepcopy(all_enabled),
            "forward": {},
            "hop_limit": 3,
            "requests": _expand(
                [
                    "Where is my ORDER #{ref}?",
                    "Return this order #{ref} immediately.",
                    "Can I reorder item #{ref} next month?",
                ]
            ),
        },
        {
            "scenario_id": "overflow_failover_chain",
            "routes": copy.deepcopy(all_enabled),
            "forward": {"help": "orders"},
            "hop_limit": 3,
            "requests": _expand(
                [
                    "General inquiry about invoice #{ref}.",
                    "Track my order #{ref}.",
                    "Requesting refund for #{ref}.",
                ]
            ),
        },
        {
            "scenario_id": "returns_maintenance_breaker",
            "routes": copy.deepcopy(returns_disabled),
            "forward": {"help": "returns"},
            "hop_limit": 3,
            "requests": _expand(
                [
                    "I want to return order #{ref}.",
                    "General account question #{ref}.",
                    "Track shipment #{ref}.",
                ]
            ),
        },
        {
            "scenario_id": "cyclic_forwarding_guard",
            "routes": copy.deepcopy(all_enabled),
            "forward": {"help": "orders", "orders": "help"},
            "hop_limit": 3,
            "requests": _expand(
                [
                    "Track order #{ref}.",
                    "General question #{ref}.",
                    "Refund request for order #{ref}.",
                ]
            ),
        },
        {
            "scenario_id": "over_budget_acyclic_chain",
            "routes": copy.deepcopy(all_enabled),
            "forward": {"help": "orders", "orders": "returns"},
            "hop_limit": 2,
            "requests": _expand(
                [
                    "General support ticket #{ref}.",
                    "Track my order #{ref}.",
                    "Return damaged item #{ref}.",
                ]
            ),
        },
    ]


def _run_unguarded_failover_baseline_validated(
    validated: list[dict[str, Any]],
    *,
    max_naive_hops: int,
) -> dict[str, Any]:
    """Execute unguarded failover baseline over already-validated scenario records."""
    excess_hops = 0
    disabled_invocations = 0
    runaway_loops = 0
    missing_route_dispatches = 0
    total_hops = 0

    for sc in validated:
        by_reason = {r.reason: r.destination for r in sc["routes"]}
        enabled_map = {r.destination: r.enabled for r in sc["routes"]}
        forward = sc["forward"]
        hop_limit = sc["hop_limit"]

        for req_text in sc["requests"]:
            reason = classify(req_text)
            target = by_reason.get(reason)
            if target is None:
                missing_route_dispatches += 1
                continue

            hops_taken = 0
            completed = False
            while hops_taken < max_naive_hops:
                hops_taken += 1
                total_hops += 1
                if target in forward:
                    target = forward[target]
                    continue
                if not enabled_map.get(target, False):
                    disabled_invocations += 1
                _ = ANSWERS.get(target, "")
                completed = True
                break
            if not completed:
                runaway_loops += 1
            if hops_taken > hop_limit:
                excess_hops += hops_taken - hop_limit

    return {
        "total_hops": total_hops,
        "excess_hops": excess_hops,
        "disabled_invocations": disabled_invocations,
        "runaway_loops": runaway_loops,
        "missing_route_dispatches": missing_route_dispatches,
    }


def run_unguarded_failover_baseline(
    scenarios: Any = None,
    *,
    seed: int = 42,
    scale: int = 1,
    max_naive_hops: int = 12,
) -> dict[str, Any]:
    """Symmetric naive baseline that follows forwards without enabled or hop-limit checks."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    scale = require_non_bool_int(scale, "scale", minimum=1)
    max_naive_hops = require_non_bool_int(max_naive_hops, "max_naive_hops", minimum=2)

    raw_scenarios = (
        build_default_failover_scenarios(seed=seed, scale=scale)
        if scenarios is None
        else scenarios
    )
    seq = materialize_sequence(raw_scenarios, "scenarios", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_scenario(item, idx, seen_ids) for idx, item in enumerate(seq)]
    return _run_unguarded_failover_baseline_validated(validated, max_naive_hops=max_naive_hops)


def run_hop_bounded_failover_routing(
    scenarios: Any = None,
    *,
    seed: int = 42,
    scale: int = 1,
    max_naive_hops: int = 12,
    include_baseline: bool = True,
    include_preflight: bool = True,
) -> dict[str, Any]:
    """Execute hop-bounded failover routing across topologies and preflight candidate configs."""
    seed = require_non_bool_int(seed, "seed", minimum=0)
    scale = require_non_bool_int(scale, "scale", minimum=1)
    max_naive_hops = require_non_bool_int(max_naive_hops, "max_naive_hops", minimum=2)
    include_baseline = require_bool(include_baseline, "include_baseline")
    include_preflight = require_bool(include_preflight, "include_preflight")

    raw_scenarios = (
        build_default_failover_scenarios(seed=seed, scale=scale)
        if scenarios is None
        else scenarios
    )
    seq = materialize_sequence(raw_scenarios, "scenarios", allow_empty=False)
    seen_ids: set[str] = set()
    validated = [_validate_scenario(item, idx, seen_ids) for idx, item in enumerate(seq)]

    preflight_reports: list[dict[str, Any]] = []
    preflight_valid_configs = 0
    preflight_rejected_configs = 0
    preflight_canary_probes_executed = 0
    if include_preflight:
        for cand in _build_preflight_candidates():
            check_res = validate_topology_preflight(
                cand["routes"], cand["forward"], hop_limit=cand["hop_limit"]
            )
            if check_res["valid_config"]:
                preflight_valid_configs += 1
                preflight_canary_probes_executed += len(check_res["canaries"])
            else:
                preflight_rejected_configs += 1
            preflight_reports.append(
                {
                    "config_id": cand["config_id"],
                    "valid_config": check_res["valid_config"],
                    "error": check_res["error"],
                    "canaries": check_res["canaries"],
                }
            )

    total_dispatches = 0
    delivered_count = 0
    disabled_refusals = 0
    cycle_limit_refusals = 0
    input_refusals = 0
    total_transfer_hops = 0
    max_observed_hops = 0
    hop_budget_violations = 0
    tool_calls_on_blocked_routes = 0
    precedence_overrides_verified = 0

    scenario_reports: list[dict[str, Any]] = []

    for sc in validated:
        sc_dispatches: list[dict[str, Any]] = []
        sc_delivered = 0
        sc_refused = 0
        for req_text in sc["requests"]:
            total_dispatches += 1
            call_counter = {"calls": 0}

            def _tracked_tool(req: tuple[str, Any]) -> str:
                call_counter["calls"] += 1
                specialist, _meta = req
                return ANSWERS[specialist]

            runner = Runner(
                routes=sc["routes"],
                forward=sc["forward"],
                limit=sc["hop_limit"],
                tool=_tracked_tool,
            )

            words = set(re.findall(r"[a-z]+", req_text.casefold()))
            is_return_over_order = bool(words & _RETURN_TOKENS) and bool(words & _ORDER_TOKENS)
            is_reorder_non_match = (
                "reorder" in words
                and not (words & _RETURN_TOKENS)
                and not (words & _ORDER_TOKENS)
            )

            status = ""
            terminal_specialist: str | None = None
            try:
                res = runner.run(req_text, History())
                status = "delivered"
                terminal_specialist = res.specialist
                delivered_count += 1
                sc_delivered += 1
                if is_return_over_order and res.metadata.reason == "return_policy":
                    precedence_overrides_verified += 1
                elif is_reorder_non_match and res.metadata.reason == "general":
                    precedence_overrides_verified += 1
            except Refused as exc:
                stage = str(exc)
                sc_refused += 1
                if stage == "transfer":
                    status = "refused_transfer"
                    disabled_refusals += 1
                elif stage == "transfer_limit":
                    status = "refused_transfer_limit"
                    cycle_limit_refusals += 1
                else:
                    status = f"refused_{stage}"
                    input_refusals += 1
                tool_calls_on_blocked_routes += call_counter["calls"]

            hops = [dest for ev, dest in runner.audit if ev == "transfer"]
            hop_count = len(hops)
            total_transfer_hops += hop_count
            if hop_count > max_observed_hops:
                max_observed_hops = hop_count
            if hop_count > sc["hop_limit"]:
                hop_budget_violations += 1

            sc_dispatches.append(
                {
                    "request": req_text,
                    "status": status,
                    "terminal_specialist": terminal_specialist,
                    "hops": hops,
                    "hop_count": hop_count,
                    "hop_limit": sc["hop_limit"],
                    "tool_calls": call_counter["calls"],
                }
            )

        scenario_reports.append(
            {
                "scenario_id": sc["scenario_id"],
                "hop_limit": sc["hop_limit"],
                "delivered": sc_delivered,
                "refused": sc_refused,
                "dispatches": sc_dispatches,
            }
        )

    baseline: dict[str, Any] | None = None
    if include_baseline:
        baseline = _run_unguarded_failover_baseline_validated(
            validated,
            max_naive_hops=max_naive_hops,
        )

    metrics: dict[str, Any] = {
        "total_scenarios": len(validated),
        "total_dispatches": total_dispatches,
        "delivered_count": delivered_count,
        "disabled_refusals": disabled_refusals,
        "cycle_limit_refusals": cycle_limit_refusals,
        "input_refusals": input_refusals,
        "preflight_valid_configs": preflight_valid_configs,
        "preflight_rejected_configs": preflight_rejected_configs,
        "preflight_canary_probes_executed": preflight_canary_probes_executed,
        "total_transfer_hops": total_transfer_hops,
        "max_observed_hops": max_observed_hops,
        "hop_budget_violations": hop_budget_violations,
        "tool_calls_on_blocked_routes": tool_calls_on_blocked_routes,
        "precedence_overrides_verified": precedence_overrides_verified,
    }
    if baseline is not None:
        metrics["baseline_excess_hops"] = baseline["excess_hops"]
        metrics["baseline_disabled_invocations"] = baseline["disabled_invocations"]
        metrics["baseline_runaway_loops"] = baseline["runaway_loops"]
        metrics["baseline_missing_route_dispatches"] = baseline["missing_route_dispatches"]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "scenarios": scenario_reports,
            "preflight_checks": preflight_reports,
            "baseline_comparison": baseline,
        },
    }
