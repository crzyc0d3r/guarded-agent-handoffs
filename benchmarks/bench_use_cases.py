"""Offline benchmark harness comparing guarded handoffs against naive baselines.

Measures wall-clock latency percentiles (mean, p50, p95), throughput, isolated
tracemalloc peak memory, multi-scale linearity, and deterministic safety/quality
metrics across all practical use cases without network access or API keys.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

from use_cases import (
    USE_CASE_BY_SLUG,
    build_default_failover_scenarios,
    build_default_refund_cases,
    build_default_tickets,
    run_hop_bounded_failover_routing,
    run_privacy_redacted_escalation,
    run_transactional_refund_reconciliation,
    run_unguarded_escalation_baseline,
    run_unguarded_failover_baseline,
    run_unreconciled_refund_baseline,
)
from use_cases._validation import require_non_bool_int


def _percentile(sorted_samples: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a sorted non-empty list."""
    n = len(sorted_samples)
    if n == 1:
        return sorted_samples[0]
    rank = (pct / 100.0) * (n - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_samples[low]
    frac = rank - low
    return sorted_samples[low] + frac * (sorted_samples[high] - sorted_samples[low])


def _time_callable(fn: Callable[[], Any], runs: int) -> list[float]:
    """Run fn `runs` times and return positive wall-clock durations in ms."""
    gc.collect()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples.append(max(dt_ms, 1e-6))
    return samples


def _time_pair_interleaved(
    guarded_fn: Callable[[], Any],
    baseline_fn: Callable[[], Any],
    runs: int,
) -> tuple[list[float], list[float]]:
    """Interleave guarded and baseline timings to neutralize CPU frequency drift."""
    gc.collect()
    guarded_samples: list[float] = []
    baseline_samples: list[float] = []
    for idx in range(runs):
        if idx % 2 == 0:
            t0 = time.perf_counter()
            guarded_fn()
            guarded_samples.append(max((time.perf_counter() - t0) * 1000.0, 1e-6))

            t1 = time.perf_counter()
            baseline_fn()
            baseline_samples.append(max((time.perf_counter() - t1) * 1000.0, 1e-6))
        else:
            t1 = time.perf_counter()
            baseline_fn()
            baseline_samples.append(max((time.perf_counter() - t1) * 1000.0, 1e-6))

            t0 = time.perf_counter()
            guarded_fn()
            guarded_samples.append(max((time.perf_counter() - t0) * 1000.0, 1e-6))
    return guarded_samples, baseline_samples


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak traced Python allocation delta in KB in isolation from timing loops."""
    was_tracing = tracemalloc.is_tracing()
    gc.collect()
    if was_tracing:
        tracemalloc.reset_peak()
        base_current, _ = tracemalloc.get_traced_memory()
    else:
        tracemalloc.start()
        base_current = 0
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    delta_peak = max(0, peak_bytes - base_current)
    return round(delta_peak / 1024.0, 2)


def _summarize_samples(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    mean_ms = sum(ordered) / len(ordered)
    p50_ms = _percentile(ordered, 50.0)
    p95_ms = _percentile(ordered, 95.0)
    p95_ms = max(p95_ms, p50_ms)
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(1000.0 / mean_ms, 2),
    }


def _benchmark_escalation(runs: int, seed: int) -> dict[str, Any]:
    # Pre-build all fixtures outside timed loops so setup overhead never skews timing
    batch_size = 60
    tickets = build_default_tickets(seed=seed, count=batch_size)

    guarded_fn = lambda: run_privacy_redacted_escalation(tickets, seed=seed, include_baseline=False)
    baseline_timed_fn = lambda: run_unguarded_escalation_baseline(
        tickets, seed=seed, audit_dlp=False
    )

    # Warm-up and sanity check (full DLP audit on baseline outside the timed loop)
    guarded_out = guarded_fn()
    baseline_out = run_unguarded_escalation_baseline(tickets, seed=seed, audit_dlp=True)
    for _ in range(2):
        guarded_fn()
        baseline_timed_fn()
    g_metrics = guarded_out["metrics"]
    if g_metrics["total_tickets"] != batch_size or g_metrics["private_leak_count"] != 0:
        raise RuntimeError("escalation sanity check failed")
    if baseline_out["private_leaks"] <= 0:
        raise RuntimeError("escalation baseline sanity check failed")

    guarded_samples, baseline_samples = _time_pair_interleaved(
        guarded_fn, baseline_timed_fn, runs
    )
    peak_memory_kb = _measure_peak_memory_kb(guarded_fn)

    # Multi-scale sweep (fixtures pre-built before timing)
    scaling: list[dict[str, Any]] = []
    scale_runs = max(3, min(runs, 10))
    for n_items in (24, 60, 180):
        scaled_tickets = build_default_tickets(seed=seed, count=n_items)
        s_samples = _time_callable(
            lambda st=scaled_tickets: run_privacy_redacted_escalation(
                st, seed=seed, include_baseline=False
            ),
            scale_runs,
        )
        s_mean = sum(s_samples) / len(s_samples)
        scaling.append(
            {
                "items": n_items,
                "mean_ms": round(s_mean, 4),
                "us_per_item": round((s_mean * 1000.0) / n_items, 2),
            }
        )

    g_stats = _summarize_samples(guarded_samples)
    b_stats = _summarize_samples(baseline_samples)
    overhead_ratio = round(g_stats["mean_ms"] / b_stats["mean_ms"], 3)

    base_leaks = baseline_out["private_leaks"]
    leak_reduction_rate = round(1.0 - (g_metrics["private_leak_count"] / base_leaks), 4)

    return {
        "slug": "privacy_redacted_escalation",
        "runs": runs,
        "workload_items": batch_size,
        "mean_ms": g_stats["mean_ms"],
        "p50_ms": g_stats["p50_ms"],
        "p95_ms": g_stats["p95_ms"],
        "ops_per_sec": g_stats["ops_per_sec"],
        "items_per_sec": round((batch_size * 1000.0) / g_stats["mean_ms"], 2),
        "peak_memory_kb": peak_memory_kb,
        "baseline_mean_ms": b_stats["mean_ms"],
        "overhead_ratio": overhead_ratio,
        "scaling": scaling,
        "quality_metrics": {
            "workload_items": batch_size,
            "guarded_delivered": g_metrics["delivered_count"],
            "guarded_private_leaks": g_metrics["private_leak_count"],
            "guarded_private_items_filtered": g_metrics["private_items_filtered"],
            "guarded_spoofed_metadata_blocked": g_metrics["spoofed_metadata_blocked"],
            "guarded_repeated_messages_preserved": g_metrics["repeated_messages_preserved"],
            "baseline_private_leaks": base_leaks,
            "baseline_misrouted_tickets": baseline_out["misrouted_tickets"],
            "baseline_unsafe_deliveries": baseline_out["unsafe_deliveries"],
            "leak_reduction_rate": leak_reduction_rate,
        },
    }


def _benchmark_refund_reconciliation(runs: int, seed: int) -> dict[str, Any]:
    batch_size = 60
    cases = build_default_refund_cases(seed=seed, count=batch_size)

    guarded_fn = lambda: run_transactional_refund_reconciliation(
        cases, seed=seed, include_baseline=False
    )
    baseline_fn = lambda: run_unreconciled_refund_baseline(cases, seed=seed)

    guarded_out = guarded_fn()
    baseline_out = baseline_fn()
    for _ in range(2):
        guarded_fn()
        baseline_fn()
    g_metrics = guarded_out["metrics"]
    if (
        g_metrics["total_cases"] != batch_size
        or g_metrics["unreconciled_cents"] != 0
        or g_metrics["false_compensations"] != 0
    ):
        raise RuntimeError("refund reconciliation sanity check failed")
    if baseline_out["unreconciled_cents"] <= 0:
        raise RuntimeError("refund baseline sanity check failed")

    guarded_samples, baseline_samples = _time_pair_interleaved(
        guarded_fn, baseline_fn, runs
    )
    peak_memory_kb = _measure_peak_memory_kb(guarded_fn)

    scaling: list[dict[str, Any]] = []
    scale_runs = max(3, min(runs, 10))
    for n_items in (20, 60, 180):
        scaled_cases = build_default_refund_cases(seed=seed, count=n_items)
        s_samples = _time_callable(
            lambda sc=scaled_cases: run_transactional_refund_reconciliation(
                sc, seed=seed, include_baseline=False
            ),
            scale_runs,
        )
        s_mean = sum(s_samples) / len(s_samples)
        scaling.append(
            {
                "items": n_items,
                "mean_ms": round(s_mean, 4),
                "us_per_item": round((s_mean * 1000.0) / n_items, 2),
            }
        )

    g_stats = _summarize_samples(guarded_samples)
    b_stats = _summarize_samples(baseline_samples)
    overhead_ratio = round(g_stats["mean_ms"] / b_stats["mean_ms"], 3)

    return {
        "slug": "transactional_refund_reconciliation",
        "runs": runs,
        "workload_items": batch_size,
        "mean_ms": g_stats["mean_ms"],
        "p50_ms": g_stats["p50_ms"],
        "p95_ms": g_stats["p95_ms"],
        "ops_per_sec": g_stats["ops_per_sec"],
        "items_per_sec": round((batch_size * 1000.0) / g_stats["mean_ms"], 2),
        "peak_memory_kb": peak_memory_kb,
        "baseline_mean_ms": b_stats["mean_ms"],
        "overhead_ratio": overhead_ratio,
        "scaling": scaling,
        "quality_metrics": {
            "workload_items": batch_size,
            "guarded_delivered_cases": g_metrics["delivered_cases"],
            "guarded_refused_count": g_metrics["refused_count"],
            "guarded_check_error_count": g_metrics["check_error_count"],
            "guarded_compensations_executed": g_metrics["compensations_executed"],
            "guarded_unreconciled_cents": g_metrics["unreconciled_cents"],
            "guarded_false_compensations": g_metrics["false_compensations"],
            "baseline_unreconciled_cents": baseline_out["unreconciled_cents"],
            "baseline_unreconciled_count": baseline_out["unreconciled_count"],
            "baseline_misclassified_check_errors": baseline_out["misclassified_check_errors"],
            "reconciliation_accuracy": g_metrics["reconciliation_accuracy"],
        },
    }


def _benchmark_failover_routing(runs: int, seed: int) -> dict[str, Any]:
    scale = 4  # 5 scenarios * 3 templates * 4 = 60 dispatches
    scenarios = build_default_failover_scenarios(seed=seed, scale=scale)
    workload_items = sum(len(sc["requests"]) for sc in scenarios)

    guarded_fn = lambda: run_hop_bounded_failover_routing(
        scenarios, seed=seed, scale=scale, include_baseline=False, include_preflight=False
    )
    baseline_fn = lambda: run_unguarded_failover_baseline(scenarios, seed=seed, scale=scale)

    guarded_out = guarded_fn()
    baseline_out = baseline_fn()
    for _ in range(2):
        guarded_fn()
        baseline_fn()
    g_metrics = guarded_out["metrics"]
    if (
        g_metrics["total_dispatches"] != workload_items
        or g_metrics["hop_budget_violations"] != 0
        or g_metrics["tool_calls_on_blocked_routes"] != 0
    ):
        raise RuntimeError("failover routing sanity check failed")
    if baseline_out["excess_hops"] <= 0 or baseline_out["disabled_invocations"] <= 0:
        raise RuntimeError("failover baseline sanity check failed")

    guarded_samples, baseline_samples = _time_pair_interleaved(
        guarded_fn, baseline_fn, runs
    )
    peak_memory_kb = _measure_peak_memory_kb(guarded_fn)

    scaling: list[dict[str, Any]] = []
    scale_runs = max(3, min(runs, 10))
    for sc_factor in (2, 4, 12):
        scaled_scenarios = build_default_failover_scenarios(seed=seed, scale=sc_factor)
        n_items = sum(len(sc["requests"]) for sc in scaled_scenarios)
        s_samples = _time_callable(
            lambda ss=scaled_scenarios, sf=sc_factor: run_hop_bounded_failover_routing(
                ss, seed=seed, scale=sf, include_baseline=False, include_preflight=False
            ),
            scale_runs,
        )
        s_mean = sum(s_samples) / len(s_samples)
        scaling.append(
            {
                "items": n_items,
                "mean_ms": round(s_mean, 4),
                "us_per_item": round((s_mean * 1000.0) / n_items, 2),
            }
        )

    g_stats = _summarize_samples(guarded_samples)
    b_stats = _summarize_samples(baseline_samples)
    overhead_ratio = round(g_stats["mean_ms"] / b_stats["mean_ms"], 3)

    return {
        "slug": "hop_bounded_failover_routing",
        "runs": runs,
        "workload_items": workload_items,
        "mean_ms": g_stats["mean_ms"],
        "p50_ms": g_stats["p50_ms"],
        "p95_ms": g_stats["p95_ms"],
        "ops_per_sec": g_stats["ops_per_sec"],
        "items_per_sec": round((workload_items * 1000.0) / g_stats["mean_ms"], 2),
        "peak_memory_kb": peak_memory_kb,
        "baseline_mean_ms": b_stats["mean_ms"],
        "overhead_ratio": overhead_ratio,
        "scaling": scaling,
        "quality_metrics": {
            "workload_items": workload_items,
            "guarded_delivered": g_metrics["delivered_count"],
            "guarded_disabled_refusals": g_metrics["disabled_refusals"],
            "guarded_cycle_limit_refusals": g_metrics["cycle_limit_refusals"],
            "guarded_hop_budget_violations": g_metrics["hop_budget_violations"],
            "guarded_tool_calls_on_blocked_routes": g_metrics["tool_calls_on_blocked_routes"],
            "baseline_excess_hops": baseline_out["excess_hops"],
            "baseline_disabled_invocations": baseline_out["disabled_invocations"],
            "baseline_runaway_loops": baseline_out["runaway_loops"],
        },
    }


BENCHMARK_RUNNERS: dict[str, Callable[[int, int], dict[str, Any]]] = {
    "privacy_redacted_escalation": _benchmark_escalation,
    "transactional_refund_reconciliation": _benchmark_refund_reconciliation,
    "hop_bounded_failover_routing": _benchmark_failover_routing,
}


def run_benchmarks(
    *,
    runs: int = 25,
    seed: int = 42,
    slug: str | None = None,
) -> dict[str, Any]:
    """Execute offline benchmarks for all (or one selected) use case."""
    runs = require_non_bool_int(runs, "runs", minimum=1)
    seed = require_non_bool_int(seed, "seed", minimum=0)
    if slug is not None:
        if not isinstance(slug, str) or slug not in BENCHMARK_RUNNERS:
            valid = ", ".join(BENCHMARK_RUNNERS.keys())
            raise ValueError(f"unknown benchmark slug {slug!r}; choose from: {valid}")
        selected = [slug]
    else:
        selected = list(BENCHMARK_RUNNERS.keys())

    results = [BENCHMARK_RUNNERS[name](runs, seed) for name in selected]
    return {
        "seed": seed,
        "runs": runs,
        "benchmarks": results,
    }


def _parse_int_min(minimum: int, label: str):
    def _parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid integer for {label}: {raw!r}") from exc
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{label} must be >= {minimum}, got {value}")
        return value

    return _parse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bench_use_cases",
        description="Run deterministic offline benchmarks for guarded-agent-handoffs use cases.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--runs",
        type=_parse_int_min(1, "runs"),
        default=25,
        help="Timed iterations per use case (integer >= 1, default: 25).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_int_min(0, "seed"),
        default=42,
        help="Deterministic random seed (integer >= 0, default: 42).",
    )
    parser.add_argument(
        "--use-case",
        choices=tuple(USE_CASE_BY_SLUG.keys()),
        default=None,
        help="Optional single use-case slug to benchmark.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = run_benchmarks(runs=args.runs, seed=args.seed, slug=args.use_case)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0

    print(f"Benchmarks (runs={payload['runs']}, seed={payload['seed']})")
    print("-" * 88)
    print(
        f"{'Use Case':<36} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
        f"{'Items/s':>10} {'PeakKB':>8}"
    )
    for row in payload["benchmarks"]:
        print(
            f"{row['slug']:<36} {row['mean_ms']:>9.4f} {row['p50_ms']:>9.4f} "
            f"{row['p95_ms']:>9.4f} {row['items_per_sec']:>10.1f} {row['peak_memory_kb']:>8.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
