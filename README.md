# Guarded agent handoffs

A support specialist needs a customer's question, while internal tool results and private notes should stay with the original team. This small Python runner separates the local audit history from the messages passed to each specialist. It also demonstrates an important operational distinction. Rejecting a final reply can prevent delivery, but a tool may already have run.

## Quickstart

Use Python 3.11 or newer from the repository root. The demo uses synthetic orders, deterministic routing and in-memory checks. It needs no packages, network access or API keys.

```sh
python -B -m routing
python -B -m routing "Can I return my order?"
python -B -m routing "Track my order" --block-final
python -B -m unittest discover -s tests -v
```

The first command forwards two identical greetings and the current request while excluding internal records. The second chooses the returns specialist because return terms take precedence over order terms. The third reports a final refusal. Its event list includes `tool_completed` and omits `delivered`.

## Decision boundaries

![Agents validate each handoff and the recipient’s history before checking tool calls, results and the final reply.](docs/architecture.svg)

Trusted routing rules determine the destination from the current request. A caller may pass exactly two metadata fields. The reason must agree with triage and priority must be `normal` or `urgent`. A disabled or missing transfer stops execution. A trusted forwarding map can direct a specialist to another destination, subject to a fixed hop limit.

The runner combines prior, intermediate and current records in order. It forwards only nonprivate user and assistant messages. It preserves repeated messages as distinct occurrences. This relies on accurate labels and does not detect secrets embedded in ordinary text. The local audit retains the original records. Only event names appear in the demo report.

Policy functions return a boolean. An explicit refusal raises `Refused`. An exception or invalid verdict raises `CheckError`. Both stop execution. To experiment with different policies, inject a callable into `Runner` through `initial`, `destination`, `before`, `after` or `final`. Passing `destination=None` disables only that optional check. The demonstration tool performs a local lookup. Any replacement that writes external state needs its own retry and compensation rules.

## Practical Use Cases

Three deterministic offline scenarios under `use_cases/` apply `Runner`, `History`, `Transfer`, `Metadata`, and `checks` to operational support workflows:

1. **Privacy-Redacted Support Escalation & DLP Audit Pipeline** (`use_cases/privacy_redacted_escalation.py`): Routes multi-turn support tickets containing private internal notes, raw tool traces, and repeated customer confirmations through `History.recipient_view()`, `Metadata.parse()`, and a custom `destination` DLP guardrail. On the 12-ticket default suite, it filters all 10 non-public records, blocks 2 spoofed/mismatched metadata payloads and 1 public card-number leak with zero tool calls, preserves 3 repeated public utterances, and separates a checker timeout (`CheckError`) from policy refusals (`Refused`), compared to 11 leaks and 2 misroutes in an unguarded baseline.
2. **Side-Effect-Safe Refund Execution & Compensation Ledger** (`use_cases/transactional_refund_reconciliation.py`): Runs refund and replacement tool calls through all five guardrail stages (`input`, `destination`, `tool_input`, `tool_output`, `final`) against an in-memory `TransactionalLedger`. Uses `Runner.audit` (`tool_completed` without `delivered`) to detect and compensate all 4 committed-but-undelivered post-tool blocks (USD 272.00 / 27,200 cents total across 10 cases, including non-bool checker faults) while issuing zero compensations for pre-tool blocks and leaving USD 0.00 unreconciled (vs USD 272.00 unreconciled and 3 misclassified `CheckError` incidents in an unreconciled baseline).
3. **Hop-Bounded Multi-Queue Failover Routing & Topology Preflight** (`use_cases/hop_bounded_failover_routing.py`): Validates candidate routing tables via `Runner` construction and canary probes (verifying 1 valid failover candidate across 3 canary probes and rejecting 4 malformed configs with duplicate destinations, duplicate reasons, unknown destinations, or non-boolean `enabled` flags) and dispatches 15 requests across 5 failover topologies—direct routing with return-over-order precedence, valid 2-hop overflow forwarding, disabled-queue circuit breaking, cyclic forwarding capped at `limit`, and over-budget acyclic chains—with zero hop violations and zero blocked-route tool calls (vs 19 excess hops, 2 runaway loops, and 2 disabled-queue invocations in an unguarded baseline).

```sh
python -B -m use_cases
python -B -m use_cases --json --seed 42
python -B -m use_cases --use-case transactional_refund_reconciliation --json
```

## Benchmarks

The offline benchmark harness in `benchmarks/bench_use_cases.py` compares each guarded workflow against a symmetric unguarded baseline on pre-built 60-item batches using interleaved `time.perf_counter()` timing (25 runs, seed 42), isolated `tracemalloc` peak memory measurement, and 3-point linear scaling sweeps:

```sh
python -B -m benchmarks.bench_use_cases
python -B -m benchmarks.bench_use_cases --json --runs 25 --seed 42
```

Measured local results (Python 3.13 on Windows, `runs=25`, `seed=42`, 60 items per batch; `Overhead vs Baseline` compares full end-to-end validated API latency with failover preflight disabled during dispatch timing; wall-clock timings vary by machine while safety/quality metrics are deterministic):

| Use Case (60-item batch) | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (items/s) | Peak Mem (KB) | Overhead vs Baseline | Deterministic Safety Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `privacy_redacted_escalation` | 2.08 | 2.07 | 2.17 | 28,798 | 100.84 | 2.16x | 0 vs 55 sensitive leaks (100% reduction) |
| `transactional_refund_reconciliation` | 1.12 | 1.10 | 1.22 | 53,357 | 93.20 | 1.17x | USD 0 vs USD 1,632.00 unreconciled; 0 vs 18 misclassified faults |
| `hop_bounded_failover_routing` | 0.78 | 0.77 | 0.85 | 76,511 | 44.71 | 4.08x | 0 vs 76 excess hops, 0 vs 8 disabled invocations |

## Code map

| File | Responsibility |
| --- | --- |
| `routing/__init__.py` | Defines the package. |
| `routing/models.py` | Defines immutable message, history, route, metadata and result types. Builds the filtered recipient view. |
| `routing/checks.py` | Distinguishes refusal from evaluation failure and wraps the tool with checks. |
| `routing/runner.py` | Classifies requests, validates transfers, applies the hop limit and records effects. |
| `routing/__main__.py` | Runs the synthetic support scenarios and prints a JSON report. |
| `use_cases/__init__.py` | Exports the practical use-case registry, runners, and default workload builders. |
| `use_cases/__main__.py` | CLI entrypoint running all or selected use cases offline in text or JSON mode. |
| `use_cases/_validation.py` | Shared strict input validators (exact non-bool integers, booleans, strings, sequences, mappings). |
| `use_cases/privacy_redacted_escalation.py` | Multi-turn PII-isolated escalation and recipient-view DLP audit pipeline with baseline. |
| `use_cases/transactional_refund_reconciliation.py` | Transactional refund ledger with post-block audit reconciliation and compensation. |
| `use_cases/hop_bounded_failover_routing.py` | Routing topology preflight checks and hop-bounded multi-queue failover simulator. |
| `benchmarks/__init__.py` | Marks the offline benchmark package. |
| `benchmarks/bench_use_cases.py` | Interleaved latency, isolated peak memory, scaling, and baseline benchmark harness. |
| `tests/test_routing.py` | Checks routing, isolation, order of checks, rejected calls, retained effects and cycles. |
| `tests/test_use_cases.py` | Tests all use cases, baselines, boundary validation, copy isolation, determinism, and benchmarks. |

## References

This independent, deterministic example draws on the OpenAI Agents SDK guides to [handoffs](https://openai.github.io/openai-agents-python/handoffs/) and [guardrails](https://openai.github.io/openai-agents-python/guardrails/). The [upstream Python SDK](https://github.com/openai/openai-agents-python) supports additional execution modes. This example uses blocking checks and local history throughout.
