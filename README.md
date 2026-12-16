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

```mermaid
flowchart TD
    A[Input check] --> B[Select enabled route and validate metadata]
    B --> C[Build recipient history]
    C --> D[Check destination input]
    D -->|Forward within hop limit| D
    D -->|Handle locally| E[Check tool arguments]
    E --> F[Call tool and record completion]
    F --> G[Check tool result]
    G --> H[Check final reply]
    H --> I[Deliver]
```

Trusted routing rules determine the destination from the current request. A caller may pass exactly two metadata fields. The reason must agree with triage and priority must be `normal` or `urgent`. A disabled or missing transfer stops execution. A trusted forwarding map can direct a specialist to another destination, subject to a fixed hop limit.

The runner combines prior, intermediate and current records in order. It forwards only nonprivate user and assistant messages. It preserves repeated messages as distinct occurrences. This relies on accurate labels and does not detect secrets embedded in ordinary text. The local audit retains the original records. Only event names appear in the demo report.

Policy functions return a boolean. An explicit refusal raises `Refused`. An exception or invalid verdict raises `CheckError`. Both stop execution. To experiment with different policies, inject a callable into `Runner` through `initial`, `destination`, `before`, `after` or `final`. Passing `destination=None` disables only that optional check. The demonstration tool performs a local lookup. Any replacement that writes external state needs its own retry and compensation rules.

## Code map

| File | Responsibility |
| --- | --- |
| `routing/__init__.py` | Defines the package. |
| `routing/models.py` | Defines immutable message, history, route, metadata and result types. Builds the filtered recipient view. |
| `routing/checks.py` | Distinguishes refusal from evaluation failure and wraps the tool with checks. |
| `routing/runner.py` | Classifies requests, validates transfers, applies the hop limit and records effects. |
| `routing/__main__.py` | Runs the synthetic support scenarios and prints a JSON report. |
| `tests/test_routing.py` | Checks routing, isolation, order of checks, rejected calls, retained effects and cycles. |

## References

This independent, deterministic example draws on the OpenAI Agents SDK guides to [handoffs](https://openai.github.io/openai-agents-python/handoffs/) and [guardrails](https://openai.github.io/openai-agents-python/guardrails/). The [upstream Python SDK](https://github.com/openai/openai-agents-python) supports additional execution modes. This example uses blocking checks and local history throughout.
