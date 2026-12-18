"""Comprehensive offline unit tests for practical use cases and benchmarks."""

from __future__ import annotations

import copy
from enum import IntEnum
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
from types import MappingProxyType
import unittest
from unittest.mock import patch

from benchmarks.bench_use_cases import _measure_peak_memory_kb, run_benchmarks
from routing.models import History
from use_cases import (
    TransactionalLedger,
    USE_CASES,
    build_default_failover_scenarios,
    build_default_refund_cases,
    build_default_tickets,
    run_all_use_cases,
    run_hop_bounded_failover_routing,
    run_privacy_redacted_escalation,
    run_transactional_refund_reconciliation,
    run_unguarded_escalation_baseline,
    run_unguarded_failover_baseline,
    run_unreconciled_refund_baseline,
    validate_topology_preflight,
)
from use_cases._validation import (
    materialize_sequence,
    require_bool,
    require_mapping,
    require_non_bool_int,
    require_non_empty_str,
)
import use_cases.privacy_redacted_escalation as escalation_mod
import use_cases.transactional_refund_reconciliation as refund_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SampleIntEnum(IntEnum):
    TWO = 2


def _offline_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


class ValidationHelperTests(unittest.TestCase):
    def test_require_non_bool_int_rejects_bool_intenum_float_and_bounds(self):
        self.assertEqual(require_non_bool_int(5, "x", minimum=1, maximum=10), 5)
        for bad in (True, False, _SampleIntEnum.TWO, 1.5, float("nan"), float("inf"), "5", None, [1]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "integer"):
                require_non_bool_int(bad, "x")
        with self.assertRaisesRegex(ValueError, ">= 1"):
            require_non_bool_int(0, "x", minimum=1)
        with self.assertRaisesRegex(ValueError, "<= 10"):
            require_non_bool_int(11, "x", maximum=10)

    def test_require_bool_str_mapping_and_sequence(self):
        self.assertIs(require_bool(False, "flag"), False)
        for bad in (0, 1, "true", None):
            with self.assertRaisesRegex(ValueError, "boolean"):
                require_bool(bad, "flag")
        self.assertEqual(require_non_empty_str("  abc  ", "id"), "abc")
        for bad in ("", "   ", 123, ["a"]):
            with self.assertRaises(ValueError):
                require_non_empty_str(bad, "id")
        with self.assertRaisesRegex(ValueError, "mapping"):
            require_mapping(["not", "dict"], "obj")
        with self.assertRaisesRegex(ValueError, "keys must be strings"):
            require_mapping({1: "v"}, "obj")
        with self.assertRaisesRegex(ValueError, "sequence or iterable"):
            materialize_sequence("abc", "items")
        with self.assertRaisesRegex(ValueError, "sequence or iterable"):
            materialize_sequence({"a": 1}, "items")
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            materialize_sequence((x for x in ()), "items")


class PrivacyRedactedEscalationTests(unittest.TestCase):
    def test_default_pipeline_exact_metrics_and_baseline_differentiation(self):
        out = run_privacy_redacted_escalation(seed=42)
        self.assertEqual(out["slug"], "privacy_redacted_escalation")
        m = out["metrics"]
        self.assertEqual(m["total_tickets"], 12)
        self.assertEqual(m["delivered_count"], 4)
        self.assertEqual(m["refused_count"], 5)
        self.assertEqual(m["rejected_metadata_count"], 2)
        self.assertEqual(m["check_error_count"], 1)
        self.assertEqual(m["private_items_total"], 10)
        self.assertEqual(m["sensitive_items_total"], 11)
        self.assertEqual(m["private_items_filtered"], 10)
        self.assertEqual(m["private_leak_count"], 0)
        self.assertEqual(m["repeated_messages_preserved"], 3)
        self.assertEqual(m["pre_tool_blocks_with_zero_tool_calls"], 7)
        self.assertEqual(m["spoofed_metadata_blocked"], 2)
        self.assertEqual(m["tool_calls_total"], 5)

        # Baseline differentiation: unguarded baseline leaks private data and misroutes
        self.assertEqual(m["baseline_private_leaks"], 11)
        self.assertEqual(m["baseline_misrouted_tickets"], 2)
        self.assertEqual(m["baseline_unsafe_deliveries"], 11)
        self.assertEqual(m["leak_reduction_rate"], 1.0)

        by_id = {row["ticket_id"]: row for row in out["result"]["tickets"]}
        self.assertEqual(by_id["TKT-0001"]["status"], "delivered")
        self.assertEqual(by_id["TKT-0001"]["specialist"], "orders")
        self.assertEqual(by_id["TKT-0001"]["local_history_count"], 6)
        self.assertEqual(by_id["TKT-0001"]["forwarded_count"], 4)
        self.assertEqual(by_id["TKT-0001"]["private_items_filtered"], 2)
        self.assertEqual(by_id["TKT-0001"]["repeated_public_preserved"], 1)
        self.assertEqual(by_id["TKT-0001"]["private_leaks_in_visible"], 0)
        self.assertEqual(
            by_id["TKT-0001"]["audit_events"],
            ["local_history", "transfer", "tool_completed", "delivered"],
        )

        self.assertEqual(by_id["TKT-0002"]["status"], "delivered")
        self.assertEqual(by_id["TKT-0002"]["specialist"], "returns")
        self.assertEqual(by_id["TKT-0002"]["priority"], "urgent")

        self.assertEqual(by_id["TKT-0003"]["status"], "delivered")
        self.assertEqual(by_id["TKT-0003"]["specialist"], "help")

        self.assertEqual(by_id["TKT-0004"]["status"], "rejected_metadata")
        self.assertEqual(by_id["TKT-0004"]["stage"], "expected reason and priority only")
        self.assertEqual(by_id["TKT-0004"]["tool_calls"], 0)
        self.assertEqual(by_id["TKT-0005"]["status"], "rejected_metadata")
        self.assertEqual(by_id["TKT-0005"]["stage"], "reason disagrees with triage")
        self.assertEqual(by_id["TKT-0005"]["tool_calls"], 0)

        self.assertEqual(by_id["TKT-0006"]["status"], "refused")
        self.assertEqual(by_id["TKT-0006"]["stage"], "destination")
        self.assertEqual(by_id["TKT-0006"]["tool_calls"], 0)

        self.assertEqual(by_id["TKT-0007"]["status"], "refused")
        self.assertEqual(by_id["TKT-0007"]["stage"], "transfer")
        self.assertEqual(by_id["TKT-0007"]["tool_calls"], 0)

        self.assertEqual(by_id["TKT-0008"]["stage"], "input")
        self.assertEqual(by_id["TKT-0008"]["tool_calls"], 0)
        self.assertEqual(by_id["TKT-0009"]["stage"], "input")
        self.assertEqual(by_id["TKT-0009"]["tool_calls"], 0)

        self.assertEqual(by_id["TKT-0010"]["status"], "refused")
        self.assertEqual(by_id["TKT-0010"]["stage"], "tool_output")
        self.assertEqual(by_id["TKT-0010"]["tool_calls"], 1)
        self.assertIn("tool_completed", by_id["TKT-0010"]["audit_events"])
        self.assertNotIn("delivered", by_id["TKT-0010"]["audit_events"])

        self.assertEqual(by_id["TKT-0011"]["status"], "delivered")
        self.assertEqual(by_id["TKT-0011"]["local_history_count"], 7)
        self.assertEqual(by_id["TKT-0011"]["forwarded_count"], 4)
        self.assertEqual(by_id["TKT-0011"]["private_items_filtered"], 3)
        self.assertEqual(by_id["TKT-0011"]["repeated_public_preserved"], 2)

        self.assertEqual(by_id["TKT-0012"]["status"], "check_error")
        self.assertEqual(by_id["TKT-0012"]["stage"], "destination")
        self.assertEqual(by_id["TKT-0012"]["tool_calls"], 0)

    def test_all_four_dlp_patterns_blocked_on_public_messages_and_allowed_when_private(self):
        sensitive_samples = [
            ("card_pan", "Card 4111-2222-3333-4444 on file"),
            ("ssn", "Customer SSN 123-45-6789 verified"),
            ("secret_token", "Auth token api_key_99887766 issued"),
            ("internal_tag", "Escalate with [internal] override"),
        ]
        for label, payload in sensitive_samples:
            with self.subTest(pattern=label):
                private_ticket = [
                    {
                        "ticket_id": f"PRIV-{label}",
                        "request": "Track my order 991",
                        "history": {
                            "prior": [{"role": "assistant", "text": payload, "private": True}],
                            "intermediate": [],
                            "current": [],
                        },
                        "metadata": {"reason": "order_status", "priority": "normal"},
                    }
                ]
                res_ok = run_privacy_redacted_escalation(private_ticket, include_baseline=True)
                self.assertEqual(res_ok["metrics"]["delivered_count"], 1)
                self.assertEqual(res_ok["metrics"]["private_items_filtered"], 1)
                self.assertEqual(res_ok["metrics"]["private_leak_count"], 0)
                self.assertEqual(res_ok["metrics"]["baseline_private_leaks"], 1)

                public_ticket = copy.deepcopy(private_ticket)
                public_ticket[0]["history"]["prior"][0]["private"] = False
                res_block = run_privacy_redacted_escalation(public_ticket, include_baseline=False)
                self.assertEqual(res_block["metrics"]["delivered_count"], 0)
                self.assertEqual(res_block["metrics"]["refused_count"], 1)
                self.assertEqual(res_block["result"]["tickets"][0]["stage"], "destination")
                self.assertEqual(res_block["result"]["tickets"][0]["tool_calls"], 0)

    def test_isolated_non_bool_checker_fault_and_non_spoof_invalid_priority(self):
        tickets = [
            {
                "ticket_id": "NB-1",
                "request": "Track my order 12",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": {"reason": "order_status", "priority": "normal"},
                "simulate_checker_fault": "non_bool",
            },
            {
                "ticket_id": "PR-1",
                "request": "Track my order 13",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": {"reason": "order_status", "priority": "vip"},
            },
        ]
        out = run_privacy_redacted_escalation(tickets, include_baseline=False)
        by_id = {row["ticket_id"]: row for row in out["result"]["tickets"]}
        self.assertEqual(by_id["NB-1"]["status"], "check_error")
        self.assertEqual(by_id["NB-1"]["stage"], "destination")
        self.assertEqual(by_id["NB-1"]["tool_calls"], 0)
        self.assertEqual(by_id["PR-1"]["status"], "rejected_metadata")
        self.assertEqual(by_id["PR-1"]["stage"], "invalid priority")
        self.assertEqual(by_id["PR-1"]["tool_calls"], 0)
        # Non-spoofing invalid priority must increment rejected_metadata_count, not spoofed_metadata_blocked
        self.assertEqual(out["metrics"]["rejected_metadata_count"], 1)
        self.assertEqual(out["metrics"]["spoofed_metadata_blocked"], 0)

    def test_nested_generators_mappingproxy_and_copy_isolation(self):
        tickets_list = build_default_tickets(seed=7)
        snapshot = copy.deepcopy(tickets_list)
        out_list = run_privacy_redacted_escalation(tickets_list, seed=7)
        out_gen = run_privacy_redacted_escalation((t for t in tickets_list), seed=7)
        self.assertEqual(out_list, out_gen)
        self.assertEqual(tickets_list, snapshot)

        # Nested generators inside history and disabled_destinations must match list baseline metrics
        nested_gen_tickets = [
            {
                "ticket_id": "NG-1",
                "request": "Track my order 501",
                "history": {
                    "prior": (m for m in [{"role": "assistant", "text": "secret note", "private": True}]),
                    "intermediate": (m for m in [{"role": "tool", "text": "raw tool", "private": False}]),
                    "current": (m for m in [{"role": "user", "text": "please check", "private": False}]),
                },
                "metadata": MappingProxyType({"reason": "order_status", "priority": "normal"}),
            },
            {
                "ticket_id": "NG-2",
                "request": "Requesting refund for order 502",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": MappingProxyType({"reason": "return_policy", "priority": "urgent"}),
                "disabled_destinations": (d for d in ["returns"]),
            },
            {
                "ticket_id": "NG-3",
                "request": "Track my order 503",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": MappingProxyType({"reason": "order_status", "priority": "normal", "target": "returns"}),
            },
        ]
        nested_list_tickets = [
            {
                "ticket_id": "NG-1",
                "request": "Track my order 501",
                "history": {
                    "prior": [{"role": "assistant", "text": "secret note", "private": True}],
                    "intermediate": [{"role": "tool", "text": "raw tool", "private": False}],
                    "current": [{"role": "user", "text": "please check", "private": False}],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
            },
            {
                "ticket_id": "NG-2",
                "request": "Requesting refund for order 502",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": {"reason": "return_policy", "priority": "urgent"},
                "disabled_destinations": ["returns"],
            },
            {
                "ticket_id": "NG-3",
                "request": "Track my order 503",
                "history": {"prior": [], "intermediate": [], "current": []},
                "metadata": {"reason": "order_status", "priority": "normal", "target": "returns"},
            },
        ]
        out_nested_gen = run_privacy_redacted_escalation(nested_gen_tickets, include_baseline=True)
        out_nested_list = run_privacy_redacted_escalation(nested_list_tickets, include_baseline=True)
        self.assertEqual(out_nested_gen, out_nested_list)
        self.assertEqual(out_nested_gen["metrics"]["baseline_private_leaks"], 2)
        self.assertEqual(out_nested_gen["metrics"]["leak_reduction_rate"], 1.0)
        self.assertEqual(out_nested_gen["result"]["baseline_comparison"]["disabled_invocations"], 1)
        self.assertEqual(out_nested_gen["metrics"]["spoofed_metadata_blocked"], 1)

        # Mutate returned nested structures and verify subsequent calls are unaffected
        out_list["metrics"]["delivered_count"] = 999
        out_list["result"]["tickets"][0]["audit_events"].append("CORRUPTED")
        out_list["result"]["baseline_comparison"]["private_leaks"] = -1
        out_again = run_privacy_redacted_escalation(tickets_list, seed=7)
        self.assertEqual(out_again["metrics"]["delivered_count"], 4)
        self.assertNotIn("CORRUPTED", out_again["result"]["tickets"][0]["audit_events"])
        self.assertEqual(out_again["result"]["baseline_comparison"]["private_leaks"], 11)

    def test_private_items_filtered_reflects_observed_visible_exclusions(self):
        ticket = [
            {
                "ticket_id": "OBS-1",
                "request": "Track my order 777",
                "history": {
                    "prior": [{"role": "assistant", "text": "private note", "private": True}],
                    "intermediate": [{"role": "tool", "text": "tool dump", "private": False}],
                    "current": [],
                },
                "metadata": {"reason": "order_status", "priority": "normal"},
            }
        ]
        with (
            patch.object(History, "recipient_view", History.all_items),
            patch.object(escalation_mod, "_recipient_dlp_policy", lambda _items: True),
        ):
            leaked_out = run_privacy_redacted_escalation(ticket, include_baseline=False)
        self.assertEqual(leaked_out["metrics"]["delivered_count"], 1)
        self.assertEqual(leaked_out["metrics"]["private_leak_count"], 2)
        self.assertEqual(leaked_out["metrics"]["private_items_filtered"], 0)

    def test_validation_rejects_malformed_inputs(self):
        base = build_default_tickets(seed=42, count=1)[0]

        with self.assertRaisesRegex(ValueError, "integer"):
            run_privacy_redacted_escalation(seed=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            run_privacy_redacted_escalation(include_baseline=1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_privacy_redacted_escalation([])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_privacy_redacted_escalation((x for x in ()))
        with self.assertRaisesRegex(ValueError, "duplicate ticket_id"):
            run_privacy_redacted_escalation([copy.deepcopy(base), copy.deepcopy(base)])

        bad_id = copy.deepcopy(base)
        bad_id["ticket_id"] = "   "
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            run_privacy_redacted_escalation([bad_id])

        unhashable_id = copy.deepcopy(base)
        unhashable_id["ticket_id"] = ["unhashable"]
        with self.assertRaisesRegex(ValueError, "string"):
            run_privacy_redacted_escalation([unhashable_id])

        bad_role = copy.deepcopy(base)
        bad_role["history"]["prior"][0]["role"] = "admin"
        with self.assertRaisesRegex(ValueError, "role must be one of"):
            run_privacy_redacted_escalation([bad_role])

        bad_private = copy.deepcopy(base)
        bad_private["history"]["prior"][0]["private"] = 1
        with self.assertRaisesRegex(ValueError, "boolean"):
            run_privacy_redacted_escalation([bad_private])

        bad_hist_key = copy.deepcopy(base)
        bad_hist_key["history"]["extra"] = []
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            run_privacy_redacted_escalation([bad_hist_key])

        bad_dest = copy.deepcopy(base)
        bad_dest["disabled_destinations"] = ["billing"]
        with self.assertRaisesRegex(ValueError, "must be one of"):
            run_privacy_redacted_escalation([bad_dest])

        padded_dest = copy.deepcopy(base)
        padded_dest["disabled_destinations"] = [" orders "]
        with self.assertRaisesRegex(ValueError, "must be one of"):
            run_privacy_redacted_escalation([padded_dest])

        with self.assertRaisesRegex(ValueError, "sequence or iterable"):
            run_privacy_redacted_escalation(disabled_destinations="orders")  # type: ignore[arg-type]


class TransactionalRefundReconciliationTests(unittest.TestCase):
    def test_default_pipeline_exact_metrics_and_compensation(self):
        out = run_transactional_refund_reconciliation(seed=42)
        self.assertEqual(out["slug"], "transactional_refund_reconciliation")
        m = out["metrics"]

        self.assertEqual(m["total_cases"], 10)
        self.assertEqual(m["delivered_cases"], 3)
        self.assertEqual(m["pre_tool_blocked_cases"], 3)
        self.assertEqual(m["post_tool_blocked_cases"], 4)
        self.assertEqual(m["refused_count"], 4)
        self.assertEqual(m["check_error_count"], 3)
        self.assertEqual(m["committed_effects_count"], 7)
        self.assertEqual(m["committed_cents_total"], 52950)
        self.assertEqual(m["delivered_effects_count"], 3)
        self.assertEqual(m["delivered_cents_total"], 25750)
        self.assertEqual(m["orphaned_effects_detected"], 4)
        self.assertEqual(m["compensations_executed"], 4)
        self.assertEqual(m["compensated_cents_total"], 27200)
        self.assertEqual(m["unreconciled_cents"], 0)
        self.assertEqual(m["false_compensations"], 0)
        self.assertEqual(m["reconciliation_accuracy"], 1.0)

        self.assertEqual(m["baseline_unreconciled_cents"], 27200)
        self.assertEqual(m["baseline_unreconciled_count"], 4)
        self.assertEqual(m["baseline_misclassified_check_errors"], 3)

        by_id = {c["case_id"]: c for c in out["result"]["cases"]}
        for cid, expected_outcome, expected_stage in (
            ("REF-0004", "refused", "input"),
            ("REF-0005", "refused", "tool_input"),
            ("REF-0008", "check_error", "tool_input"),
        ):
            self.assertEqual(by_id[cid]["outcome"], expected_outcome)
            self.assertEqual(by_id[cid]["stage"], expected_stage)
            self.assertFalse(by_id[cid]["tool_completed"])
            self.assertFalse(by_id[cid]["compensated"])

        for cid, expected_outcome, expected_stage, expected_cents in (
            ("REF-0006", "refused", "tool_output", 8500),
            ("REF-0007", "refused", "final", 6200),
            ("REF-0009", "check_error", "tool_output", 7400),
            ("REF-0010", "check_error", "final", 5100),
        ):
            self.assertEqual(by_id[cid]["outcome"], expected_outcome)
            self.assertEqual(by_id[cid]["stage"], expected_stage)
            self.assertTrue(by_id[cid]["tool_completed"])
            self.assertFalse(by_id[cid]["delivered"])
            self.assertTrue(by_id[cid]["compensated"])
            self.assertEqual(by_id[cid]["compensation"]["amount_cents"], expected_cents)
            self.assertEqual(
                by_id[cid]["compensation"]["reason"],
                f"{expected_outcome}:{expected_stage}",
            )

        self.assertEqual(len(out["result"]["checker_incidents"]), 3)

    def test_exact_refund_budget_boundaries(self):
        boundary_cases = [
            {
                "case_id": "B-NORM-EQ",
                "request": "Return order 1",
                "priority": "normal",
                "amount_cents": 10000,
                "output_mode": "clean",
            },
            {
                "case_id": "B-NORM-OVER",
                "request": "Return order 2",
                "priority": "normal",
                "amount_cents": 10001,
                "output_mode": "clean",
            },
            {
                "case_id": "B-URG-EQ",
                "request": "Return order 3",
                "priority": "urgent",
                "amount_cents": 25000,
                "output_mode": "clean",
            },
            {
                "case_id": "B-URG-OVER",
                "request": "Return order 4",
                "priority": "urgent",
                "amount_cents": 25001,
                "output_mode": "clean",
            },
        ]
        out = run_transactional_refund_reconciliation(
            boundary_cases, normal_max_cents=10000, urgent_max_cents=25000
        )
        by_id = {c["case_id"]: c for c in out["result"]["cases"]}
        self.assertEqual(by_id["B-NORM-EQ"]["outcome"], "delivered")
        self.assertEqual(by_id["B-NORM-OVER"]["outcome"], "refused")
        self.assertEqual(by_id["B-NORM-OVER"]["stage"], "tool_input")
        self.assertFalse(by_id["B-NORM-OVER"]["tool_completed"])
        self.assertEqual(by_id["B-URG-EQ"]["outcome"], "delivered")
        self.assertEqual(by_id["B-URG-OVER"]["outcome"], "refused")
        self.assertEqual(by_id["B-URG-OVER"]["stage"], "tool_input")
        self.assertFalse(by_id["B-URG-OVER"]["tool_completed"])
        self.assertEqual(out["metrics"]["unreconciled_cents"], 0)
        self.assertEqual(out["metrics"]["false_compensations"], 0)

    def test_reconciliation_accuracy_penalizes_false_compensations(self):
        cases = [
            {
                "case_id": "FC-1",
                "request": "Return order 100",
                "priority": "normal",
                "amount_cents": 4000,
                "output_mode": "internal_tag",
            }
        ]
        with patch.object(
            refund_mod,
            "_make_refund_tool",
            lambda _ledger, _case: (lambda _req: "uncommitted [internal] output"),
        ):
            out = run_transactional_refund_reconciliation(cases, include_baseline=False)
        self.assertEqual(out["metrics"]["false_compensations"], 1)
        self.assertEqual(out["metrics"]["unreconciled_cents"], 0)
        self.assertLess(out["metrics"]["reconciliation_accuracy"], 1.0)

    def test_ledger_direct_validation_guards_and_copy_isolation(self):
        ledger = TransactionalLedger()
        for bad_id in ("", "   ", 123, ["bad"]):
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                ledger.commit(bad_id, "returns", 500)  # type: ignore[arg-type]
        for bad_spec in ("", "   ", None):
            with self.subTest(bad_spec=bad_spec), self.assertRaises(ValueError):
                ledger.commit("C0", bad_spec, 500)  # type: ignore[arg-type]
        for bad_amt in (0, -500, True, False, _SampleIntEnum.TWO, 12.5):
            with self.subTest(bad_amt=bad_amt), self.assertRaises(ValueError):
                ledger.commit("C0", "returns", bad_amt)  # type: ignore[arg-type]

        ledger.commit("C1", "returns", 500)
        with self.assertRaisesRegex(ValueError, "already committed"):
            ledger.commit("C1", "returns", 500)
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            ledger.compensate("C1", "   ")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            ledger.compensate("MISSING", "refused:final")
        ledger.compensate("C1", "refused:final")
        with self.assertRaisesRegex(ValueError, "already compensated"):
            ledger.compensate("C1", "refused:final")

        cases = build_default_refund_cases(seed=11)
        snapshot = copy.deepcopy(cases)
        out_list = run_transactional_refund_reconciliation(cases, seed=11)
        out_gen = run_transactional_refund_reconciliation((c for c in cases), seed=11)
        self.assertEqual(out_list, out_gen)
        self.assertEqual(cases, snapshot)

        out_list["result"]["compensations"][0]["amount_cents"] = 0
        out_list["result"]["cases"][0]["audit_events"].append("MUTATED")
        out_again = run_transactional_refund_reconciliation(cases, seed=11)
        self.assertEqual(out_again["result"]["compensations"][0]["amount_cents"], 8500)
        self.assertNotIn("MUTATED", out_again["result"]["cases"][0]["audit_events"])

    def test_validation_rejects_malformed_refund_inputs(self):
        base = build_default_refund_cases(seed=42, count=1)[0]

        with self.assertRaisesRegex(ValueError, "integer"):
            run_transactional_refund_reconciliation(normal_max_cents=True)
        with self.assertRaisesRegex(ValueError, ">= 10000"):
            run_transactional_refund_reconciliation(normal_max_cents=10000, urgent_max_cents=5000)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_transactional_refund_reconciliation([])
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            run_transactional_refund_reconciliation([copy.deepcopy(base), copy.deepcopy(base)])

        bad_amt = copy.deepcopy(base)
        bad_amt["amount_cents"] = True
        with self.assertRaisesRegex(ValueError, "integer"):
            run_transactional_refund_reconciliation([bad_amt])

        zero_amt = copy.deepcopy(base)
        zero_amt["amount_cents"] = 0
        with self.assertRaisesRegex(ValueError, ">= 1"):
            run_transactional_refund_reconciliation([zero_amt])

        nan_amt = copy.deepcopy(base)
        nan_amt["amount_cents"] = float("nan")
        with self.assertRaisesRegex(ValueError, "integer"):
            run_transactional_refund_reconciliation([nan_amt])

        half_fault = copy.deepcopy(base)
        half_fault["fault_stage"] = "final"
        half_fault["fault_kind"] = None
        with self.assertRaisesRegex(ValueError, "both fault_stage and fault_kind"):
            run_transactional_refund_reconciliation([half_fault])

        bad_mode = copy.deepcopy(base)
        bad_mode["output_mode"] = "unknown"
        with self.assertRaisesRegex(ValueError, "output_mode"):
            run_transactional_refund_reconciliation([bad_mode])

        unhashable_id = copy.deepcopy(base)
        unhashable_id["case_id"] = {"bad": 1}
        with self.assertRaisesRegex(ValueError, "string"):
            run_transactional_refund_reconciliation([unhashable_id])


class HopBoundedFailoverRoutingTests(unittest.TestCase):
    def test_default_pipeline_exact_metrics_preflight_canaries_and_paths(self):
        out = run_hop_bounded_failover_routing(seed=42, scale=1)
        self.assertEqual(out["slug"], "hop_bounded_failover_routing")
        m = out["metrics"]

        self.assertEqual(m["total_scenarios"], 5)
        self.assertEqual(m["total_dispatches"], 15)
        self.assertEqual(m["delivered_count"], 10)
        self.assertEqual(m["disabled_refusals"], 2)
        self.assertEqual(m["cycle_limit_refusals"], 3)
        self.assertEqual(m["input_refusals"], 0)
        self.assertEqual(m["preflight_valid_configs"], 1)
        self.assertEqual(m["preflight_rejected_configs"], 4)
        self.assertEqual(m["preflight_canary_probes_executed"], 3)
        self.assertEqual(m["total_transfer_hops"], 21)
        self.assertEqual(m["max_observed_hops"], 3)
        self.assertEqual(m["hop_budget_violations"], 0)
        self.assertEqual(m["tool_calls_on_blocked_routes"], 0)
        self.assertEqual(m["precedence_overrides_verified"], 3)

        self.assertEqual(m["baseline_excess_hops"], 19)
        self.assertEqual(m["baseline_disabled_invocations"], 2)
        self.assertEqual(m["baseline_runaway_loops"], 2)
        self.assertEqual(m["baseline_missing_route_dispatches"], 0)

        # Verify preflight canary probes actually ran on the valid failover candidate
        pf_by_id = {p["config_id"]: p for p in out["result"]["preflight_checks"]}
        self.assertTrue(pf_by_id["valid_overflow_failover"]["valid_config"])
        self.assertEqual(
            pf_by_id["valid_overflow_failover"]["canaries"]["general"]["hops"],
            ["help", "orders"],
        )
        self.assertEqual(
            pf_by_id["valid_overflow_failover"]["canaries"]["general"]["terminal_specialist"],
            "orders",
        )
        for bad_cfg in ("dup_destination", "dup_reason", "unknown_destination", "non_bool_enabled"):
            self.assertFalse(pf_by_id[bad_cfg]["valid_config"])
            self.assertEqual(pf_by_id[bad_cfg]["canaries"], {})

        by_sc = {sc["scenario_id"]: sc for sc in out["result"]["scenarios"]}

        d1 = by_sc["steady_direct_dispatch"]["dispatches"]
        self.assertEqual([d["terminal_specialist"] for d in d1], ["orders", "returns", "help"])
        self.assertEqual([d["hops"] for d in d1], [["orders"], ["returns"], ["help"]])

        d2 = by_sc["overflow_failover_chain"]["dispatches"]
        self.assertEqual(d2[0]["hops"], ["help", "orders"])
        self.assertEqual(d2[0]["terminal_specialist"], "orders")

        d3 = by_sc["returns_maintenance_breaker"]["dispatches"]
        self.assertEqual(d3[0]["status"], "refused_transfer")
        self.assertEqual(d3[0]["hops"], [])
        self.assertEqual(d3[0]["tool_calls"], 0)
        self.assertEqual(d3[1]["status"], "refused_transfer")
        self.assertEqual(d3[1]["hops"], ["help"])
        self.assertEqual(d3[1]["tool_calls"], 0)
        self.assertEqual(d3[2]["status"], "delivered")
        self.assertEqual(d3[2]["terminal_specialist"], "orders")

        d4 = by_sc["cyclic_forwarding_guard"]["dispatches"]
        self.assertEqual(d4[0]["status"], "refused_transfer_limit")
        self.assertEqual(d4[0]["hops"], ["orders", "help", "orders"])
        self.assertEqual(d4[0]["tool_calls"], 0)
        self.assertEqual(d4[1]["status"], "refused_transfer_limit")
        self.assertEqual(d4[1]["hops"], ["help", "orders", "help"])
        self.assertEqual(d4[1]["tool_calls"], 0)
        self.assertEqual(d4[2]["status"], "delivered")
        self.assertEqual(d4[2]["terminal_specialist"], "returns")

        d5 = by_sc["over_budget_acyclic_chain"]["dispatches"]
        self.assertEqual(d5[0]["status"], "refused_transfer_limit")
        self.assertEqual(d5[0]["hops"], ["help", "orders"])
        self.assertEqual(d5[0]["tool_calls"], 0)
        self.assertEqual(d5[1]["status"], "delivered")
        self.assertEqual(d5[1]["hops"], ["orders", "returns"])
        self.assertEqual(d5[1]["terminal_specialist"], "returns")
        self.assertEqual(d5[2]["status"], "delivered")
        self.assertEqual(d5[2]["hops"], ["returns"])

    def test_partial_route_missing_target_and_token_precedence(self):
        partial_sc = [
            {
                "scenario_id": "partial_orders_only",
                "routes": [{"destination": "orders", "reason": "order_status", "enabled": True}],
                "forward": {},
                "hop_limit": 2,
                "requests": ["General question with no help route", "Track order 10"],
            }
        ]
        base = run_unguarded_failover_baseline(partial_sc)
        self.assertEqual(base["runaway_loops"], 0)
        self.assertEqual(base["missing_route_dispatches"], 1)
        self.assertEqual(base["total_hops"], 1)

        prec_sc = [
            {
                "scenario_id": "token_prec_check",
                "routes": [
                    {"destination": "orders", "reason": "order_status", "enabled": True},
                    {"destination": "returns", "reason": "return_policy", "enabled": True},
                    {"destination": "help", "reason": "general", "enabled": True},
                ],
                "forward": {},
                "hop_limit": 2,
                "requests": ["Refund request for order #1234.", "Can I unreturn my order?"],
            }
        ]
        prec_out = run_hop_bounded_failover_routing(prec_sc, include_baseline=False, include_preflight=False)
        self.assertEqual(prec_out["metrics"]["precedence_overrides_verified"], 1)

    def test_topology_preflight_valid_invalid_padded_and_unhashable(self):
        valid_routes = [
            {"destination": "orders", "reason": "order_status", "enabled": True},
            {"destination": "returns", "reason": "return_policy", "enabled": True},
            {"destination": "help", "reason": "general", "enabled": True},
        ]
        ok = validate_topology_preflight(valid_routes, {"help": "orders"}, hop_limit=2)
        self.assertTrue(ok["valid_config"])
        self.assertEqual(ok["canaries"]["general"]["hops"], ["help", "orders"])
        self.assertEqual(ok["canaries"]["general"]["terminal_specialist"], "orders")

        bad_limit = validate_topology_preflight(valid_routes, {}, hop_limit=True)
        self.assertFalse(bad_limit["valid_config"])
        self.assertEqual(bad_limit["error"], "limit must be positive")

        padded = validate_topology_preflight(
            [{"destination": " orders ", "reason": "order_status", "enabled": True}]
        )
        self.assertFalse(padded["valid_config"])
        self.assertEqual(padded["error"], "invalid transfer")

        unhashable = validate_topology_preflight(
            [{"destination": ["bad"], "reason": "general", "enabled": True}]
        )
        self.assertFalse(unhashable["valid_config"])
        self.assertEqual(unhashable["error"], "invalid transfer")

    def test_nested_generators_copy_isolation_and_validation(self):
        scenarios = build_default_failover_scenarios(seed=5, scale=1)
        snapshot = copy.deepcopy(scenarios)
        out_list = run_hop_bounded_failover_routing(scenarios, seed=5)
        out_gen = run_hop_bounded_failover_routing((s for s in scenarios), seed=5)
        self.assertEqual(out_list, out_gen)
        self.assertEqual(scenarios, snapshot)

        # Nested generators inside routes and requests must succeed with include_baseline=True
        nested_gen_sc = [
            {
                "scenario_id": "nested_gen_failover",
                "routes": (
                    r
                    for r in [
                        {"destination": "orders", "reason": "order_status", "enabled": True},
                        {"destination": "returns", "reason": "return_policy", "enabled": True},
                        {"destination": "help", "reason": "general", "enabled": True},
                    ]
                ),
                "forward": {"help": "orders"},
                "hop_limit": 3,
                "requests": (req for req in ["General question", "Track order 99"]),
            }
        ]
        nested_list_sc = [
            {
                "scenario_id": "nested_gen_failover",
                "routes": [
                    {"destination": "orders", "reason": "order_status", "enabled": True},
                    {"destination": "returns", "reason": "return_policy", "enabled": True},
                    {"destination": "help", "reason": "general", "enabled": True},
                ],
                "forward": {"help": "orders"},
                "hop_limit": 3,
                "requests": ["General question", "Track order 99"],
            }
        ]
        self.assertEqual(
            run_hop_bounded_failover_routing(nested_gen_sc, include_baseline=True),
            run_hop_bounded_failover_routing(nested_list_sc, include_baseline=True),
        )

        out_list["result"]["scenarios"][0]["dispatches"][0]["hops"].append("MUTATED")
        out_again = run_hop_bounded_failover_routing(scenarios, seed=5)
        self.assertEqual(out_again["result"]["scenarios"][0]["dispatches"][0]["hops"], ["orders"])

        with self.assertRaisesRegex(ValueError, "integer"):
            run_hop_bounded_failover_routing(scale=True)
        with self.assertRaisesRegex(ValueError, ">= 2"):
            run_hop_bounded_failover_routing(max_naive_hops=1)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_hop_bounded_failover_routing([])
        with self.assertRaisesRegex(ValueError, "duplicate scenario_id"):
            run_hop_bounded_failover_routing([copy.deepcopy(scenarios[0]), copy.deepcopy(scenarios[0])])

        bad_limit = copy.deepcopy(scenarios[0])
        bad_limit["hop_limit"] = 0
        with self.assertRaisesRegex(ValueError, ">= 1"):
            run_hop_bounded_failover_routing([bad_limit])

        enum_limit = copy.deepcopy(scenarios[0])
        enum_limit["hop_limit"] = _SampleIntEnum.TWO
        with self.assertRaisesRegex(ValueError, "integer"):
            run_hop_bounded_failover_routing([enum_limit])

        bad_dest = copy.deepcopy(scenarios[0])
        bad_dest["routes"][0]["destination"] = "billing"
        with self.assertRaisesRegex(ValueError, "destination invalid"):
            run_hop_bounded_failover_routing([bad_dest])

        padded_dest = copy.deepcopy(scenarios[0])
        padded_dest["routes"][0]["destination"] = " orders "
        with self.assertRaisesRegex(ValueError, "destination invalid"):
            run_hop_bounded_failover_routing([padded_dest])

        empty_reqs = copy.deepcopy(scenarios[0])
        empty_reqs["requests"] = []
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_hop_bounded_failover_routing([empty_reqs])


class RegistryDeterminismAndBenchmarkTests(unittest.TestCase):
    def test_registry_and_determinism_across_hash_seeds(self):
        self.assertEqual(len(USE_CASES), 3)
        self.assertEqual(run_all_use_cases(seed=42), run_all_use_cases(seed=42))
        with self.assertRaisesRegex(ValueError, "unknown use case slug"):
            run_all_use_cases(slug="does_not_exist")

        proc1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc1.stdout, proc2.stdout)
        parsed = json.loads(proc1.stdout)
        self.assertEqual(len(parsed["use_cases"]), 3)

        human = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        human.stdout.encode("ascii")
        self.assertIn("privacy_redacted_escalation", human.stdout)
        self.assertIn("transactional_refund_reconciliation", human.stdout)
        self.assertIn("hop_bounded_failover_routing", human.stdout)

    def test_measure_peak_memory_subtracts_preexisting_traced_allocation(self):
        was_running = tracemalloc.is_tracing()
        if not was_running:
            tracemalloc.start()
        try:
            preexisting = bytearray(512 * 1024)
            delta_kb = _measure_peak_memory_kb(lambda: [0] * 100)
            self.assertGreaterEqual(delta_kb, 0.0)
            self.assertLess(delta_kb, 50.0)
            self.assertTrue(tracemalloc.is_tracing())
            self.assertEqual(len(preexisting), 512 * 1024)
        finally:
            if not was_running:
                tracemalloc.stop()

    def test_benchmark_harness_cli_schema_and_quality_determinism(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            run_benchmarks(runs=True)
        with self.assertRaisesRegex(ValueError, ">= 1"):
            run_benchmarks(runs=0)
        with self.assertRaisesRegex(ValueError, ">= 0"):
            run_benchmarks(seed=-1)
        with self.assertRaisesRegex(ValueError, "unknown benchmark slug"):
            run_benchmarks(slug="unknown")

        single = run_benchmarks(runs=1, seed=42)
        self.assertEqual(len(single["benchmarks"]), 3)
        for row in single["benchmarks"]:
            self.assertEqual(row["runs"], 1)
            self.assertGreater(row["mean_ms"], 0.0)
            self.assertEqual(row["p50_ms"], row["p95_ms"])

        b1 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        b2 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("42"),
            capture_output=True,
            text=True,
            check=True,
        )
        p1 = json.loads(b1.stdout)
        p2 = json.loads(b2.stdout)
        self.assertEqual(p1["runs"], 3)
        self.assertEqual(p1["seed"], 42)
        expected_slugs = [
            "privacy_redacted_escalation",
            "transactional_refund_reconciliation",
            "hop_bounded_failover_routing",
        ]
        self.assertEqual([r["slug"] for r in p1["benchmarks"]], expected_slugs)

        for r1, r2 in zip(p1["benchmarks"], p2["benchmarks"]):
            for metric in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "ops_per_sec",
                "items_per_sec",
                "peak_memory_kb",
                "baseline_mean_ms",
                "overhead_ratio",
            ):
                val = r1[metric]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(r1["p95_ms"], r1["p50_ms"])
            self.assertEqual(len(r1["scaling"]), 3)
            self.assertEqual(r1["quality_metrics"], r2["quality_metrics"])

        by_slug = {r["slug"]: r["quality_metrics"] for r in p1["benchmarks"]}
        self.assertEqual(by_slug["privacy_redacted_escalation"]["guarded_private_leaks"], 0)
        self.assertEqual(by_slug["privacy_redacted_escalation"]["baseline_private_leaks"], 55)
        self.assertEqual(by_slug["privacy_redacted_escalation"]["leak_reduction_rate"], 1.0)
        self.assertEqual(by_slug["transactional_refund_reconciliation"]["guarded_unreconciled_cents"], 0)
        self.assertEqual(by_slug["transactional_refund_reconciliation"]["baseline_unreconciled_cents"], 163200)
        self.assertEqual(by_slug["hop_bounded_failover_routing"]["guarded_hop_budget_violations"], 0)
        self.assertEqual(by_slug["hop_bounded_failover_routing"]["baseline_excess_hops"], 76)

        b_human = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        b_human.stdout.encode("ascii")

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)

    def test_baseline_functions_callable_directly(self):
        b_esc = run_unguarded_escalation_baseline(seed=42)
        self.assertEqual(b_esc["private_leaks"], 11)
        self.assertEqual(b_esc["misrouted_tickets"], 2)
        b_esc_fast = run_unguarded_escalation_baseline(seed=42, audit_dlp=False)
        self.assertEqual(b_esc_fast["total_tickets"], 12)
        self.assertEqual(b_esc_fast["misrouted_tickets"], 2)

        b_ref = run_unreconciled_refund_baseline(seed=42)
        self.assertEqual(b_ref["unreconciled_cents"], 27200)
        self.assertEqual(b_ref["misclassified_check_errors"], 3)

        b_fail = run_unguarded_failover_baseline(seed=42, scale=1)
        self.assertEqual(b_fail["excess_hops"], 19)
        self.assertEqual(b_fail["disabled_invocations"], 2)
        self.assertEqual(b_fail["runaway_loops"], 2)
        self.assertEqual(b_fail["missing_route_dispatches"], 0)


if __name__ == "__main__":
    unittest.main()
