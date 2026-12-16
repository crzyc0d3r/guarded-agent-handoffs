import unittest
from unittest.mock import Mock
from routing.checks import CheckError, Refused
from routing.models import History, Message, Transfer
from routing.runner import Runner


class RoutingTests(unittest.TestCase):
    def test_tokenization_and_precedence(self):
        self.assertEqual(Runner().run("Where is my ORDER?").specialist, "orders")
        self.assertEqual(Runner().run("Return this order.").specialist, "returns")
        self.assertEqual(Runner().run("reorder").specialist, "help")

    def test_destination_check_sees_only_forwarded_messages(self):
        allowed = Mock(return_value=True)
        h = History(current=(Message("tool", "internal"),))
        result = Runner(destination=allowed).run("Order", h)
        allowed.assert_called_once_with(result.visible)
        self.assertEqual(result.visible, (Message("user", "Order"),))

    def test_split_history_keeps_occurrences(self):
        greeting = Message("user", "hello")
        hidden = Message("assistant", "private", private=True)
        tool = Message("tool", "unfiltered tool content")
        h = History((hidden, greeting), (tool, greeting), (hidden, tool))
        r = Runner()
        out = r.run("order", h)
        self.assertEqual(out.visible, (greeting, greeting, Message("user", "order")))
        self.assertEqual(r.audit[0][1], h.all_items() + (Message("user", "order"),))

    def test_route_and_priority(self):
        result = Runner(destination=None).run("return", metadata={
            "reason": "return_policy", "priority": "urgent"})
        self.assertEqual(result.specialist, "returns")
        self.assertEqual(result.metadata.priority, "urgent")
        self.assertIn("30 days", result.response)

    def test_invalid_or_misdirected_transfer(self):
        tool = Mock()
        for data in [{}, {"reason": "order_status", "priority": "normal", "target": "returns"},
                     {"reason": "return_policy", "priority": "urgent"},
                     {"reason": "order_status", "priority": 5}]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                Runner(tool=tool).run("track", metadata=data)
        tool.assert_not_called()

    def test_disabled_or_missing_destination(self):
        tool = Mock()
        for routes in [(), (Transfer("orders", "order_status", False),)]:
            with self.assertRaisesRegex(Refused, "transfer"):
                Runner(routes, tool=tool).run("order")
        tool.assert_not_called()

    def test_ambiguous_routes(self):
        with self.assertRaises(ValueError):
            Runner((Transfer("orders", "order_status"), Transfer("orders", "general")))

    def test_blocking_checks(self):
        tool = Mock()
        for key, stage in [("initial", "input"), ("destination", "destination"),
                           ("before", "tool_input")]:
            with self.subTest(stage=stage), self.assertRaisesRegex(Refused, stage):
                Runner(tool=tool, **{key: lambda _: False}).run("order")
        tool.assert_not_called()

    def test_check_failure_is_distinct(self):
        tool = Mock()
        for bad in [Mock(side_effect=TimeoutError), lambda _: None]:
            with self.assertRaisesRegex(CheckError, "input"):
                Runner(initial=bad, tool=tool).run("track")
        tool.assert_not_called()

    def test_output_checks_preserve_effect(self):
        for key, stage in [("final", "final"), ("after", "tool_output")]:
            tool = Mock(return_value="received")
            runner = Runner(tool=tool, **{key: lambda _: False})
            with self.subTest(stage=stage), self.assertRaisesRegex(Refused, stage):
                runner.run("order")
            tool.assert_called_once()
            self.assertEqual(runner.audit[-1], ("tool_completed", "orders"))

    def test_transfer_cycle(self):
        tool = Mock()
        runner = Runner(forward={"help": "orders", "orders": "help"}, tool=tool, limit=3)
        with self.assertRaisesRegex(Refused, "transfer_limit"):
            runner.run("question")
        self.assertEqual(sum(k == "transfer" for k, _ in runner.audit), 3)
        tool.assert_not_called()
