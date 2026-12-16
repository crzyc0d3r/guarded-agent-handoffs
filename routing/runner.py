"""A trusted routing graph controls destinations. Metadata cannot redirect it."""
import re
from . import checks
from .models import History, Message, Metadata, Result, Transfer

ROUTES = (Transfer("orders", "order_status"), Transfer("returns", "return_policy"),
          Transfer("help", "general"))
ANSWERS = {"orders": "The demonstration order is in transit.",
           "returns": "The demonstration store accepts returns within 30 days.",
           "help": "Please choose order tracking or returns."}


def classify(text):
    words = set(re.findall(r"[a-z]+", text.casefold()))
    if any(token in words for token in ("return", "returns", "refund")):
        return "return_policy"
    if any(token in words for token in ("order", "track", "tracking")):
        return "order_status"
    return "general"


def lookup(request):
    specialist, _ = request
    return ANSWERS[specialist]


class Runner:
    """Create one runner per support case. Its local audit survives a refusal."""

    def __init__(self, routes=ROUTES, *, forward=None, limit=4, tool=lookup,
                 initial=checks.initial, destination=checks.safe_view,
                 before=checks.valid_tool_input, after=checks.publishable,
                 final=checks.publishable):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be positive")
        self.routes = {}
        self.by_reason = {}
        for route in routes:
            if route.destination in self.routes or route.reason in self.by_reason:
                raise ValueError("ambiguous transfer")
            if route.destination not in ANSWERS or type(route.enabled) is not bool:
                raise ValueError("invalid transfer")
            self.routes[route.destination] = route
            self.by_reason[route.reason] = route.destination
        self.forward = dict(forward or {})
        self.limit, self.tool = limit, tool
        self.initial, self.destination = initial, destination
        self.before, self.after, self.final = before, after, final
        self.audit = []

    def run(self, text, history=History(), metadata=None):
        checks.check("input", self.initial, text)
        reason = classify(text)
        if metadata is None:
            metadata = {"reason": reason, "priority": "normal"}
        meta = Metadata.parse(metadata)
        if meta.reason != reason:
            raise ValueError("reason disagrees with triage")
        target = self.by_reason.get(reason)
        full = History(history.prior, history.intermediate,
                       history.current + (Message("user", text),))
        self.audit.append(("local_history", full.all_items()))
        view = full.recipient_view()
        for _ in range(self.limit):
            route = self.routes.get(target)
            if route is None or not route.enabled:
                raise checks.Refused("transfer")
            if self.destination is not None:
                checks.check("destination", self.destination, view)
            self.audit.append(("transfer", target))
            if target in self.forward:
                target = self.forward[target]
                continue
            result = checks.run_tool((target, meta), self.tool, self.before, self.after, self.audit)
            response = f"{target.capitalize()} support | {result}"
            checks.check("final", self.final, response)
            self.audit.append(("delivered", target))
            return Result(target, response, meta, view)
        raise checks.Refused("transfer_limit")
