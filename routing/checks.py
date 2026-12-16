"""Blocking checks. Check failures are distinct from policy refusals."""


class Refused(Exception):
    """A policy returned a negative decision."""


class CheckError(Exception):
    """A policy failed to return a valid decision."""


def check(stage, policy, value):
    try:
        verdict = policy(value)
    except Exception as exc:
        raise CheckError(stage) from exc
    if type(verdict) is not bool:
        raise CheckError(stage)
    if not verdict:
        raise Refused(stage)


def initial(text):
    return isinstance(text, str) and bool(text.strip()) and len(text) <= 500


def safe_view(items):
    return all(not m.private and m.role in ("user", "assistant") for m in items)


def valid_tool_input(request):
    return (request[0] in ("orders", "returns", "help")
            and request[1].priority in ("normal", "urgent"))


def publishable(text):
    return isinstance(text, str) and bool(text.strip()) and "[internal]" not in text


def run_tool(request, function, before, after, audit):
    check("tool_input", before, request)
    result = function(request)
    audit.append(("tool_completed", request[0]))
    check("tool_output", after, result)
    return result
