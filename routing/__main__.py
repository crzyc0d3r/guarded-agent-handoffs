import argparse
import json
from .models import History, Message
from .runner import Runner
from .checks import Refused, CheckError


def main():
    parser = argparse.ArgumentParser(description="Route a synthetic support case")
    parser.add_argument("request", nargs="?", default="Track my order")
    parser.add_argument("--block-final", action="store_true", help="demonstrate final refusal")
    args = parser.parse_args()
    runner = Runner(final=lambda _: False) if args.block_final else Runner()
    history = History(prior=(Message("user", "Hello"), Message("user", "Hello")),
                      intermediate=(Message("tool", "local lookup result"),),
                      current=(Message("assistant", "private note", private=True),))
    try:
        result = runner.run(args.request, history)
        report = {"reply": result.response, "recipient": [m.text for m in result.visible]}
    except (Refused, CheckError) as exc:
        report = {"status": type(exc).__name__, "stage": str(exc)}
    report["events"] = [entry[0] for entry in runner.audit]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
