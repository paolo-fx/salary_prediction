"""Validate a report and return nonzero when the policy fails."""
import argparse
import json
from pathlib import Path

from salary_prediction.job.quality_gate import evaluate_gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/lab2_results.json"))
    parser.add_argument("--policy", type=Path, default=Path("confs/quality_gate.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/quality_gate.json"))
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        policy = json.loads(args.policy.read_text(encoding="utf-8"))
        result = evaluate_gate(report, policy)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result = {"passed": False, "error": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for item in result.get("checks", []):
        print(f'{"PASS" if item["passed"] else "FAIL"} {item["name"]}: {item["actual"]}')
    if "error" in result:
        print(result["error"])
    print("QUALITY GATE: " + ("PASS" if result["passed"] else "FAIL"))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
