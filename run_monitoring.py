"""Generate an offline HTML + JSON batch drift report."""
import argparse
import html
import json
from pathlib import Path

import pandas as pd

from salary_prediction.job.monitoring import compare_batches


def render_dashboard(report):
    rows = []
    for item in report["features"]:
        distance = "n/a" if item["distance"] is None else f'{item["distance"]:.3f}'
        rows.append(
            f'<tr><td>{html.escape(item["feature"])}</td>'
            f'<td>{html.escape(item["metric"])}</td><td>{distance}</td>'
            f'<td>{item["current_missing_rate"]:.1%}</td>'
            f'<td class="{"warn" if item["alert"] else "ok"}">'
            f'{"ALERT" if item["alert"] else "OK"}</td></tr>'
        )
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Salary Prediction | Batch monitoring</title>
<style>
*{box-sizing:border-box}body{font:16px system-ui;background:#f4f6fa;color:#17233c;margin:0}
main{max-width:980px;margin:auto;padding:36px 20px}h1{font-size:32px;margin:6px 0}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
article{background:white;border:1px solid #dfe4ec;border-radius:12px;padding:18px}
small{color:#53627b}strong{display:block;font-size:25px;margin-top:8px}
table{width:100%;border-collapse:collapse;background:white;margin-top:20px}
th,td{text-align:left;padding:12px;border-bottom:1px solid #e1e6ef}
th{background:#e8eef6}.warn{color:#a12727;font-weight:700}.ok{color:#176644}
</style><main><small>MLOPS / OBSERVABILITY</small><h1>Batch drift monitoring</h1>
""" + f"""
<p>Mode: {html.escape(report["mode"])}. Descriptive distances; not calibrated statistical alarms.</p>
<div class="summary">
<article><small>Status</small><strong>{html.escape(report["status"])}</strong></article>
<article><small>Reference rows</small><strong>{report["reference_rows"]}</strong></article>
<article><small>Current rows</small><strong>{report["current_rows"]}</strong></article>
<article><small>Feature alerts</small><strong>{report["alert_count"]}</strong></article>
</div>
<p>Drift threshold: {report["drift_threshold"]:.2f} | Missing/invalid threshold:
{report["missing_threshold"]:.0%} | Minimum sample: {report["min_rows"]}</p>
<table><thead><tr><th>Feature</th><th>Metric</th><th>Distance</th>
<th>Missing / invalid</th><th>Signal</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>KS: maximum empirical CDF distance. TVD: total variation distance.
A drift alert prompts investigation, not automatic retraining or promotion.
This dashboard reports a batch snapshot, not live model performance.</p></main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.parquet"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--current", type=Path, help="A parquet batch with all model features")
    source.add_argument("--demo", action="store_true", help="Simulate drift using training data only")
    parser.add_argument("--output", type=Path, default=Path("outputs/monitoring"))
    args = parser.parse_args()
    reference = pd.read_parquet(args.reference)
    if args.demo:
        if len(reference) < 200:
            raise ValueError("Demo requires at least 200 reference rows")
        current = reference.sample(n=min(1000, len(reference)//2), random_state=42).copy()
        reference = reference.drop(index=current.index)
        current["age"] += 15
        current["hours_per_week"] += 15
        mode = "Synthetic drift demo (not real production traffic)"
    else:
        current = pd.read_parquet(args.current)
        mode = "Supplied batch"
    report = compare_batches(reference, current)
    report["mode"] = mode
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "dashboard.html").write_text(render_dashboard(report), encoding="utf-8")
    print(f'{report["status"]}: {report["alert_count"]} alerts; {args.output / "dashboard.html"}')


if __name__ == "__main__":
    main()
