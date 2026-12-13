"""Monitoring report from the data the website collected.

    python mlops/monitor.py              last 30 days
    python mlops/monitor.py --days 7
    python mlops/monitor.py --demo       made-up data, to see what the report looks like
Exit code 1 when an alert fires, so a scheduled job can react to it.
"""
import argparse
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from monitor_core import format_report, summarize  # noqa: E402

CLASSES = json.loads((Path(__file__).parent.parent / "edge" / "labels.json").read_text())


def demo_rows(degraded):
    rng = random.Random(1)
    preds = [{"predicted": rng.choice(CLASSES), "confidence": rng.uniform(0.3, 1.0) if degraded else min(1.0, rng.gauss(0.95, 0.08))}
             for _ in range(400)]
    fb = [{"predicted": rng.choice(CLASSES), "verdict": "correct" if rng.random() < (0.72 if degraded else 0.92) else "wrong"}
          for _ in range(120)]
    return preds, fb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--demo", choices=["healthy", "degraded"], nargs="?", const="healthy")
    args = parser.parse_args()
    baseline = json.loads((Path(__file__).parent / "baseline.json").read_text())

    if args.demo:
        print(f"[DEMO: made-up {args.demo} data, not real usage]\n")
        preds, fb = demo_rows(args.demo == "degraded")
    else:
        from supa import Supabase
        db = Supabase()
        since = (datetime.now(timezone.utc) - timedelta(days=args.days)).isoformat()
        preds = db.select("predictions", select="predicted,confidence,latency_ms", created_at=f"gte.{since}")
        fb = db.select("feedback", select="predicted,verdict", created_at=f"gte.{since}")
        print(f"Last {args.days} days, model {baseline['model_version']}\n")

    report = summarize(preds, fb, baseline)
    print(format_report(report, baseline))
    sys.exit(1 if report["alerts"] else 0)


if __name__ == "__main__":
    main()
