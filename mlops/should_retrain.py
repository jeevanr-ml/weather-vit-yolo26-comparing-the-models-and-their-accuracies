"""Is it worth retraining now? Used by the scheduled GitHub workflow.

Yes when enough NEW accepted photos have collected, or when the monitor raises an alert and there is at least
some new data to learn from. Without new photos, retraining would only reproduce the same model.
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from monitor_core import summarize  # noqa: E402

MIN_NEW_PHOTOS = 70            # 30% are held out, and the gate needs at least 20 held-out photos
MIN_NEW_PHOTOS_ON_ALERT = 20


def trigger(accepted_total, used_total, alerts, force=False):
    """Returns (run, reason)."""
    new = max(0, accepted_total - used_total)
    if force:
        return True, "started by hand with 'force'"
    if new >= MIN_NEW_PHOTOS:
        return True, f"{new} new accepted photos (threshold {MIN_NEW_PHOTOS})"
    if alerts and new >= MIN_NEW_PHOTOS_ON_ALERT:
        return True, f"monitoring alert and {new} new accepted photos"
    return False, (f"not needed: {new} new accepted photos (need {MIN_NEW_PHOTOS}, or {MIN_NEW_PHOTOS_ON_ALERT} with an alert); "
                   f"monitoring alerts: {len(alerts)}")


def main():
    from supa import Supabase
    db = Supabase()
    since = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    preds = db.select("predictions", select="predicted,confidence", created_at=f"gte.{since}")
    fb = db.select("feedback", select="predicted,verdict", created_at=f"gte.{since}")
    accepted = db.select("feedback", select="id", review_status="eq.accepted", photo_path="not.is.null")
    pending = db.select("feedback", select="id", review_status="eq.pending", photo_path="not.is.null")
    baseline = json.loads((HERE / "baseline.json").read_text())
    registry = json.loads((HERE / "registry.json").read_text())
    used = registry[-1].get("feedback_accepted_total", 0)
    alerts = summarize(preds, fb, baseline)["alerts"]
    run, reason = trigger(len(accepted), used, alerts, force=os.environ.get("FORCE") == "true")
    print(f"Retrain: {'YES' if run else 'NO'} - {reason}")
    if pending:
        print(f"{len(pending)} shared photos are waiting for your review (python mlops/review_feedback.py).")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run={'true' if run else 'false'}\n")


if __name__ == "__main__":
    main()
