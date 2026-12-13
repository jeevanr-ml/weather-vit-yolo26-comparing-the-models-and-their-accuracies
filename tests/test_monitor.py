"""Checks for the monitoring logic and for the database rules staying in step with the model's classes."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mlops"))
from monitor_core import MIN_FEEDBACK, summarize, wilson_interval  # noqa: E402

BASELINE = json.loads((ROOT / "mlops" / "baseline.json").read_text())
LABELS = json.loads((ROOT / "edge" / "labels.json").read_text())


def feedback(n, correct):
    return [{"predicted": "rain", "verdict": "correct" if i < correct else "wrong"} for i in range(n)]


def predictions(n, conf):
    return [{"predicted": "snow", "confidence": conf} for _ in range(n)]


def test_wilson_interval_basics():
    lo, hi = wilson_interval(90, 100)
    assert 0.80 < lo < 0.90 < hi < 0.96
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(10, 10)[1] == 1.0


def test_too_little_feedback_never_raises_an_accuracy_alert():
    report = summarize([], feedback(MIN_FEEDBACK - 1, 5), BASELINE)   # 10% correct but only 49 answers
    assert report["alerts"] == [] and "note" in report


def test_healthy_data_gives_no_alerts():
    report = summarize(predictions(200, 0.96), feedback(100, 92), BASELINE)
    assert report["alerts"] == []


def test_low_accuracy_raises_an_alert():
    report = summarize([], feedback(100, 70), BASELINE)
    assert any("Accuracy drop" in a for a in report["alerts"])


def test_confidence_drift_raises_an_alert():
    report = summarize(predictions(200, 0.4), [], BASELINE)
    assert any("Confidence drift" in a for a in report["alerts"])


def test_database_rules_list_exactly_the_models_classes():
    sql = (ROOT / "mlops" / "supabase_schema.sql").read_text()
    lists = re.findall(r"in \(((?:'[a-z_]+',?)+)\)", sql)
    class_lists = [set(re.findall(r"'([a-z_]+)'", x)) for x in lists if "dew" in x]
    assert class_lists and all(c == set(LABELS) for c in class_lists)
