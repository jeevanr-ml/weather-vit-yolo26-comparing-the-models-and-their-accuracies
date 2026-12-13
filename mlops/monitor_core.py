"""Turn raw usage/feedback rows into a monitoring report with plain-language alerts. No network, easy to test."""
import math
from collections import Counter

MIN_FEEDBACK = 50           # fewer answers than this: too few to judge accuracy
MIN_PREDICTIONS = 100       # fewer logged predictions than this: too few to judge confidence drift
ACCURACY_ALERT_BELOW = 0.90  # alert when even the optimistic end of the 95% interval is below this


def wilson_interval(successes, n, z=1.96):
    """95% confidence interval for a proportion; sensible even for small n."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(predictions, feedback, baseline):
    """predictions: [{predicted, confidence, latency_ms}], feedback: [{verdict, predicted, ...}]."""
    report = {"predictions": len(predictions), "feedback": len(feedback), "alerts": []}

    if predictions:
        conf = [p["confidence"] for p in predictions]
        low = sum(c < baseline["low_confidence_threshold"] for c in conf) / len(conf)
        report["mean_confidence"] = sum(conf) / len(conf)
        report["low_confidence_share"] = low
        report["class_mix"] = {k: v / len(predictions) for k, v in Counter(p["predicted"] for p in predictions).most_common()}
        base_low = baseline["low_confidence_share"]
        if len(predictions) >= MIN_PREDICTIONS and low > max(2 * base_low, base_low + 0.10):
            report["alerts"].append(
                f"Confidence drift: {low:.0%} of predictions are low-confidence (test-set baseline {base_low:.0%}). "
                "Inputs may look different from the training data.")

    if feedback:
        right = sum(f["verdict"] == "correct" for f in feedback)
        lo, hi = wilson_interval(right, len(feedback))
        report["feedback_accuracy"] = right / len(feedback)
        report["feedback_accuracy_ci"] = (lo, hi)
        wrong = Counter(f["predicted"] for f in feedback if f["verdict"] == "wrong")
        seen = Counter(f["predicted"] for f in feedback)
        report["worst_classes"] = [(c, wrong[c], seen[c]) for c, _ in wrong.most_common(3)]
        if len(feedback) >= MIN_FEEDBACK and hi < ACCURACY_ALERT_BELOW:
            report["alerts"].append(
                f"Accuracy drop: users confirmed {right} of {len(feedback)} predictions ({right / len(feedback):.0%}, "
                f"95% range {lo:.0%} to {hi:.0%}); the test-set accuracy was {baseline['accuracy']:.1%}. Retrain candidate.")
        elif len(feedback) < MIN_FEEDBACK:
            report["note"] = f"Only {len(feedback)} answers so far: need {MIN_FEEDBACK} before judging accuracy."
    return report


def format_report(report, baseline):
    lines = [f"Predictions logged: {report['predictions']}    Feedback answers: {report['feedback']}", ""]
    if "mean_confidence" in report:
        lines.append(f"Mean confidence {report['mean_confidence']:.2f} (baseline {baseline['mean_confidence']:.2f}); "
                     f"low-confidence share {report['low_confidence_share']:.0%} (baseline {baseline['low_confidence_share']:.0%})")
        lines.append("Class mix: " + ", ".join(f"{k} {v:.0%}" for k, v in list(report["class_mix"].items())[:6]))
    if "feedback_accuracy" in report:
        lo, hi = report["feedback_accuracy_ci"]
        lines.append(f"Accuracy from feedback: {report['feedback_accuracy']:.1%} (95% range {lo:.0%} to {hi:.0%}); "
                     f"test-set accuracy {baseline['accuracy']:.1%}")
        if report["worst_classes"]:
            lines.append("Most often marked wrong: " + ", ".join(f"{c} ({w} of {n})" for c, w, n in report["worst_classes"]))
        lines.append("Note: people click 'wrong' more readily than 'correct', so this tends to under-estimate accuracy.")
    if "note" in report:
        lines.append(report["note"])
    lines.append("")
    lines += [f"ALERT: {a}" for a in report["alerts"]] or ["No alerts."]
    return "\n".join(lines)
