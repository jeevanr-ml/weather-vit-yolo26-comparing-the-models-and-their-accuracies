"""The promotion gate: decides whether a retrained (candidate) model may replace the current one.

Pure functions, no files or network, so every rule is unit-tested (tests/test_gate.py).
The two models are compared on the SAME fixed test images, so differences are real, not a different test set.
"""
import math

RULES = {
    "min_test_images": 500,          # too small a test set cannot support a decision
    "max_accuracy_drop": 0.005,      # candidate may not be more than 0.5 points worse overall
    "max_class_recall_drop": 0.03,   # ...nor lose more than 3 points on any class (with enough images)
    "min_class_images": 30,
    "mcnemar_alpha": 0.05,           # ...nor be significantly worse in a paired comparison
    "min_test_gain": 0.005,          # benefit: at least +0.5 points on the fixed test set, OR
    "min_holdout_images": 20,        #          real-world feedback photos held out from training:
    "min_holdout_gain": 0.10,        #          at least +10 points on at least 20 of them
}


def mcnemar_p(b, c):
    """Exact two-sided McNemar test. b = images only the candidate got right, c = only the current model got right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def accuracy(truth, pred):
    return sum(t == p for t, p in zip(truth, pred)) / len(truth) if truth else 0.0


def class_recalls(truth, pred, classes):
    out = {}
    for i, name in enumerate(classes):
        idx = [j for j, t in enumerate(truth) if t == i]
        out[name] = (sum(pred[j] == i for j in idx) / len(idx) if idx else None, len(idx))
    return out


def compare(truth, current_pred, candidate_pred, classes, holdout=None):
    """holdout: optional (truth, current_pred, candidate_pred) on shared feedback photos not used for training."""
    b = sum(c == t and u != t for t, u, c in zip(truth, current_pred, candidate_pred))
    c_only = sum(u == t and c != t for t, u, c in zip(truth, current_pred, candidate_pred))
    result = {
        "test_images": len(truth),
        "current_accuracy": accuracy(truth, current_pred),
        "candidate_accuracy": accuracy(truth, candidate_pred),
        "only_candidate_right": b,
        "only_current_right": c_only,
        "mcnemar_p": mcnemar_p(b, c_only),
        "recall_current": class_recalls(truth, current_pred, classes),
        "recall_candidate": class_recalls(truth, candidate_pred, classes),
        "holdout": None,
    }
    if holdout and holdout[0]:
        h_truth, h_cur, h_cand = holdout
        result["holdout"] = {"images": len(h_truth), "current_accuracy": accuracy(h_truth, h_cur),
                             "candidate_accuracy": accuracy(h_truth, h_cand)}
    return result


def decide(cmp, samples_ok=True, rules=RULES):
    """Returns (passed, reasons). Every failed rule is listed, not just the first."""
    fails, notes = [], []
    gain = cmp["candidate_accuracy"] - cmp["current_accuracy"]

    if cmp["test_images"] < rules["min_test_images"]:
        fails.append(f"test set too small ({cmp['test_images']} < {rules['min_test_images']})")
    if gain < -rules["max_accuracy_drop"]:
        fails.append(f"overall accuracy dropped {-gain * 100:.1f} points ({cmp['current_accuracy']:.1%} -> {cmp['candidate_accuracy']:.1%})")
    for name, (cur, n) in cmp["recall_current"].items():
        cand = cmp["recall_candidate"][name][0]
        if n >= rules["min_class_images"] and cur is not None and cand is not None and cur - cand > rules["max_class_recall_drop"]:
            fails.append(f"class '{name}' recall dropped {(cur - cand) * 100:.1f} points ({cur:.1%} -> {cand:.1%}, {n} images)")
    if cmp["only_current_right"] > cmp["only_candidate_right"] and cmp["mcnemar_p"] < rules["mcnemar_alpha"]:
        fails.append(f"significantly worse in a paired test (p={cmp['mcnemar_p']:.3f})")
    if not samples_ok:
        fails.append("the sample-photo checks failed")

    h = cmp["holdout"]
    holdout_gain = (h["candidate_accuracy"] - h["current_accuracy"]) if h and h["images"] >= rules["min_holdout_images"] else None
    benefit = gain >= rules["min_test_gain"] or (holdout_gain is not None and holdout_gain >= rules["min_holdout_gain"])
    if not benefit:
        fails.append(f"no clear benefit: test accuracy changed {gain * 100:+.1f} points (need +{rules['min_test_gain'] * 100:.1f})"
                     + ("" if holdout_gain is None else f", feedback photos {holdout_gain * 100:+.1f} points"))
    elif not fails:
        notes.append(f"test accuracy {gain * 100:+.1f} points" + ("" if holdout_gain is None else f", feedback photos {holdout_gain * 100:+.1f} points"))
    return (not fails), (fails or notes)
