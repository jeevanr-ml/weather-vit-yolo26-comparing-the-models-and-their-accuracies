"""The promotion gate must reject bad candidates and accept good ones. Also: data verification must catch tampering."""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "mlops"), str(ROOT / "data")]
from fetch_data import verify  # noqa: E402
from gate import compare, decide, mcnemar_p  # noqa: E402

CLASSES = ["a", "b"]


def make(n_a=300, n_b=300):
    return [0] * n_a + [1] * n_b


def flip(pred, indexes):
    pred = list(pred)
    for i in indexes:
        pred[i] = 1 - pred[i]
    return pred


def test_mcnemar_basics():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(10, 10) == 1.0
    assert mcnemar_p(0, 12) < 0.01
    assert abs(mcnemar_p(3, 9) - mcnemar_p(9, 3)) < 1e-12


def test_identical_model_is_rejected_for_no_benefit():
    truth = make(); cur = flip(truth, range(0, 60, 2))
    passed, reasons = decide(compare(truth, cur, list(cur), CLASSES))
    assert not passed and any("no clear benefit" in r for r in reasons)


def test_clearly_better_model_passes():
    truth = make(); cur = flip(truth, range(0, 120, 2))            # 60 errors
    cand = flip(truth, range(0, 60, 2))                            # 30 errors, a subset of the old ones
    passed, reasons = decide(compare(truth, cur, cand, CLASSES))
    assert passed, reasons


def test_better_overall_but_one_class_collapses_is_rejected():
    truth = make()
    cur = flip(truth, range(0, 20))                                 # 20 errors, all in class a
    cand = flip(truth, list(range(0, 8)) + list(range(300, 330)))   # fewer errors in a, but 30 new errors in class b
    passed, reasons = decide(compare(truth, cur, cand, CLASSES))
    assert not passed and any("class 'b'" in r for r in reasons)


def test_worse_model_is_rejected():
    truth = make(); cur = flip(truth, range(0, 20)); cand = flip(truth, range(0, 80))
    passed, reasons = decide(compare(truth, cur, cand, CLASSES))
    assert not passed and any("dropped" in r for r in reasons)


def test_tiny_test_set_is_rejected():
    truth = make(50, 50); cur = flip(truth, range(10)); cand = list(truth)
    passed, reasons = decide(compare(truth, cur, cand, CLASSES))
    assert not passed and any("too small" in r for r in reasons)


def test_failed_sample_photos_block_promotion():
    truth = make(); cur = flip(truth, range(0, 120, 2)); cand = flip(truth, range(0, 60, 2))
    passed, reasons = decide(compare(truth, cur, cand, CLASSES), samples_ok=False)
    assert not passed and any("sample-photo" in r for r in reasons)


def test_real_world_feedback_can_justify_promotion():
    truth = make(); cur = flip(truth, range(0, 40, 2)); cand = list(cur)       # same on the fixed test set
    h_truth = [0] * 30; h_cur = [1] * 20 + [0] * 10; h_cand = [0] * 28 + [1] * 2   # fixes most feedback photos
    passed, reasons = decide(compare(truth, cur, cand, CLASSES, holdout=(h_truth, h_cur, h_cand)))
    assert passed, reasons


def test_verify_detects_missing_and_changed_files(tmp_path):
    (tmp_path / "images" / "x").mkdir(parents=True)
    good = tmp_path / "images" / "x" / "1.jpg"; good.write_bytes(b"one")
    other = tmp_path / "images" / "x" / "2.jpg"; other.write_bytes(b"two")
    manifest = tmp_path / "m.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "class", "split", "md5", "size"])
        for p, content in [("x/1.jpg", b"one"), ("x/2.jpg", b"two"), ("x/3.jpg", b"three")]:
            w.writerow([p, "x", "train", hashlib.md5(content).hexdigest(), len(content)])
    assert not verify(tmp_path, manifest)            # 3.jpg is missing
    (tmp_path / "images" / "x" / "3.jpg").write_bytes(b"three")
    assert verify(tmp_path, manifest)                # all present and identical
    other.write_bytes(b"TWO")
    assert not verify(tmp_path, manifest)            # 2.jpg was changed
