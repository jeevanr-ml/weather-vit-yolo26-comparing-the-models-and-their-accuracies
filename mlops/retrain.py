"""Retrain YOLO26 on the verified dataset plus human-reviewed feedback photos, and promote the new model
ONLY if it passes the gate in mlops/gate.py. Safe by default: without --promote nothing in the project changes.

    python mlops/retrain.py --data-dir data/images                 train, evaluate, write a report
    python mlops/retrain.py --data-dir data/images --promote       ...and, if the gate passes, switch the model
    python mlops/retrain.py --fetch                                download the images from Hugging Face first

Promotion creates a git BRANCH with the new model and a report. It never pushes and never touches main:
you review the branch and merge it, and only then does the website update (via the existing CI/CD).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "mlops"), str(ROOT / "edge"), str(ROOT / "data")]
from fetch_data import verify  # noqa: E402
from gate import RULES, compare, decide  # noqa: E402
from infer import preprocess, softmax  # noqa: E402

EDGE = ROOT / "edge"
WEB_MODEL = EDGE / "web" / "public" / "model"
CONFIG_JS = EDGE / "web" / "src" / "lib" / "config.js"
REGISTRY = ROOT / "mlops" / "registry.json"
SEED = 42


def run(cmd, check=False):
    """Run a command with all three streams explicitly set (an inherited stream can be invalid on Windows)."""
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=check)


def labels():
    return json.loads((EDGE / "labels.json").read_text())


def current_version():
    return re.search(r'\|\| "([^"]+)"', CONFIG_JS.read_text()).group(1)


def predict(onnx_path, files):
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    preds, confs = [], []
    for f in files:
        out = session.run(None, {name: preprocess(f)})[0][0]
        p = out if abs(out.sum() - 1) < 1e-3 else softmax(out)
        preds.append(int(p.argmax())); confs.append(float(p.max()))
    return preds, confs


def build_workdir(work, data_dir, manifest_rows):
    """Link manifest images into train/val/test folders; reviewed feedback photos join TRAIN only (70%), 30% held out."""
    root = Path(data_dir) / "images" if (Path(data_dir) / "images").exists() else Path(data_dir)
    for r in manifest_rows:
        dest = work / r["split"] / r["class"] / Path(r["path"]).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(root / r["path"], dest)
        except OSError:
            shutil.copy2(root / r["path"], dest)
    holdout, used = [], 0
    fb_manifest = ROOT / "data" / "feedback_manifest.csv"
    if fb_manifest.exists():
        for r in csv.DictReader(open(fb_manifest)):
            src = ROOT / r["path"]
            if not src.exists() or hashlib.md5(src.read_bytes()).hexdigest() != r["md5"]:
                print(f"  skipping feedback photo {r['id']}: missing or changed")
                continue
            if int(r["md5"], 16) % 10 < 7:
                dest = work / "train" / r["class"] / f"fb_{r['id']}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest); used += 1
            else:
                holdout.append((src, r["class"]))
    return used, holdout


def sample_check(onnx_path, classes):
    ok = True
    for f in sorted((ROOT / "tests" / "samples").glob("*.jpg")):
        pred, conf = predict(onnx_path, [f])
        if classes[pred[0]] != f.stem.rsplit("_", 1)[0] or conf[0] < 0.8:
            print(f"  sample check failed: {f.name} -> {classes[pred[0]]} ({conf[0]:.2f})")
            ok = False
    return ok


def write_report(path, info, cmp, passed, reasons):
    L = [f"# Retraining report {info['stamp']}", "",
         f"**Result: {'PASSED the gate' if passed else 'REJECTED, current model kept'}**", ""]
    L += [f"- {r}" for r in reasons] + [""]
    L += [f"- Candidate trained for {info['epochs']} epochs, learning rate {info['lr']}, batch {info['batch']}",
          f"- Data: {info['data_images']} verified images (manifest md5 `{info['manifest_md5'][:10]}`) + {info['feedback_used']} reviewed feedback photos in training",
          f"- Fixed test set: {cmp['test_images']} images, the same for both models", "",
          "| | Current | Candidate |", "|---|---|---|",
          f"| Test accuracy | {cmp['current_accuracy']:.1%} | {cmp['candidate_accuracy']:.1%} |"]
    if cmp["holdout"]:
        h = cmp["holdout"]
        L.append(f"| Held-out feedback photos ({h['images']}) | {h['current_accuracy']:.1%} | {h['candidate_accuracy']:.1%} |")
    L += ["", f"Paired comparison: only the candidate right on {cmp['only_candidate_right']} images, only the current model right on "
          f"{cmp['only_current_right']} (McNemar p = {cmp['mcnemar_p']:.3f}).", "", "| Class | Images | Current recall | Candidate recall |", "|---|---|---|---|"]
    for name, (cur, n) in cmp["recall_current"].items():
        cand = cmp["recall_candidate"][name][0]
        L.append(f"| {name} | {n} | {cur:.1%} | {cand:.1%} |" if cur is not None else f"| {name} | 0 | - | - |")
    L += ["", "Gate rules: " + json.dumps(RULES)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def promote(candidate_onnx, version, cmp, test_confs, info, report_path):
    old = current_version()
    backups = {p: p.read_bytes() for p in [EDGE / "weather_yolo26n.onnx", WEB_MODEL / "weather_yolo26n.onnx", CONFIG_JS, ROOT / "mlops" / "baseline.json"]}
    (EDGE / "archive").mkdir(exist_ok=True)
    shutil.copy2(EDGE / "weather_yolo26n.onnx", EDGE / "archive" / f"{old}.onnx")
    shutil.copy2(candidate_onnx, EDGE / "weather_yolo26n.onnx")
    shutil.copy2(candidate_onnx, WEB_MODEL / "weather_yolo26n.onnx")
    CONFIG_JS.write_text(re.sub(r'(\|\| ")[^"]+(")', rf"\g<1>{version}\g<2>", CONFIG_JS.read_text()))
    conf = np.array(test_confs)
    baseline = {"model_version": version, "test_images": cmp["test_images"], "accuracy": round(cmp["candidate_accuracy"], 4),
                "mean_confidence": round(float(conf.mean()), 4), "low_confidence_threshold": 0.6,
                "low_confidence_share": round(float((conf < 0.6).mean()), 4)}
    (ROOT / "mlops" / "baseline.json").write_text(json.dumps(baseline, indent=2))
    tests = run([sys.executable, "-m", "pytest", "tests", "-q"])
    if tests.returncode != 0:
        for p, data in backups.items():
            p.write_bytes(data)
        print("Project tests failed with the new model; everything restored.\n" + tests.stdout[-600:])
        return False
    registry = json.loads(REGISTRY.read_text())
    registry.append({"version": version, "date": info["stamp"], "test_accuracy": round(cmp["candidate_accuracy"], 4),
                     "previous": old, "feedback_photos_used": info["feedback_used"], "feedback_accepted_total": info.get("feedback_total", 0),
                     "manifest_md5": info["manifest_md5"]})
    REGISTRY.write_text(json.dumps(registry, indent=2))
    paths = ["edge/weather_yolo26n.onnx", f"edge/archive/{old}.onnx", "edge/web/public/model/weather_yolo26n.onnx",
             "edge/web/src/lib/config.js", "mlops/baseline.json", "mlops/registry.json", report_path.relative_to(ROOT).as_posix()]
    if run(["git", "diff", "--cached", "--quiet"]).returncode != 0:
        print("Something else is already staged in git; files are updated but I did not create the branch.")
        return True
    run(["git", "checkout", "-b", f"retrain/{version}"], check=True)
    run(["git", "add", *paths], check=True)
    message = (f"Promote {version}: test accuracy {cmp['current_accuracy']:.1%} -> {cmp['candidate_accuracy']:.1%}\n\n"
               f"Passed the retraining gate; see {report_path.relative_to(ROOT).as_posix()}.\n\n"
               "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>")
    run(["git", "commit", "-q", "-m", message], check=True)
    print(f"\nPromoted {version} on git branch retrain/{version} (not pushed). Review it, then merge into main to publish.")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/images")
    parser.add_argument("--fetch", action="store_true", help="download the images from the private Hugging Face repo first")
    parser.add_argument("--repo", default="jeevan-vision/weather-images")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of training images (for quick pipeline tests only)")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--feedback-from-supabase", action="store_true", help="first download the accepted photos from Supabase")
    args = parser.parse_args()

    manifest_path = ROOT / "data" / "manifest.csv"
    if args.fetch:
        subprocess.run([sys.executable, str(ROOT / "data" / "fetch_data.py"), "--repo", args.repo, "--out", args.data_dir], check=True)
    if not verify(args.data_dir, manifest_path):
        sys.exit("The training data does not match the manifest: stopping. Run with --fetch to download it again.")
    rows = list(csv.DictReader(open(manifest_path)))
    classes = labels()
    accepted_total = 0
    if args.feedback_from_supabase:
        from feedback_sync import sync
        from supa import Supabase
        accepted_total = sync(Supabase(), ROOT, classes)
        print(f"Accepted feedback photos available: {accepted_total}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = ROOT / "retrain_work" / stamp
    used, holdout = build_workdir(work, args.data_dir, rows)
    print(f"Workdir ready: {len(rows)} manifest images, {used} feedback photos in training, {len(holdout)} held out")

    from ultralytics import YOLO
    name = f"retrain_{stamp}"
    YOLO("yolo26n-cls.pt").train(data=str(work), epochs=args.epochs, batch=args.batch, imgsz=224, optimizer="AdamW", lr0=args.lr,
                                 fraction=args.fraction, cache="ram", workers=4, device="cpu", seed=SEED,
                                 project=str(ROOT / "runs"), name=name, exist_ok=True, plots=False, verbose=False)
    candidate = Path(YOLO(ROOT / "runs" / name / "weights" / "best.pt").export(format="onnx", imgsz=224, simplify=True, dynamic=False))
    if sorted(p.name for p in (work / "train").iterdir()) != classes:
        sys.exit("The candidate's classes differ from edge/labels.json: stopping.")

    files, truth = [], []
    for i, c in enumerate(classes):
        for f in sorted((work / "test" / c).glob("*")):
            files.append(f); truth.append(i)
    current_pred, _ = predict(EDGE / "weather_yolo26n.onnx", files)
    cand_pred, cand_conf = predict(candidate, files)
    hold = None
    if holdout:
        h_files = [f for f, _ in holdout]; h_truth = [classes.index(c) for _, c in holdout]
        hold = (h_truth, predict(EDGE / "weather_yolo26n.onnx", h_files)[0], predict(candidate, h_files)[0])
    cmp = compare(truth, current_pred, cand_pred, classes, hold)
    passed, reasons = decide(cmp, samples_ok=sample_check(candidate, classes))

    info = {"stamp": stamp, "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "data_images": len(rows), "feedback_used": used, "feedback_total": accepted_total or used + len(holdout),
            "manifest_md5": hashlib.md5(manifest_path.read_bytes()).hexdigest()}
    report = ROOT / "mlops" / "reports" / f"retrain_{stamp}.md"
    write_report(report, info, cmp, passed, reasons)
    print(f"\nCurrent test accuracy {cmp['current_accuracy']:.1%}   candidate {cmp['candidate_accuracy']:.1%}")
    print("GATE:", "PASSED" if passed else "REJECTED")
    for r in reasons:
        print("  -", r)
    print("Report:", report.relative_to(ROOT))

    if passed and args.promote:
        n = len(json.loads(REGISTRY.read_text())) + 1
        promote(candidate, f"yolo26n-cls-12class-v{n}", cmp, cand_conf, info, report)
    elif passed:
        print("The candidate passed. Re-run with --promote to switch the model (on a new git branch).")
    sys.exit(0 if passed else 3)   # 3 = candidate rejected by the gate (not an error)


if __name__ == "__main__":
    main()
