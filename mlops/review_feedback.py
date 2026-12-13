"""Human review of photos that users shared. Only photos you ACCEPT can ever be used for training.

    python mlops/review_feedback.py
For each pending photo it opens the image and shows what the model said and what the user said. Then:
    a = accept with the suggested label     c = accept but type a different label
    r = reject (bad photo / wrong label)    s = skip for now        q = quit
Accepted photos are saved to data/feedback_accepted/<label>/ and listed in data/feedback_manifest.csv.
"""
import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from supa import Supabase  # noqa: E402

ROOT = Path(__file__).parent.parent
CLASSES = json.loads((ROOT / "edge" / "labels.json").read_text())
OUT = ROOT / "data" / "feedback_accepted"
MANIFEST = ROOT / "data" / "feedback_manifest.csv"


def suggested_label(row):
    return row["predicted"] if row["verdict"] == "correct" else row["user_label"]


def main():
    db = Supabase()
    rows = db.select("feedback", select="*", review_status="eq.pending", photo_path="not.is.null", order="created_at.asc")
    print(f"{len(rows)} photos waiting for review")
    for i, row in enumerate(rows, 1):
        data = db.download_photo(row["photo_path"])
        tmp = Path(tempfile.gettempdir()) / f"review_{row['id']}.jpg"
        tmp.write_bytes(data)
        if hasattr(os, "startfile"):
            os.startfile(tmp)
        label = suggested_label(row)
        print(f"\n[{i}/{len(rows)}] model said: {row['predicted']} ({row['confidence']:.0%}); user said it is "
              f"{'correct' if row['verdict'] == 'correct' else 'wrong, really: ' + str(row['user_label'])}")
        while True:
            choice = input(f"  accept as '{label}'? [a]ccept / [c]hange label / [r]eject / [s]kip / [q]uit: ").strip().lower()
            if choice in {"a", "c", "r", "s", "q"}:
                break
        if choice == "q":
            break
        if choice == "s":
            continue
        if choice == "r":
            db.update("feedback", row["id"], {"review_status": "rejected"})
            continue
        if choice == "c":
            label = input(f"  label ({', '.join(CLASSES)}): ").strip()
            if label not in CLASSES:
                print("  not a valid class, skipped")
                continue
        dest = OUT / label / f"{row['id']}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        new = not MANIFEST.exists()
        with open(MANIFEST, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["id", "path", "class", "md5", "size", "created_at", "model_version"])
            w.writerow([row["id"], dest.relative_to(ROOT).as_posix(), label, hashlib.md5(data).hexdigest(), len(data),
                        row["created_at"], row["model_version"]])
        db.update("feedback", row["id"], {"review_status": "accepted", "final_label": label})
        print(f"  saved to {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
