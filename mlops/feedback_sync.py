"""Download the photos a person ACCEPTED in review_feedback.py, so any machine (such as a GitHub runner) can train on them.

Photos go to data/feedback_accepted/ (excluded from git) and are listed in data/feedback_manifest.csv.
"""
import csv
import hashlib
from pathlib import Path

FIELDS = ["id", "path", "class", "md5", "size", "created_at", "model_version"]


def sync(db, root, classes):
    """db: a supa.Supabase (or anything with select/download_photo). Returns the number of accepted photos available."""
    root = Path(root)
    manifest = root / "data" / "feedback_manifest.csv"
    known = {r["id"]: r for r in csv.DictReader(open(manifest))} if manifest.exists() else {}
    rows = db.select("feedback", select="*", review_status="eq.accepted", photo_path="not.is.null", order="id.asc")
    for row in rows:
        key, label = str(row["id"]), row.get("final_label")
        if label not in classes:
            continue
        dest = root / "data" / "feedback_accepted" / label / f"{key}.jpg"
        if key in known and known[key]["class"] == label and dest.exists():
            continue
        data = db.download_photo(row["photo_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        known[key] = {"id": key, "path": dest.relative_to(root).as_posix(), "class": label, "md5": hashlib.md5(data).hexdigest(),
                      "size": len(data), "created_at": row["created_at"], "model_version": row["model_version"]}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(known.values())
    return len(known)
