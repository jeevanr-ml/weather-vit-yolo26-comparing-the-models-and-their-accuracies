"""The automatic retraining must only start when it is worthwhile, and must only use photos a person accepted."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mlops"))
from feedback_sync import sync  # noqa: E402
from should_retrain import trigger  # noqa: E402

CLASSES = ["hail", "rain"]


def test_trigger_rules():
    assert not trigger(0, 0, [])[0]
    assert not trigger(69, 0, [])[0]
    assert trigger(70, 0, [])[0]
    assert not trigger(100, 90, [])[0]                 # only 10 are new
    assert not trigger(10, 0, ["accuracy drop"])[0]    # alert, but too little new data
    assert trigger(20, 0, ["accuracy drop"])[0]
    assert trigger(0, 0, [], force=True)[0]


class FakeDb:
    def __init__(self, rows):
        self.rows, self.downloads = rows, []

    def select(self, table, **filters):
        assert filters["review_status"] == "eq.accepted"   # never pending or rejected photos
        return self.rows

    def download_photo(self, path):
        self.downloads.append(path)
        return b"jpeg-" + path.encode()


def row(i, label):
    return {"id": i, "final_label": label, "photo_path": f"{i}.jpg", "created_at": "2026-12-01", "model_version": "v1"}


def test_sync_downloads_accepted_photos_once(tmp_path):
    db = FakeDb([row(1, "rain"), row(2, "hail"), row(3, "not-a-class")])
    assert sync(db, tmp_path, CLASSES) == 2
    assert (tmp_path / "data" / "feedback_accepted" / "rain" / "1.jpg").read_bytes() == b"jpeg-1.jpg"
    assert sync(db, tmp_path, CLASSES) == 2            # second run: nothing downloaded again
    assert db.downloads == ["1.jpg", "2.jpg"]
    entries = list(csv.DictReader(open(tmp_path / "data" / "feedback_manifest.csv")))
    assert [e["class"] for e in entries] == ["rain", "hail"]
