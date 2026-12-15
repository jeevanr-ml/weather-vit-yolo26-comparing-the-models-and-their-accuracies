import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlm"))
import make_qa  # noqa: E402


def test_counts_match_labels():
    objs = [("car", .1, .1)] * 3 + [("bus", .9, .9), ("people", .2, .8)]
    qa = {q: a for _, q, a in make_qa.make_questions(objs, random.Random(0))}
    assert qa["How many vehicles are in the image?"] == "4"
    assert qa["Describe the objects in this drone image."] == "The image shows 3 cars, 1 bus and 1 person."
    for q, a in qa.items():
        if q == "How many cars are in the image?":
            assert a == "3"


def test_region_count_and_absent_class():
    objs = [("car", .1, .1), ("car", .9, .1), ("car", .8, .2)]
    for t, q, a in make_qa.make_questions(objs, random.Random(1)):
        if t == "region_count":
            assert q.startswith("How many cars") and a in {"1", "2", "3", "0"}
            if "right half" in q:
                assert a == "2"
            if "left half" in q:
                assert a == "1"
            if "top half" in q:
                assert a == "3"
            if "bottom half" in q:
                assert a == "0"
        if t == "exists" and a == "No":
            assert "car" not in q


def test_empty_image_and_cli(tmp_path):
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "images" / "train" / "a.jpg").write_bytes(b"x")
    (tmp_path / "labels" / "train" / "a.txt").write_text("3 0.5 0.5 0.1 0.1\n3 0.2 0.2 0.1 0.1\n")
    (tmp_path / "images" / "train" / "b.jpg").write_bytes(b"x")   # no label file = empty scene
    out = tmp_path / "o.jsonl"
    subprocess.run([sys.executable, str(Path(make_qa.__file__)), "--root", str(tmp_path), "--out", str(out)], check=True)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert {r["image"] for r in rows} == {str(tmp_path / "images" / "train" / n) for n in ("a.jpg", "b.jpg")}
    assert any(r["question"] == "How many cars are in the image?" and r["answer"] == "2" for r in rows)
