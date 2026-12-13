"""Upload the training images to a PRIVATE Hugging Face dataset repo (resumable; safe to re-run).

    python data/upload_data.py --weather PATH --other PATH [--repo USER/weather-images]
Needs a Hugging Face token with write access (hf auth login, or the HF_TOKEN variable).
The repo mirrors data/manifest.csv: images/<manifest path>, plus manifest.csv at the top.
"""
import argparse
import csv
import os
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # more reliable on unstable connections

CARD = """---
license: other
---
# Weather images (private)

Training images for the weather classifier. `manifest.csv` lists every file with its class, split and md5 hash.
Layout: `images/<class>/<file>`, and `images/not_weather/<file>` for non-weather images.
Source datasets may have their own licences: keep this repo private unless you have checked them.
"""


def retry(fn, what, attempts=12):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:   # flaky network: wait and try again
            print(f"  {what}: attempt {i} failed ({type(e).__name__}); retrying", flush=True)
            time.sleep(min(30, 3 * i))
    raise SystemExit(f"{what} kept failing; run the script again later (uploads resume).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather", required=True)
    parser.add_argument("--other", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--repo")
    parser.add_argument("--stage", default="hf_stage")
    args = parser.parse_args()

    api = HfApi()
    repo = args.repo or f"{retry(api.whoami, 'whoami')['name']}/weather-images"
    rows = list(csv.DictReader(open(args.manifest)))

    stage = Path(args.stage)
    for r in rows:
        src = Path(args.other) / r["path"].removeprefix("not_weather/") if r["class"] == "not_weather" else Path(args.weather) / r["path"]
        dest = stage / "images" / r["path"]
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)
    shutil.copy(args.manifest, stage / "manifest.csv")
    (stage / "README.md").write_text(CARD)
    print(f"Staged {len(rows)} images in {stage}")

    retry(lambda: api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True), "create repo")
    print("Repo:", f"https://huggingface.co/datasets/{repo}", "(private)")
    # One commit per class folder: a dropped connection only repeats that folder (finished files are skipped).
    for folder in sorted((stage / "images").iterdir()):
        print(f"Uploading {folder.name} ({sum(1 for _ in folder.iterdir())} images)...", flush=True)
        retry(lambda: api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder,
                                        path_in_repo=f"images/{folder.name}", commit_message=f"Add {folder.name} images"),
              f"upload {folder.name}", attempts=40)
    retry(lambda: api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=stage,
                                    allow_patterns=["manifest.csv", "README.md"], commit_message="Add manifest and card"),
          "upload manifest", attempts=40)

    remote = {f.path: f.size for f in retry(lambda: list(api.list_repo_tree(repo, repo_type="dataset", recursive=True)), "list files")
              if hasattr(f, "size")}
    missing = [r["path"] for r in rows if remote.get(f"images/{r['path']}") != int(r["size"])]
    print("Upload check:", "OK, every image present with the right size" if not missing else f"{len(missing)} missing or wrong size, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
