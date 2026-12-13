"""Download the training images from the private Hugging Face repo and verify them against data/manifest.csv.

    python data/fetch_data.py --repo USER/weather-images --out data/images
    python data/fetch_data.py --verify-only data/images         (check files already on disk)
Exits with an error if any image is missing or its md5 hash differs, so training never runs on wrong data.
"""
import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def verify(root, manifest):
    rows = list(csv.DictReader(open(manifest)))
    bad = []
    for r in rows:
        p = Path(root) / "images" / r["path"] if (Path(root) / "images").exists() else Path(root) / r["path"]
        if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != r["md5"]:
            bad.append(r["path"])
    if bad:
        print(f"VERIFY FAILED: {len(bad)} of {len(rows)} images missing or changed, e.g. {bad[:3]}")
        return False
    print(f"VERIFY OK: all {len(rows)} images match the manifest hashes")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo")
    parser.add_argument("--out", default="data/images")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--verify-only")
    args = parser.parse_args()
    if args.verify_only:
        sys.exit(0 if verify(args.verify_only, args.manifest) else 1)
    if not args.repo:
        parser.error("--repo is required unless --verify-only is used")

    from huggingface_hub import snapshot_download
    for attempt in range(1, 41):
        try:
            snapshot_download(args.repo, repo_type="dataset", local_dir=args.out, max_workers=2)
            break
        except Exception as e:
            print(f"  download attempt {attempt} failed ({type(e).__name__}); retrying", flush=True)
            time.sleep(min(30, 3 * attempt))
    else:
        sys.exit("Download kept failing; run again (finished files are kept).")
    sys.exit(0 if verify(args.out, args.manifest) else 1)


if __name__ == "__main__":
    main()
