# Feedback and monitoring (MLOps steps 2 and 3)

The website is static, so a small free Supabase project receives feedback and usage stats.

| Who | Can do | Key |
|---|---|---|
| The website (anyone) | add rows, upload JPEG photos (max 1 MB). Cannot read anything back. | public key (safe in the page) |
| You, on your PC | read everything, review photos | service key in `.env` (never commit, never put in the page) |

## One-time setup
1. supabase.com -> New project (free). Pick a region near you.
2. SQL Editor -> New query -> paste `mlops/supabase_schema.sql` -> Run.
3. Project Settings -> API: copy the **Project URL** and the public key (`anon` or `publishable`).
4. GitHub repo -> Settings -> Secrets and variables -> Actions -> **Variables** tab:
   `SUPABASE_URL` and `SUPABASE_KEY` (the public key). Push or re-run the workflow: the site now shows the feedback buttons.
5. On your PC copy `.env.example` to `.env` and fill in the URL and the **service/secret** key.

## Day to day
- `python mlops/monitor.py` prints the report and alerts (`--demo degraded` shows an alert example).
- `python mlops/review_feedback.py` lets you accept or reject shared photos one by one.

## Privacy by design
- Usage stats are **off by default**; the page has a checkbox. They contain the predicted class, its confidence, the
  model version and the time taken. Never the photo.
- A photo is only uploaded when the user ticks "share this photo" while answering "Is this right?".
  It is shrunk to 512 px and re-encoded, which removes location data. A person reviews it before it can be used.
- Supabase's server logs still see the visitor's IP address like any web host. If you publish this widely
  (especially to users in the EU), add a short privacy notice to the page.

## Step 4: automated retraining with a safety gate
```
python mlops/retrain.py --data-dir data/images            # train a candidate, compare, write a report (changes nothing)
python mlops/retrain.py --data-dir data/images --promote  # ...and switch the model if the gate passes
python mlops/retrain.py --fetch                           # download the images from Hugging Face first
```
What it does, in order:
1. Verifies every image against `data/manifest.csv` (stops if anything differs).
2. Adds the feedback photos you accepted in `review_feedback.py` to the **training** set only (70%); the other 30% are held out
   to measure real-world improvement. The fixed test set never changes, so old and new models are compared fairly.
3. Trains a candidate, exports it to ONNX, and runs both models on the same test images.
4. **The gate** (`mlops/gate.py`) rejects the candidate if any of these is true:
   - overall accuracy is more than 0.5 points lower, or any class (30+ images) loses more than 3 points of recall;
   - it is significantly worse in a paired McNemar test;
   - the sample photos in `tests/samples` are no longer classified correctly;
   - it shows no benefit: needs +0.5 points on the test set, or +10 points on at least 20 held-out feedback photos.
5. With `--promote` and a passing gate it archives the old model (`edge/archive/`), installs the new one, bumps the model version,
   refreshes `baseline.json` and `registry.json`, runs the project tests, and commits everything on a **new git branch**
   `retrain/<version>`. It never pushes and never touches `main`: you review the report in `mlops/reports/`, merge, and the
   existing CI/CD publishes the site. To roll back, restore the file from `edge/archive/`.

Run it when `monitor.py` raises an alert, or when enough new accepted photos have collected. On this PC a full run takes about 30 minutes.

## Automatic retraining on GitHub
`.github/workflows/retrain.yml` runs every Monday. It retrains only if at least 70 new accepted photos have
collected (or 20 with a monitoring alert). A candidate that passes the gate becomes a **pull request**;
the website changes only when you merge it.

One-time setup in the GitHub repo:
1. Settings -> Secrets and variables -> Actions -> **Secrets** tab (not Variables):
   - `SUPABASE_SERVICE_KEY`: the Supabase secret key (`sb_secret_...`)
   - `HF_TOKEN`: a Hugging Face token with **read** access
2. Settings -> Actions -> General -> Workflow permissions: tick **Allow GitHub Actions to create and approve pull requests**.

Test it: Actions -> Retrain model -> Run workflow -> tick **quick_test**.

Your part stays manual on purpose: review shared photos (`python mlops/review_feedback.py`) and merge the pull request.
Note: GitHub pauses scheduled workflows in a public repo after 60 days without activity.
