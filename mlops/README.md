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
