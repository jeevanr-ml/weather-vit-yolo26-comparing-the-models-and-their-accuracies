"""Tiny Supabase helper for the PRIVATE tools in this folder (monitor.py, review_feedback.py).

Reads SUPABASE_URL and SUPABASE_SERVICE_KEY from the environment or from a .env file in the project root.
The service key can read and change everything: keep it on your PC only, never put it in the website or in git.
"""
import base64
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path


def load_env(path=".env"):
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def is_public_key(key):
    """True for keys that are only allowed to add rows. Reading with one returns nothing, not an error."""
    if key.startswith("sb_publishable_"):
        return True
    if key.startswith("eyJ"):
        try:
            payload = key.split(".")[1]
            return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("role") == "anon"
        except Exception:
            return False
    return False


class Supabase:
    def __init__(self):
        load_env()
        self.url = os.environ.get("SUPABASE_URL", "").rstrip("/")
        self.key = os.environ.get("SUPABASE_SERVICE_KEY", "")
        if not self.url or not self.key:
            raise SystemExit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY in a .env file (see mlops/README.md).")
        if is_public_key(self.key):
            raise SystemExit("SUPABASE_SERVICE_KEY holds the PUBLIC key, which cannot read any data (the report would "
                             "look empty even when it is not). Use the secret key (sb_secret_...) from "
                             "Supabase -> Project Settings -> API Keys.")

    def _headers(self, extra=None):
        h = {"apikey": self.key}
        if self.key.startswith("eyJ"):
            h["Authorization"] = f"Bearer {self.key}"
        return {**h, **(extra or {})}

    def select(self, table, **filters):
        """All rows matching PostgREST filters, e.g. select('feedback', review_status='eq.pending')."""
        rows, start, page = [], 0, 1000
        while True:
            query = urllib.parse.urlencode(filters)
            req = urllib.request.Request(f"{self.url}/rest/v1/{table}?{query}", headers=self._headers(
                {"Range-Unit": "items", "Range": f"{start}-{start + page - 1}"}))
            with urllib.request.urlopen(req, timeout=60) as r:
                chunk = json.load(r)
            rows += chunk
            if len(chunk) < page:
                return rows
            start += page

    def update(self, table, row_id, values):
        req = urllib.request.Request(f"{self.url}/rest/v1/{table}?id=eq.{row_id}", method="PATCH",
                                     data=json.dumps(values).encode(),
                                     headers=self._headers({"Content-Type": "application/json", "Prefer": "return=minimal"}))
        urllib.request.urlopen(req, timeout=60).close()

    def download_photo(self, path):
        req = urllib.request.Request(f"{self.url}/storage/v1/object/feedback-photos/{path}", headers=self._headers())
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
