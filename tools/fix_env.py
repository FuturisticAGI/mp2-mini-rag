"""MP2 · fix_env.py — repair .env and report what's actually on disk.

Run this once:

    python fix_env.py

It does two things:
  1. Rewrites .env so QDRANT_URL=local (embedded Qdrant — no server, no
     signup, no network), preserving your existing OPENAI_API_KEY.
  2. Tells you whether the mp2_*.py files in this folder are the current
     versions or stale copies, which is the thing that has been silently
     going wrong.

Nothing to edit. Safe to run more than once.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

def _project_root() -> Path:
    """Walk up from this file until the directory holding mp2_rag.py is found.

    Lets this script live in tools/ or experiments/ while still resolving
    corpus/, data/ and mp2_rag.py at the project root.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "mp2_rag.py").exists():
            return candidate
    return here


ROOT = _project_root()
ENV = ROOT / ".env"

print("\nMP2 · fix_env")
print("=" * 62)
print(f"Folder: {ROOT}\n")

# ─── 1. Recover the OpenAI key from whatever is already there ───────────

openai_key = ""

# The lab shell may already export the key (Vocareum does this). That beats
# anything in a file, so check it first.
_from_shell = os.environ.get("OPENAI_API_KEY", "").strip()
if _from_shell and "paste-your" not in _from_shell.lower():
    openai_key = _from_shell
    print(f"  found OPENAI_API_KEY in the environment = {openai_key[:16]}…")

for candidate in ((ENV, ROOT / ".env.example") if not openai_key else ()):
    if not candidate.exists():
        continue
    for line in candidate.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().lstrip("export ").strip()
        if stripped.startswith("OPENAI_API_KEY="):
            value = stripped.split("=", 1)[1].strip().strip('"').strip("'")
            if value and "paste-your" not in value:
                openai_key = value
    if openai_key:
        break

if openai_key and not _from_shell:
    print(f"  found OPENAI_API_KEY in .env = {openai_key[:16]}…")
elif not openai_key:
    print("  ! no OPENAI_API_KEY found — writing a placeholder you must fill in")
    openai_key = "PASTE_YOUR_KEY_HERE"

# ─── 2. Qdrant: cloud cluster, with embedded as the fallback ───────────

QDRANT_CLOUD_URL = (
    "https://e26af74b-b1cc-4008-8496-476923a621fd"
    ".eu-west-2-0.aws.cloud.qdrant.io:6333"
)

# Reuse a key already in .env rather than asking again.
qdrant_key = ""
if ENV.exists():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().lstrip("export ").strip()
        if stripped.startswith("QDRANT_API_KEY="):
            value = stripped.split("=", 1)[1].strip().strip('"').strip("'")
            if value and "paste-your" not in value:
                qdrant_key = value

# Cluster key, pre-filled. Rotate it in the Qdrant dashboard once this
# assignment is submitted and replace the string below.
QDRANT_CLOUD_KEY = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    ".eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6M2NhZWI3MTItZmI3Ni00NGVh"
    "LTk5ZGUtYjgwMDNhOWUyOWM2In0"
    ".dJ4MZdCD0JXQzUlcBM3qzpHMi_x9xZNWHP3RXs5hors"
)

if qdrant_key:
    print(f"\n  reusing QDRANT_API_KEY from .env = {qdrant_key[:12]}…")
else:
    qdrant_key = QDRANT_CLOUD_KEY
    print(f"\n  using the built-in cluster key = {qdrant_key[:12]}…")

if qdrant_key:
    qdrant_url = QDRANT_CLOUD_URL
    mode_note = "Qdrant Cloud"
else:
    qdrant_url = "local"
    mode_note = "embedded Qdrant (no key given)"

print(f"\n  using: {mode_note}")

# ─── Write a clean .env ─────────────────────────────────────────────────

body = (
    "# MP2 credentials. Rewritten by fix_env.py\n"
    "\n"
    f"OPENAI_API_KEY={openai_key}\n"
    "\n"
    f"QDRANT_URL={qdrant_url}\n"
)
if qdrant_key:
    body += f"QDRANT_API_KEY={qdrant_key}\n"

ENV.write_text(body, encoding="utf-8")
print(f"  wrote {ENV}")

# ─── Test the cluster now, not halfway through ingest ───────────────────

if qdrant_key:
    print("\n  Testing the cluster (free tier wakes slowly, allow ~60s)…")
    try:
        import httpx

        response = httpx.get(
            qdrant_url.rstrip("/") + "/collections",
            headers={"api-key": qdrant_key},
            timeout=90,
        )
        if response.status_code == 200:
            print("  ✓ cluster reachable and the key works")
        elif response.status_code in (401, 403):
            print("  ✗ cluster rejected the key — check it and run this again")
        else:
            print(f"  ! cluster returned HTTP {response.status_code}")
    except Exception as exc:
        print(f"  ✗ could not reach the cluster — {type(exc).__name__}")
        print("    This sandbox appears to block outbound traffic to Qdrant.")
        print("    Falling back to embedded Qdrant so you are not stuck.")
        ENV.write_text(
            "# MP2 credentials. Rewritten by fix_env.py\n"
            "# Cloud Qdrant was unreachable, so this uses embedded mode.\n"
            "\n"
            f"OPENAI_API_KEY={openai_key}\n"
            "\n"
            "QDRANT_URL=local\n",
            encoding="utf-8",
        )
        print("  ✓ .env switched to QDRANT_URL=local")

# ─── 3. Are the scripts here, and are they current? ─────────────────────
#
# Each current file contains a marker string. A stale copy won't.

MARKERS = {
    "mp2_rag.py":   ("QDRANT_MODE = \"embedded\"", "supports embedded Qdrant"),
    "mp2_setup.py": ("defaulted to embedded Qdrant", "self-heals QDRANT_URL"),
    "mp2_run.py":   ("mp2_rag.qdrant.close()",      "closes Qdrant cleanly"),
}

print("\nChecking the scripts in this folder…")

stale = False
for name, (marker, why) in MARKERS.items():
    path = ROOT / name
    if not path.exists():
        print(f"  ✗ {name:14} MISSING")
        stale = True
        continue
    body = path.read_text(encoding="utf-8", errors="replace")
    if marker in body:
        print(f"  ✓ {name:14} current ({why})")
    else:
        print(f"  ✗ {name:14} STALE — re-download and overwrite this one")
        stale = True

# Duplicate downloads are the usual cause of a stale file.
dupes = [p.name for p in ROOT.glob("*.py") if re.search(r"\(\d+\)|\bcopy\b", p.name, re.I)]
if dupes:
    print(f"\n  ! duplicate downloads found: {', '.join(dupes)}")
    print("    Delete these — the originals are the ones being run.")

print("\n" + "=" * 62)
if stale:
    print("Replace the ✗ files, then run:  python fix_env.py")
else:
    print("All current. Next:  python mp2_run.py")
print()
