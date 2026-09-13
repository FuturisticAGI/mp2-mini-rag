"""MP2 · mp2_install.py — install the three dependencies, whatever it takes.

    python mp2_install.py

Tries several install strategies in order, because different environments
block different ones, then verifies the packages actually import. Safe to
run more than once.
"""
from __future__ import annotations

import subprocess
import sys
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
PACKAGES = ["openai", "qdrant-client", "python-dotenv"]

print("\nMP2 · install")
print("=" * 62)
print(f"Interpreter: {sys.executable}")
print(f"Version:     {sys.version.split()[0]}")
print(f"In venv:     {sys.prefix != sys.base_prefix}\n")


def imports_work(interpreter: str) -> bool:
    """Can this interpreter import all three packages?"""
    check = subprocess.run(
        [interpreter, "-c", "import openai, qdrant_client, dotenv"],
        capture_output=True,
        text=True,
    )
    return check.returncode == 0


if imports_work(sys.executable):
    print("  ✓ everything already importable — nothing to do")
    print("\n" + "=" * 62)
    print("Next:  python mp2_run.py\n")
    raise SystemExit(0)

strategies = [
    ("plain",                 [sys.executable, "-m", "pip", "install", "-q"] + PACKAGES),
    ("--user",                [sys.executable, "-m", "pip", "install", "-q", "--user"] + PACKAGES),
    ("--break-system-packages",
     [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages"] + PACKAGES),
]

installed = False

for label, command in strategies:
    print(f"  trying pip {label}…")
    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode == 0 and imports_work(sys.executable):
        print(f"  ✓ installed via pip {label}")
        installed = True
        break

    reason = (result.stderr or result.stdout or "").strip().splitlines()
    if reason:
        print(f"    failed: {reason[-1][:120]}")

# Last resort: build a virtual environment and install into that.
if not installed:
    print("\n  falling back to a virtual environment…")

    venv_dir = ROOT / ".venv"
    venv_python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    if not venv_python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=False)

    if venv_python.exists():
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "-q"] + PACKAGES,
            check=False,
        )
        if imports_work(str(venv_python)):
            print(f"  ✓ installed into {venv_dir.name}")
            print("    mp2_run.py will use it automatically")
            installed = True
        else:
            print("  ✗ venv install failed too")
    else:
        print("  ✗ could not create a virtual environment")

# ─── Report what we ended up with ───────────────────────────────────────

print("\nVerifying…")

if installed:
    interpreter = sys.executable
    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not imports_work(interpreter) and venv_python.exists():
        interpreter = str(venv_python)

    report = subprocess.run(
        [
            interpreter,
            "-c",
            "from importlib.metadata import version;"
            "print('  openai        ', version('openai'));"
            "print('  qdrant-client ', version('qdrant-client'));"
            "print('  python-dotenv ', version('python-dotenv'))",
        ],
        capture_output=True,
        text=True,
    )
    print(report.stdout.rstrip() or report.stderr[-400:])

print("\n" + "=" * 62)
if installed:
    print("Next:  python mp2_run.py")
else:
    print("Install failed. Send me the output above.")
print()
