"""MP2 · run ingest + validate and capture the output.

    python mp2_run.py

Runs the full pipeline and writes everything — including any errors — to
mp2_validation.txt, which is one of the submission deliverables. Output is
shown on screen at the same time, so there is nothing to copy by hand.
"""
from __future__ import annotations

import contextlib
import datetime
import io
import sys
import traceback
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
OUTPUT_FILE = ROOT / "mp2_validation.txt"


def _reexec_in_venv() -> None:
    """Re-run this script inside ./.venv if we are not already in it.

    mp2_setup.py installs the dependencies into a virtual environment,
    because modern Python refuses system-wide installs. Rather than making
    you remember to activate it, this jumps into it automatically.
    """
    import os

    venv_python = (
        ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        / ("python.exe" if os.name == "nt" else "python")
    )
    if not venv_python.exists():
        return
    if Path(sys.executable).resolve() == venv_python.resolve():
        return
    if os.environ.get("MP2_REEXEC"):  # guard against a loop
        return

    os.environ["MP2_REEXEC"] = "1"
    print(f"→ switching to {venv_python}\n")
    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve())])


_reexec_in_venv()


class Tee(io.TextIOBase):
    """Write to the real console and to a buffer at the same time."""

    def __init__(self, buffer: io.StringIO) -> None:
        self.buffer = buffer
        self.console = sys.__stdout__

    def write(self, text: str) -> int:
        self.console.write(text)
        self.console.flush()
        self.buffer.write(text)
        return len(text)

    def flush(self) -> None:
        self.console.flush()


captured = io.StringIO()
failed = False

with contextlib.redirect_stdout(Tee(captured)), contextlib.redirect_stderr(Tee(captured)):
    print("MP2 · Mini-RAG — validation run")
    print(f"Timestamp: {datetime.datetime.now().isoformat(timespec='seconds')}")
    print(f"Python:    {sys.version.split()[0]}")
    print("=" * 70)

    try:
        sys.path.insert(0, str(ROOT))
        import mp2_rag

        try:
            import openai as _openai_pkg
            import qdrant_client as _qdrant_pkg
            from importlib.metadata import version
            print(f"openai {version('openai')} · qdrant-client {version('qdrant-client')}")
            print(f"Chunk target {mp2_rag.TARGET_CHUNK_SIZE} chars, "
                  f"overlap {mp2_rag.CHUNK_OVERLAP}, "
                  f"embed {mp2_rag.EMBEDDING_MODEL}, chat {mp2_rag.CHAT_MODEL}")
        except Exception:
            pass

        print("\n" + "─" * 70)
        print("STEP 1 · INGEST")
        print("─" * 70)
        mp2_rag.cmd_ingest()

        print("\n" + "─" * 70)
        print("STEP 2 · VALIDATE")
        print("─" * 70)
        mp2_rag.cmd_validate()

        # Embedded Qdrant complains from its destructor if the interpreter
        # tears down first. Closing here keeps the output file clean.
        try:
            mp2_rag.qdrant.close()
        except Exception:
            pass

    except SystemExit as exc:
        # mp2_rag.py calls sys.exit() with a readable message when
        # credentials are missing. SystemExit is not an Exception, so it
        # needs catching separately or the output file never gets written.
        failed = True
        print("\n" + "!" * 70)
        print("RUN STOPPED")
        print("!" * 70)
        print(exc.code if exc.code else "exited with no message")
    except Exception:
        failed = True
        print("\n" + "!" * 70)
        print("RUN FAILED — traceback follows")
        print("!" * 70)
        traceback.print_exc()

OUTPUT_FILE.write_text(captured.getvalue(), encoding="utf-8")

print(f"\n→ Written to {OUTPUT_FILE.name}")
if failed:
    print("  The run failed. Send that file as-is — the traceback is the useful part.")
    sys.exit(1)
else:
    print("  Send that file next. Include it even if some questions show ✗.")
