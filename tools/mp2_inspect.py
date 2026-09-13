"""MP2 · mp2_inspect.py — capture full answers and what retrieval actually returned.

    python mp2_inspect.py

Assumes `python mp2_run.py` has already ingested the corpus. This only
queries, so it is cheap.

Produces mp2_qa_transcript.txt containing, for all five questions:
  - the question
  - the chunks retrieval returned (story, section, similarity score)
  - the full answer text
  - which expected facts appeared and which did not

Then re-runs the multi-hop question at k=3, 5 and 8, to show whether a
missing fact was a retrieval failure or a phrasing difference. That
distinction is the substance of the reflection.
"""
from __future__ import annotations

import contextlib
import io
import json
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
OUTPUT_FILE = ROOT / "mp2_qa_transcript.txt"


def _reexec_in_venv() -> None:
    import os

    venv_python = (
        ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        / ("python.exe" if os.name == "nt" else "python")
    )
    if not venv_python.exists():
        return
    if Path(sys.executable).resolve() == venv_python.resolve():
        return
    if os.environ.get("MP2_REEXEC"):
        return
    os.environ["MP2_REEXEC"] = "1"
    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve())])


_reexec_in_venv()


class Tee(io.TextIOBase):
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


def load_questions(name: str) -> list[dict]:
    path = ROOT / "data" / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


captured = io.StringIO()

with contextlib.redirect_stdout(Tee(captured)), contextlib.redirect_stderr(Tee(captured)):
    sys.path.insert(0, str(ROOT))
    import mp2_rag

    questions = load_questions("predefined_questions.jsonl") + load_questions("learner_questions.jsonl")

    print("MP2 · Q&A transcript and retrieval inspection")
    print("=" * 78)
    print(f"{len(questions)} questions · k=3 · {mp2_rag.CHAT_MODEL} · {mp2_rag.EMBEDDING_MODEL}")

    weakest: tuple[float, str] | None = None

    for question in questions:
        print("\n" + "=" * 78)
        print(f"{question['id']}")
        print("=" * 78)
        print(f"\nQ: {question['question']}\n")

        chunks = mp2_rag.retrieve(question["question"], k=3)

        print("RETRIEVED (in rank order):")
        for rank, chunk in enumerate(chunks, start=1):
            print(f"  {rank}. [{chunk['score']:.4f}] {chunk['source']}")
            print(f"     section: {chunk['section']}")
            print(f"     opens:   {chunk['text'][:100]}…")

        result = mp2_rag.answer(question["question"], k=3)

        print(f"\nANSWER ({result['latency_ms']}ms):")
        for line in result["answer"].splitlines():
            print(f"  {line}")

        expected = question.get("expected_facts", [])
        lowered = result["answer"].lower()
        present = [f for f in expected if f.lower() in lowered]
        absent = [f for f in expected if f.lower() not in lowered]

        print(f"\nFACTS: {len(present)}/{len(expected)}")
        if present:
            print(f"  found:   {', '.join(present)}")
        if absent:
            print(f"  missing: {', '.join(absent)}")

        sources = {c["source"] for c in chunks}
        verdict = "PASS" if question["expected_source"] in sources else "FAIL"
        print(f"\nSOURCE-MATCH: {verdict} (expected {question['expected_source']})")

        # Sweep k on whichever question recovered the smallest share of its
        # expected facts — that is the weakest link regardless of ordering.
        if expected:
            ratio = len(present) / len(expected)
            if weakest is None or ratio < weakest[0]:
                weakest = (ratio, question["id"])

    # ─── k-sweep on the question that lost its facts ────────────────────

    if weakest:
        target = next(q for q in questions if q["id"] == weakest[1])

        print("\n\n" + "=" * 78)
        print(f"K-SWEEP · {weakest[1]} (weakest fact recovery: {weakest[0]:.0%})")
        print("=" * 78)
        print("\nIf the missing facts appear as k grows, the answer chunk existed")
        print("but was ranked too low — a retrieval failure. If they never appear,")
        print("the model is simply paraphrasing and retrieval was fine.\n")

        for k in (3, 5, 8):
            chunks = mp2_rag.retrieve(target["question"], k=k)
            result = mp2_rag.answer(target["question"], k=k)

            lowered = result["answer"].lower()
            present = [f for f in target["expected_facts"] if f.lower() in lowered]

            print("-" * 78)
            print(f"k={k} · facts {len(present)}/{len(target['expected_facts'])}"
                  f" · {result['latency_ms']}ms")
            print(f"  sections: {', '.join(c['section'] for c in chunks)}")
            if present:
                print(f"  found:    {', '.join(present)}")
            print(f"  answer:   {result['answer'][:300]}…")

    try:
        mp2_rag.qdrant.close()
    except Exception:
        pass

OUTPUT_FILE.write_text(captured.getvalue(), encoding="utf-8")
print(f"\n→ Written to {OUTPUT_FILE.name}. Send that file.")
